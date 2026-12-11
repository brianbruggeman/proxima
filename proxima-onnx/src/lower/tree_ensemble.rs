//! `TreeEnsemble` (`ai.onnx.ml` opset 5) unrolled at lower time into comparison
//! selects, following `op_tree_ensemble.py`. Every tree attribute is a
//! lower-time constant, so each tree becomes a chain of `Where`s over node
//! comparisons, one chain per target:
//!
//! - a node compares `x[feature]` with its split by `nodes_modes`
//!   (`LEQ, LT, GTE, GT, EQ, NEQ`), or tests set membership (`MEMBER`), where
//!   the reference's `x[feature].item() in value` is an `Or` of `Equal`s;
//! - a leaf is `leaf_weights[index]` for its own target and zero otherwise, so
//!   summing the trees' chains per target is the reference's
//!   `result[batch, tid] += value` (`AVERAGE` divides each weight by the tree
//!   count, as `value / len(trees)` does);
//! - `membership_values` holds one NaN-terminated set per `MEMBER` node, taken
//!   in the order the reference builds nodes: a node, then its true branch,
//!   then its false branch, trees in `tree_roots` order.
//!
//! `MIN`/`MAX` aggregation, a `post_transform` other than `NONE`, and
//! `nodes_missing_value_tracks_true` are refused by name.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{
    FoldState, LowerError, Value, attr_int, attr_ints_or, decode_numeric_tensor, find_attr,
};
use crate::messages::NodeProto;

const AVERAGE: i64 = 0;
const SUM: i64 = 1;

#[derive(Clone, Copy)]
enum Mode {
    LessOrEqual,
    Less,
    GreaterOrEqual,
    Greater,
    Equal,
    NotEqual,
    Member,
}

impl Mode {
    fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::LessOrEqual),
            1 => Some(Self::Less),
            2 => Some(Self::GreaterOrEqual),
            3 => Some(Self::Greater),
            4 => Some(Self::Equal),
            5 => Some(Self::NotEqual),
            6 => Some(Self::Member),
            _ => None,
        }
    }
}

struct Forest {
    splits: Vec<ConstantLiteral>,
    features: Vec<i64>,
    modes: Vec<i64>,
    true_ids: Vec<i64>,
    false_ids: Vec<i64>,
    true_leafs: Vec<i64>,
    false_leafs: Vec<i64>,
    leaf_targets: Vec<i64>,
    leaf_weights: Vec<ConstantLiteral>,
    roots: Vec<i64>,
    targets: usize,
    average: bool,
    members: BTreeMap<usize, Vec<ConstantLiteral>>,
}

fn tensor_attr(node: &NodeProto<'_>, name: &str) -> Result<Vec<ConstantLiteral>, LowerError> {
    find_attr(node, name)
        .and_then(|attribute| attribute.t.as_ref())
        .map_or_else(|| Ok(Vec::new()), decode_numeric_tensor)
}

fn index_of(value: i64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("TreeEnsemble index {value} is negative"))
}

fn member_sets(values: &[ConstantLiteral]) -> Vec<Vec<ConstantLiteral>> {
    let mut sets = Vec::new();
    let mut current = Vec::new();
    for value in values {
        if value.is_nan() {
            sets.push(core::mem::take(&mut current));
        } else {
            current.push(*value);
        }
    }
    sets
}

impl Forest {
    fn from_node(node: &NodeProto<'_>) -> Result<Self, LowerError> {
        let aggregate = attr_int(node, "aggregate_function").unwrap_or(SUM);
        if aggregate != SUM && aggregate != AVERAGE {
            let reason =
                format!("TreeEnsemble aggregate_function {aggregate} (MIN or MAX) is not lowered");
            return Err(reject(node, reason));
        }
        if attr_int(node, "post_transform").unwrap_or(0) != 0 {
            return Err(reject(
                node,
                "TreeEnsemble post_transform other than NONE is not lowered".to_string(),
            ));
        }
        if attr_ints_or(node, "nodes_missing_value_tracks_true", &[])
            .iter()
            .any(|flag| *flag != 0)
        {
            return Err(reject(
                node,
                "TreeEnsemble nodes_missing_value_tracks_true is not lowered".to_string(),
            ));
        }
        let mut forest = Self {
            splits: tensor_attr(node, "nodes_splits")?,
            features: attr_ints_or(node, "nodes_featureids", &[]),
            modes: tensor_attr(node, "nodes_modes")?
                .iter()
                .map(|code| *code as i64)
                .collect(),
            true_ids: attr_ints_or(node, "nodes_truenodeids", &[]),
            false_ids: attr_ints_or(node, "nodes_falsenodeids", &[]),
            true_leafs: attr_ints_or(node, "nodes_trueleafs", &[]),
            false_leafs: attr_ints_or(node, "nodes_falseleafs", &[]),
            leaf_targets: attr_ints_or(node, "leaf_targetids", &[]),
            leaf_weights: tensor_attr(node, "leaf_weights")?,
            roots: attr_ints_or(node, "tree_roots", &[]),
            targets: usize::try_from(attr_int(node, "n_targets").unwrap_or(0)).unwrap_or(0),
            average: aggregate == AVERAGE,
            members: BTreeMap::new(),
        };
        forest.members = forest
            .assign_members(&tensor_attr(node, "membership_values")?)
            .map_err(|reason| reject(node, reason))?;
        Ok(forest)
    }

    fn assign_members(
        &self,
        values: &[ConstantLiteral],
    ) -> Result<BTreeMap<usize, Vec<ConstantLiteral>>, String> {
        let mut sets = member_sets(values).into_iter();
        let mut found = BTreeMap::new();
        for root in &self.roots {
            let root = index_of(*root)?;
            if !self.root_is_leaf(root) {
                self.walk_members(root, &mut sets, &mut found, 0)?;
            }
        }
        Ok(found)
    }

    fn root_is_leaf(&self, root: usize) -> bool {
        let at = |list: &[i64]| list.get(root).copied();
        at(&self.true_leafs) != Some(0)
            && at(&self.false_leafs) != Some(0)
            && at(&self.true_ids) == at(&self.false_ids)
    }

    fn walk_members(
        &self,
        id: usize,
        sets: &mut impl Iterator<Item = Vec<ConstantLiteral>>,
        found: &mut BTreeMap<usize, Vec<ConstantLiteral>>,
        depth: usize,
    ) -> Result<(), String> {
        if depth > self.modes.len() {
            return Err("TreeEnsemble nodes form a cycle".to_string());
        }
        if Mode::from_code(self.mode_code(id)?).is_none() {
            return Err(format!(
                "TreeEnsemble nodes_modes entry {} is not a mode",
                self.mode_code(id)?
            ));
        }
        if self.mode_code(id)? == 6 {
            let set = sets.next().ok_or_else(|| {
                "TreeEnsemble has a MEMBER node without a membership set".to_string()
            })?;
            found.insert(id, set);
        }
        for (child, leaf) in [
            (&self.true_ids, &self.true_leafs),
            (&self.false_ids, &self.false_leafs),
        ] {
            let is_leaf = leaf.get(id).copied().unwrap_or(1) != 0;
            if !is_leaf {
                let next = index_of(child.get(id).copied().unwrap_or(-1))?;
                self.walk_members(next, sets, found, depth + 1)?;
            }
        }
        Ok(())
    }

    fn mode_code(&self, id: usize) -> Result<i64, String> {
        self.modes
            .get(id)
            .copied()
            .ok_or_else(|| format!("TreeEnsemble node {id} has no nodes_modes entry"))
    }
}

struct Unroll<'forest> {
    forest: &'forest Forest,
    input: String,
    scope: String,
    steps: Vec<BodyStep>,
    fresh: usize,
    columns: BTreeSet<i64>,
    conditions: BTreeMap<usize, String>,
}

impl<'forest> Unroll<'forest> {
    fn new(forest: &'forest Forest, node: &NodeProto<'_>) -> Self {
        Self {
            forest,
            input: node.input.first().copied().unwrap_or("").to_string(),
            scope: node
                .output
                .first()
                .copied()
                .unwrap_or(node.name)
                .to_string(),
            steps: Vec::new(),
            fresh: 0,
            columns: BTreeSet::new(),
            conditions: BTreeMap::new(),
        }
    }

    fn name(&mut self, role: &str) -> String {
        self.fresh += 1;
        format!("{}/tree_ensemble/{role}{}", self.scope, self.fresh)
    }

    fn literal(&mut self, value: ConstantLiteral) -> String {
        let (raw, typed) = (self.name("Raw"), self.name("Literal"));
        self.steps.push(BodyStep::float_constant(&raw, value));
        self.steps
            .push(BodyStep::new("CastLike", &[&raw, &self.input], &[&typed]));
        typed
    }

    fn column(&mut self, feature: i64) -> String {
        let column = format!("{}/tree_ensemble/Column{feature}", self.scope);
        if self.columns.insert(feature) {
            let index = format!("{column}/Index");
            self.steps.push(BodyStep::ints_constant(&index, &[feature]));
            self.steps
                .push(BodyStep::new("Gather", &[&self.input, &index], &[&column]).int("axis", 1));
        }
        column
    }

    fn compare(&mut self, id: usize) -> Result<String, String> {
        if let Some(cached) = self.conditions.get(&id) {
            return Ok(cached.clone());
        }
        let forest = self.forest;
        let feature = forest
            .features
            .get(id)
            .copied()
            .ok_or_else(|| format!("TreeEnsemble node {id} has no feature id"))?;
        let column = self.column(feature);
        let mode = Mode::from_code(forest.mode_code(id)?)
            .ok_or_else(|| format!("TreeEnsemble node {id} has an unknown mode"))?;
        let condition = match mode {
            Mode::Member => self.membership(id, &column)?,
            other => {
                let split = forest
                    .splits
                    .get(id)
                    .copied()
                    .ok_or_else(|| format!("TreeEnsemble node {id} has no split"))?;
                let literal = self.literal(split);
                self.relation(other, &column, &literal)
            }
        };
        self.conditions.insert(id, condition.clone());
        Ok(condition)
    }

    fn relation(&mut self, mode: Mode, column: &str, literal: &str) -> String {
        let (op, negate) = match mode {
            Mode::LessOrEqual => ("LessOrEqual", false),
            Mode::Less => ("Less", false),
            Mode::GreaterOrEqual => ("GreaterOrEqual", false),
            Mode::Greater => ("Greater", false),
            Mode::NotEqual => ("Equal", true),
            Mode::Equal | Mode::Member => ("Equal", false),
        };
        let hit = self.name("Hit");
        self.steps
            .push(BodyStep::new(op, &[column, literal], &[&hit]));
        if !negate {
            return hit;
        }
        let flipped = self.name("Flipped");
        self.steps.push(BodyStep::new("Not", &[&hit], &[&flipped]));
        flipped
    }

    fn membership(&mut self, id: usize, column: &str) -> Result<String, String> {
        let set = self.forest.members.get(&id).cloned().unwrap_or_default();
        let mut joined: Option<String> = None;
        for member in set {
            let literal = self.literal(member);
            let hit = self.relation(Mode::Equal, column, &literal);
            joined = Some(match joined {
                None => hit,
                Some(previous) => {
                    let either = self.name("Either");
                    self.steps
                        .push(BodyStep::new("Or", &[&previous, &hit], &[&either]));
                    either
                }
            });
        }
        joined.ok_or_else(|| format!("TreeEnsemble MEMBER node {id} has an empty membership set"))
    }

    fn leaf(&mut self, id: usize, target: usize) -> Result<String, String> {
        let forest = self.forest;
        let own = forest
            .leaf_targets
            .get(id)
            .copied()
            .ok_or_else(|| format!("TreeEnsemble leaf {id} has no target id"))?;
        let weight = forest
            .leaf_weights
            .get(id)
            .copied()
            .ok_or_else(|| format!("TreeEnsemble leaf {id} has no weight"))?;
        let share = if forest.average {
            weight / forest.roots.len() as ConstantLiteral
        } else {
            weight
        };
        Ok(self.literal(if own == target as i64 { share } else { 0.0 }))
    }

    fn branch(
        &mut self,
        id: usize,
        leaf: bool,
        target: usize,
        depth: usize,
    ) -> Result<String, String> {
        if leaf {
            return self.leaf(id, target);
        }
        if depth > self.forest.modes.len() {
            return Err("TreeEnsemble nodes form a cycle".to_string());
        }
        let forest = self.forest;
        let condition = self.compare(id)?;
        let onward = |ids: &[i64], leafs: &[i64]| -> Result<(usize, bool), String> {
            let next = ids
                .get(id)
                .copied()
                .ok_or_else(|| format!("TreeEnsemble node {id} has no child id"))?;
            Ok((index_of(next)?, leafs.get(id).copied().unwrap_or(1) != 0))
        };
        let (true_id, true_leaf) = onward(&forest.true_ids, &forest.true_leafs)?;
        let (false_id, false_leaf) = onward(&forest.false_ids, &forest.false_leafs)?;
        let yes = self.branch(true_id, true_leaf, target, depth + 1)?;
        let no = self.branch(false_id, false_leaf, target, depth + 1)?;
        let chosen = self.name("Chosen");
        self.steps
            .push(BodyStep::new("Where", &[&condition, &yes, &no], &[&chosen]));
        Ok(chosen)
    }

    fn tree(&mut self, root: i64, target: usize) -> Result<String, String> {
        let root = index_of(root)?;
        let leaf = self.forest.root_is_leaf(root);
        self.branch(root, leaf, target, 0)
    }

    fn target_total(&mut self, target: usize) -> Result<String, String> {
        let forest = self.forest;
        let mut total: Option<String> = None;
        for root in &forest.roots {
            let value = self.tree(*root, target)?;
            total = Some(match total {
                None => value,
                Some(previous) => {
                    let sum = self.name("Sum");
                    self.steps
                        .push(BodyStep::new("Add", &[&previous, &value], &[&sum]));
                    sum
                }
            });
        }
        total.ok_or_else(|| "TreeEnsemble has no tree_roots".to_string())
    }

    fn finish(mut self, output: &str) -> Result<Vec<BodyStep>, String> {
        let mut totals = Vec::new();
        for target in 0..self.forest.targets {
            totals.push(self.target_total(target)?);
        }
        let refs: Vec<&str> = totals.iter().map(String::as_str).collect();
        let join = if refs.len() == 1 {
            BodyStep::new("Identity", &refs, &[output])
        } else {
            BodyStep::new("Concat", &refs, &[output]).int("axis", 1)
        };
        self.steps.push(join);
        Ok(self.steps)
    }
}

pub(super) fn lower_tree_ensemble(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let forest = Forest::from_node(node)?;
    let output = node.output.first().copied().unwrap_or("");
    let body = Unroll::new(&forest, node)
        .finish(output)
        .map_err(|reason| reject(node, reason))?;
    lower_body(program, values, fold, &body)
}
