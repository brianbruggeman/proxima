//! `TreeEnsemble` (`ai.onnx.ml` opset 5) unrolled at lower time into comparison
//! selects, following `op_tree_ensemble.py`. Every tree attribute is a
//! lower-time constant, so each tree becomes a chain of `Where`s over node
//! comparisons, one chain per target (the builder is
//! [`super::tree_ensemble_unroll`]):
//!
//! - a node compares `x[feature]` with its split by `nodes_modes`
//!   (`LEQ, LT, GTE, GT, EQ, NEQ`), or tests set membership (`MEMBER`), where
//!   the reference's `x[feature].item() in value` is an `Or` of `Equal`s; a node
//!   flagged in `nodes_missing_value_tracks_true` also takes the true branch on
//!   a NaN feature;
//! - a leaf is its weight for its own target and the aggregate's neutral
//!   otherwise, folded per target by `SUM`/`AVERAGE` (`Add`), `MIN` or `MAX`
//!   (`AVERAGE` divides each weight by the tree count, as `value / len(trees)`
//!   does);
//! - `membership_values` holds one NaN-terminated set per `MEMBER` node, taken
//!   in the order the reference builds nodes: a node, then its true branch,
//!   then its false branch, trees in `tree_roots` order.
//!
//! A `post_transform` other than `NONE` is refused by name.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::lower_body;
use super::tree_ensemble_unroll::Unroll;
use super::{
    FoldState, LowerError, Value, attr_int, attr_ints_or, decode_numeric_tensor, find_attr,
};
use crate::messages::NodeProto;

#[derive(Clone, Copy)]
pub(super) enum Mode {
    LessOrEqual,
    Less,
    GreaterOrEqual,
    Greater,
    Equal,
    NotEqual,
    Member,
}

impl Mode {
    pub(super) fn from_code(code: i64) -> Option<Self> {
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

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Aggregate {
    Average,
    Sum,
    Min,
    Max,
}

impl Aggregate {
    pub(super) fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::Average),
            1 => Some(Self::Sum),
            2 => Some(Self::Min),
            3 => Some(Self::Max),
            _ => None,
        }
    }

    pub(super) fn neutral(self) -> ConstantLiteral {
        match self {
            Self::Min => ConstantLiteral::MAX,
            Self::Max => ConstantLiteral::MIN,
            Self::Average | Self::Sum => 0.0,
        }
    }

    pub(super) fn fold_op(self) -> &'static str {
        match self {
            Self::Min => "Min",
            Self::Max => "Max",
            Self::Average | Self::Sum => "Add",
        }
    }
}

pub(super) struct Forest {
    pub(super) splits: Vec<ConstantLiteral>,
    pub(super) features: Vec<i64>,
    pub(super) modes: Vec<i64>,
    pub(super) true_ids: Vec<i64>,
    pub(super) false_ids: Vec<i64>,
    pub(super) true_leafs: Vec<i64>,
    pub(super) false_leafs: Vec<i64>,
    pub(super) leaves: Vec<Vec<(i64, ConstantLiteral)>>,
    pub(super) roots: Vec<i64>,
    pub(super) targets: usize,
    pub(super) aggregate: Aggregate,
    pub(super) divide_after_sum: bool,
    pub(super) seeds: Vec<ConstantLiteral>,
    pub(super) bases: Vec<ConstantLiteral>,
    pub(super) nan_follows_flag: bool,
    pub(super) tracks_true: Vec<i64>,
    pub(super) members: BTreeMap<usize, Vec<ConstantLiteral>>,
}

fn tensor_attr(node: &NodeProto<'_>, name: &str) -> Result<Vec<ConstantLiteral>, LowerError> {
    find_attr(node, name)
        .and_then(|attribute| attribute.t.as_ref())
        .map_or_else(|| Ok(Vec::new()), decode_numeric_tensor)
}

pub(super) fn index_of(value: i64) -> Result<usize, String> {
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
        let code = attr_int(node, "aggregate_function").unwrap_or(1);
        let aggregate = Aggregate::from_code(code).ok_or_else(|| {
            reject(
                node,
                format!("TreeEnsemble aggregate_function {code} is not AVERAGE, SUM, MIN or MAX"),
            )
        })?;
        if attr_int(node, "post_transform").unwrap_or(0) != 0 {
            return Err(reject(
                node,
                "TreeEnsemble post_transform other than NONE is not lowered".to_string(),
            ));
        }
        let targets = usize::try_from(attr_int(node, "n_targets").unwrap_or(0)).unwrap_or(0);
        let leaf_targets = attr_ints_or(node, "leaf_targetids", &[]);
        let leaf_weights = tensor_attr(node, "leaf_weights")?;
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
            leaves: leaf_targets
                .iter()
                .zip(&leaf_weights)
                .map(|(target, weight)| Vec::from([(*target, *weight)]))
                .collect(),
            roots: attr_ints_or(node, "tree_roots", &[]),
            targets,
            aggregate,
            divide_after_sum: false,
            seeds: alloc::vec![aggregate.neutral(); targets],
            bases: Vec::new(),
            nan_follows_flag: false,
            tracks_true: attr_ints_or(node, "nodes_missing_value_tracks_true", &[]),
            members: BTreeMap::new(),
        };
        forest.members = forest
            .assign_members(&tensor_attr(node, "membership_values")?)
            .map_err(|reason| reject(node, reason))?;
        Ok(forest)
    }

    pub(super) fn tracks_true(&self, node_id: usize) -> bool {
        self.tracks_true.get(node_id).is_some_and(|flag| *flag != 0)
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

    pub(super) fn root_is_leaf(&self, root: usize) -> bool {
        let entry_at_root = |list: &[i64]| list.get(root).copied();
        entry_at_root(&self.true_leafs) != Some(0)
            && entry_at_root(&self.false_leafs) != Some(0)
            && entry_at_root(&self.true_ids) == entry_at_root(&self.false_ids)
    }

    fn walk_members(
        &self,
        node_id: usize,
        sets: &mut impl Iterator<Item = Vec<ConstantLiteral>>,
        found: &mut BTreeMap<usize, Vec<ConstantLiteral>>,
        depth: usize,
    ) -> Result<(), String> {
        if depth > self.modes.len() {
            return Err("TreeEnsemble nodes form a cycle".to_string());
        }
        if Mode::from_code(self.mode_code(node_id)?).is_none() {
            return Err(format!(
                "TreeEnsemble nodes_modes entry {} is not a mode",
                self.mode_code(node_id)?
            ));
        }
        if self.mode_code(node_id)? == 6 {
            let set = sets.next().ok_or_else(|| {
                "TreeEnsemble has a MEMBER node without a membership set".to_string()
            })?;
            found.insert(node_id, set);
        }
        for (child, leaf) in [
            (&self.true_ids, &self.true_leafs),
            (&self.false_ids, &self.false_leafs),
        ] {
            let is_leaf = leaf.get(node_id).copied().unwrap_or(1) != 0;
            if !is_leaf {
                let next = index_of(child.get(node_id).copied().unwrap_or(-1))?;
                self.walk_members(next, sets, found, depth + 1)?;
            }
        }
        Ok(())
    }

    pub(super) fn mode_code(&self, node_id: usize) -> Result<i64, String> {
        self.modes
            .get(node_id)
            .copied()
            .ok_or_else(|| format!("TreeEnsemble node {node_id} has no nodes_modes entry"))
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
