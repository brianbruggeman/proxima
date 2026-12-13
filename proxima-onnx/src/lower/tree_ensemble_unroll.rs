//! The chain builder behind [`super::tree_ensemble`]: each tree becomes a chain
//! of `Where`s over node comparisons, one chain per target. The forest it reads
//! carries the aggregate parameters as data:
//!
//! - `aggregate` picks the fold (`Add` for `SUM`/`AVERAGE`, `Min`, `Max`) and the
//!   neutral a leaf contributes to a target it does not own (zero, or plus or
//!   minus the largest finite value for `MIN`/`MAX`, as the reference starts
//!   its result, `op_tree_ensemble.py:240-243`);
//! - `divide_after_sum` moves `AVERAGE`'s divide from each leaf
//!   (`op_tree_ensemble.py:256`) to after the sum;
//! - `seeds` holds the literal each target's fold starts from, so a `-0.0`
//!   leaf sums to `+0.0` as the reference's zero-initialised result does;
//! - `bases` holds the literal added to each target after the fold and the
//!   divide (`op_tree_ensemble_regressor.py:103-105`), none when empty;
//! - `nan_follows_flag` sends a NaN feature by the node's flag for every mode,
//!   as `op_tree_ensemble_helper.py:64-65` does, so an unflagged `NEQ` node
//!   takes the false branch where IEEE would take the true one;
//! - `leaves` holds a list of `(target, weight)` per leaf;
//! - `tracks_true` makes a NaN feature take the true branch,
//!   `x[feature] <relation> value or isnan(x[feature])`
//!   (`op_tree_ensemble.py:73-76`).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::function::BodyStep;
use super::tree_ensemble::{Aggregate, Forest, Mode, index_of};
use crate::messages::NodeProto;

pub(super) struct Unroll<'forest> {
    forest: &'forest Forest,
    input: String,
    scope: String,
    steps: Vec<BodyStep>,
    fresh: usize,
    columns: BTreeSet<i64>,
    conditions: BTreeMap<usize, String>,
}

impl<'forest> Unroll<'forest> {
    pub(super) fn new(forest: &'forest Forest, node: &NodeProto<'_>) -> Self {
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

    pub(super) fn reading(mut self, input: &str) -> Self {
        self.input = input.to_string();
        self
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

    fn compare(&mut self, node_id: usize) -> Result<String, String> {
        if let Some(cached) = self.conditions.get(&node_id) {
            return Ok(cached.clone());
        }
        let forest = self.forest;
        let feature = forest
            .features
            .get(node_id)
            .copied()
            .ok_or_else(|| format!("TreeEnsemble node {node_id} has no feature id"))?;
        let column = self.column(feature);
        let mode = Mode::from_code(forest.mode_code(node_id)?)
            .ok_or_else(|| format!("TreeEnsemble node {node_id} has an unknown mode"))?;
        let relation = match mode {
            Mode::Member => self.membership(node_id, &column)?,
            other => {
                let split = forest
                    .splits
                    .get(node_id)
                    .copied()
                    .ok_or_else(|| format!("TreeEnsemble node {node_id} has no split"))?;
                let literal = self.literal(split);
                self.relation(other, &column, &literal)
            }
        };
        let condition = if forest.tracks_true(node_id) {
            self.tracking(&column, &relation)
        } else if forest.nan_follows_flag && matches!(mode, Mode::NotEqual) {
            self.untracked(&column, &relation)
        } else {
            relation
        };
        self.conditions.insert(node_id, condition.clone());
        Ok(condition)
    }

    fn tracking(&mut self, column: &str, relation: &str) -> String {
        let (missing, either) = (self.name("Missing"), self.name("Tracked"));
        self.steps
            .push(BodyStep::new("IsNaN", &[column], &[&missing]));
        self.steps
            .push(BodyStep::new("Or", &[&missing, relation], &[&either]));
        either
    }

    fn untracked(&mut self, column: &str, relation: &str) -> String {
        let (missing, present, both) = (
            self.name("Missing"),
            self.name("Present"),
            self.name("Held"),
        );
        self.steps
            .push(BodyStep::new("IsNaN", &[column], &[&missing]));
        self.steps
            .push(BodyStep::new("Not", &[&missing], &[&present]));
        self.steps
            .push(BodyStep::new("And", &[&present, relation], &[&both]));
        both
    }

    fn relation(&mut self, mode: Mode, column: &str, literal: &str) -> String {
        let (operation, negate) = match mode {
            Mode::LessOrEqual => ("LessOrEqual", false),
            Mode::Less => ("Less", false),
            Mode::GreaterOrEqual => ("GreaterOrEqual", false),
            Mode::Greater => ("Greater", false),
            Mode::NotEqual => ("Equal", true),
            Mode::Equal | Mode::Member => ("Equal", false),
        };
        let hit = self.name("Hit");
        self.steps
            .push(BodyStep::new(operation, &[column, literal], &[&hit]));
        if !negate {
            return hit;
        }
        let flipped = self.name("Flipped");
        self.steps.push(BodyStep::new("Not", &[&hit], &[&flipped]));
        flipped
    }

    fn membership(&mut self, node_id: usize, column: &str) -> Result<String, String> {
        let set = self
            .forest
            .members
            .get(&node_id)
            .cloned()
            .unwrap_or_default();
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
        joined.ok_or_else(|| {
            format!("TreeEnsemble MEMBER node {node_id} has an empty membership set")
        })
    }

    fn leaf(&mut self, node_id: usize, target: usize) -> Result<String, String> {
        let forest = self.forest;
        let entries = forest
            .leaves
            .get(node_id)
            .ok_or_else(|| format!("TreeEnsemble leaf {node_id} has no target id and weight"))?;
        let own = entries.iter().find(|(owner, _)| *owner == target as i64);
        let value = own.map_or(forest.aggregate.neutral(), |(_, weight)| {
            self.per_leaf_share(*weight)
        });
        Ok(self.literal(value))
    }

    fn per_leaf_share(&self, weight: ConstantLiteral) -> ConstantLiteral {
        let forest = self.forest;
        if forest.aggregate == Aggregate::Average && !forest.divide_after_sum {
            weight / forest.roots.len() as ConstantLiteral
        } else {
            weight
        }
    }

    fn branch(
        &mut self,
        node_id: usize,
        leaf: bool,
        target: usize,
        depth: usize,
    ) -> Result<String, String> {
        if leaf {
            return self.leaf(node_id, target);
        }
        if depth > self.forest.modes.len() {
            return Err("TreeEnsemble nodes form a cycle".to_string());
        }
        let forest = self.forest;
        let condition = self.compare(node_id)?;
        let onward = |ids: &[i64], leafs: &[i64]| -> Result<(usize, bool), String> {
            let next = ids
                .get(node_id)
                .copied()
                .ok_or_else(|| format!("TreeEnsemble node {node_id} has no child id"))?;
            Ok((
                index_of(next)?,
                leafs.get(node_id).copied().unwrap_or(1) != 0,
            ))
        };
        let (true_id, true_leaf) = onward(&forest.true_ids, &forest.true_leafs)?;
        let (false_id, false_leaf) = onward(&forest.false_ids, &forest.false_leafs)?;
        let yes = self.branch(true_id, true_leaf, target, depth + 1)?;
        let otherwise = self.branch(false_id, false_leaf, target, depth + 1)?;
        let chosen = self.name("Chosen");
        self.steps.push(BodyStep::new(
            "Where",
            &[&condition, &yes, &otherwise],
            &[&chosen],
        ));
        Ok(chosen)
    }

    fn tree(&mut self, root: i64, target: usize) -> Result<String, String> {
        let root = index_of(root)?;
        let leaf = self.forest.root_is_leaf(root);
        self.branch(root, leaf, target, 0)
    }

    fn target_total(&mut self, target: usize) -> Result<String, String> {
        let forest = self.forest;
        let seed = forest
            .seeds
            .get(target)
            .copied()
            .ok_or_else(|| format!("TreeEnsemble target {target} has no seed"))?;
        let mut total = self.literal(seed);
        for root in &forest.roots {
            let value = self.tree(*root, target)?;
            let folded = self.name("Fold");
            let operation = forest.aggregate.fold_op();
            self.steps
                .push(BodyStep::new(operation, &[&total, &value], &[&folded]));
            total = folded;
        }
        if forest.aggregate == Aggregate::Average && forest.divide_after_sum {
            total = self.divide_by_trees(&total);
        }
        Ok(self.add_base(total, target))
    }

    fn add_base(&mut self, total: String, target: usize) -> String {
        let Some(base) = self.forest.bases.get(target).copied() else {
            return total;
        };
        let literal = self.literal(base);
        let shifted = self.name("Base");
        self.steps
            .push(BodyStep::new("Add", &[&total, &literal], &[&shifted]));
        shifted
    }

    fn divide_by_trees(&mut self, total: &str) -> String {
        let count = self.literal(self.forest.roots.len() as ConstantLiteral);
        let mean = self.name("Mean");
        self.steps
            .push(BodyStep::new("Div", &[total, &count], &[&mean]));
        mean
    }

    pub(super) fn totals(mut self) -> Result<(Vec<BodyStep>, Vec<String>), String> {
        if self.forest.roots.is_empty() {
            return Err("TreeEnsemble has no tree_roots".to_string());
        }
        let mut totals = Vec::new();
        for target in 0..self.forest.targets {
            totals.push(self.target_total(target)?);
        }
        Ok((self.steps, totals))
    }

    pub(super) fn finish(self, output: &str) -> Result<Vec<BodyStep>, String> {
        let (mut steps, totals) = self.totals()?;
        let refs: Vec<&str> = totals.iter().map(String::as_str).collect();
        let join = if refs.len() == 1 {
            BodyStep::new("Identity", &refs, &[output])
        } else {
            BodyStep::new("Concat", &refs, &[output]).int("axis", 1)
        };
        steps.push(join);
        Ok(steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stump(aggregate: Aggregate, divide_after_sum: bool) -> Forest {
        Forest {
            splits: alloc::vec![1.0],
            features: alloc::vec![0],
            modes: alloc::vec![0],
            true_ids: alloc::vec![0],
            false_ids: alloc::vec![1],
            true_leafs: alloc::vec![1],
            false_leafs: alloc::vec![1],
            leaves: alloc::vec![
                alloc::vec![(0, 1.0), (1, 2.0)],
                alloc::vec![(0, 3.0), (1, 4.0)]
            ],
            roots: alloc::vec![0],
            targets: 2,
            aggregate,
            divide_after_sum,
            seeds: alloc::vec![0.5, 0.25],
            bases: Vec::new(),
            nan_follows_flag: false,
            tracks_true: alloc::vec![1],
            members: BTreeMap::new(),
        }
    }

    fn ops(forest: &Forest) -> Vec<&'static str> {
        let node = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["y"],
            ..NodeProto::default()
        };
        let steps = Unroll::new(forest, &node)
            .finish("y")
            .expect("the stump unrolls");
        steps.iter().map(BodyStep::op_type).collect()
    }

    fn count(listed: &[&str], operation: &str) -> usize {
        listed.iter().filter(|name| **name == operation).count()
    }

    #[test]
    fn dividing_after_the_sum_adds_one_div_per_target() {
        let listed = ops(&stump(Aggregate::Average, true));
        assert_eq!(count(&listed, "Div"), 2);
        assert_ne!(count(&listed, "Div"), 0, "the control has no divide");
    }

    #[test]
    fn dividing_per_leaf_adds_no_div() {
        assert_eq!(count(&ops(&stump(Aggregate::Average, false)), "Div"), 0);
    }

    #[test]
    fn a_two_target_leaf_feeds_one_chain_per_target_seeded_once() {
        let listed = ops(&stump(Aggregate::Sum, false));
        assert_eq!(count(&listed, "Where"), 2, "one select per target");
        assert_eq!(count(&listed, "Add"), 2, "one seeded fold per target");
        assert_eq!(count(&listed, "Concat"), 1);
    }

    #[test]
    fn a_tracked_node_tests_the_column_for_nan_once() {
        let listed = ops(&stump(Aggregate::Min, false));
        assert_eq!(count(&listed, "IsNaN"), 1);
        assert_eq!(count(&listed, "Min"), 2, "min folds replace the adds");
        assert_eq!(count(&listed, "Add"), 0);
    }
}
