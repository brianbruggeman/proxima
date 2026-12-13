//! The opset-1 tree attribute layout (`TreeEnsembleRegressor`,
//! `TreeEnsembleClassifier`) converted into the [`Forest`] the chain builder
//! [`super::tree_ensemble_unroll`] reads, following `op_tree_ensemble_helper.py`:
//!
//! - node ids are per tree and a node is found by `(treeid, nodeid)` (`:48-53`),
//!   the last duplicate winning;
//! - a tree's root is the first array position of its tree id (`:45-47`) and
//!   trees run in sorted tree-id order (`:44`, `:99-101`);
//! - a `LEAF` node is a leaf, its weights keyed by `(treeid, nodeid)`;
//! - `nodes_missing_value_tracks_true[index] >= 1` is the NaN flag (`:65`);
//! - the list attributes are read, and the `_as_tensor` form only as a fallback,
//!   a wide one refused because it narrows.
//!
//! A leaf keeps its array position as its leaf index, so a root that is a leaf
//! is the degenerate tree the builder already knows.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::size_of;

use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::tree_ensemble::{Aggregate, Forest};
use super::{LowerError, decode_numeric_tensor, element_format, find_attr};
use crate::messages::NodeProto;

const MODES: [(&[u8], Option<i64>); 7] = [
    (b"BRANCH_LEQ", Some(0)),
    (b"BRANCH_LT", Some(1)),
    (b"BRANCH_GTE", Some(2)),
    (b"BRANCH_GT", Some(3)),
    (b"BRANCH_EQ", Some(4)),
    (b"BRANCH_NEQ", Some(5)),
    (b"LEAF", None),
];

pub(super) struct Entry {
    pub(super) tree: i64,
    pub(super) node: i64,
    pub(super) target: i64,
    pub(super) weight: ConstantLiteral,
}

struct Layout {
    tree_ids: Vec<i64>,
    node_ids: Vec<i64>,
    features: Vec<i64>,
    values: Vec<ConstantLiteral>,
    modes: Vec<Option<i64>>,
    true_ids: Vec<i64>,
    false_ids: Vec<i64>,
    tracks: Vec<i64>,
}

pub(super) fn floats_or_tensor(
    node: &NodeProto<'_>,
    list: &str,
    tensor: &str,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let listed = find_attr(node, list).map(|attribute| attribute.floats.clone());
    if let Some(values) = listed.filter(|values| !values.is_empty()) {
        return Ok(values);
    }
    let Some(held) = find_attr(node, tensor).and_then(|attribute| attribute.t.as_ref()) else {
        return Ok(Vec::new());
    };
    let wide = element_format(held.data_type)?
        .to_dtype()
        .is_some_and(|dtype| dtype.is_float() && dtype.size_bytes() > size_of::<ConstantLiteral>());
    if wide {
        let reason = format!("{tensor} is wider than the words lowering carries");
        return Err(reject(node, reason));
    }
    decode_numeric_tensor(held)
}

pub(super) fn ints_of(node: &NodeProto<'_>, name: &str) -> Vec<i64> {
    find_attr(node, name).map_or_else(Vec::new, |attribute| attribute.ints.clone())
}

fn refuse_uneven_entries(
    node: &NodeProto<'_>,
    names: [&str; 4],
    lengths: [usize; 4],
) -> Result<(), LowerError> {
    if lengths.iter().any(|length| *length != lengths[0]) {
        let [trees, nodes, ids, weights] = names;
        let reason = format!(
            "{trees}, {nodes}, {ids} and {weights} differ in length ({})",
            lengths[0]
        );
        return Err(reject(node, reason));
    }
    Ok(())
}

pub(super) fn entries_named(
    node: &NodeProto<'_>,
    names: [&str; 4],
    (bound_name, bound): (&str, usize),
) -> Result<Vec<Entry>, LowerError> {
    let [tree_name, node_name, id_name, weight_name] = names;
    let trees = ints_of(node, tree_name);
    let nodes = ints_of(node, node_name);
    let ids = ints_of(node, id_name);
    let tensor = format!("{weight_name}_as_tensor");
    let weights = floats_or_tensor(node, weight_name, &tensor)?;
    let lengths = [trees.len(), nodes.len(), ids.len(), weights.len()];
    refuse_uneven_entries(node, names, lengths)?;
    let outside = |target: &&i64| usize::try_from(**target).map_or(true, |held| held >= bound);
    if let Some(target) = ids.iter().find(outside) {
        let reason = format!("{id_name} entry {target} is outside {bound_name} {bound}");
        return Err(reject(node, reason));
    }
    let rows = trees.iter().zip(&nodes).zip(&ids).zip(&weights);
    Ok(rows
        .map(|(((tree, node_id), target), weight)| Entry {
            tree: *tree,
            node: *node_id,
            target: *target,
            weight: *weight,
        })
        .collect())
}

pub(super) fn bases_named(
    node: &NodeProto<'_>,
    (bound_name, bound): (&str, usize),
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let listed = floats_or_tensor(node, "base_values", "base_values_as_tensor")?;
    match listed.len() {
        0 => Ok(Vec::new()),
        1 => Ok(alloc::vec![listed[0]; bound]),
        held if held == bound => Ok(listed),
        held => {
            let reason = format!("base_values has {held} entries for {bound_name} {bound}");
            Err(reject(node, reason))
        }
    }
}

fn mode_of(node: &NodeProto<'_>, name: &[u8]) -> Result<Option<i64>, LowerError> {
    MODES
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, code)| *code)
        .ok_or_else(|| {
            let shown = String::from_utf8_lossy(name);
            let reason = format!("nodes_modes entry {shown:?} is not a branch mode or LEAF");
            reject(node, reason)
        })
}

impl Layout {
    fn read(node: &NodeProto<'_>) -> Result<Self, LowerError> {
        let names = find_attr(node, "nodes_modes").map_or(&[][..], |attr| attr.strings.as_slice());
        let modes = names
            .iter()
            .map(|name| mode_of(node, name))
            .collect::<Result<Vec<_>, _>>()?;
        let layout = Self {
            tree_ids: ints_of(node, "nodes_treeids"),
            node_ids: ints_of(node, "nodes_nodeids"),
            features: ints_of(node, "nodes_featureids"),
            values: floats_or_tensor(node, "nodes_values", "nodes_values_as_tensor")?,
            modes,
            true_ids: ints_of(node, "nodes_truenodeids"),
            false_ids: ints_of(node, "nodes_falsenodeids"),
            tracks: ints_of(node, "nodes_missing_value_tracks_true"),
        };
        layout.check_lengths(node)?;
        Ok(layout)
    }

    fn check_lengths(&self, node: &NodeProto<'_>) -> Result<(), LowerError> {
        let count = self.tree_ids.len();
        let lengths = [
            ("nodes_nodeids", self.node_ids.len()),
            ("nodes_featureids", self.features.len()),
            ("nodes_values", self.values.len()),
            ("nodes_modes", self.modes.len()),
            ("nodes_truenodeids", self.true_ids.len()),
            ("nodes_falsenodeids", self.false_ids.len()),
        ];
        if count == 0 {
            return Err(reject(node, String::from("nodes_treeids is empty")));
        }
        let tracks = ("nodes_missing_value_tracks_true", self.tracks.len());
        let absent_tracks = self.tracks.is_empty();
        let uneven = lengths
            .iter()
            .chain((!absent_tracks).then_some(&tracks))
            .find(|(_, length)| *length != count);
        match uneven {
            Some((name, length)) => {
                let reason = format!("{name} has {length} entries for {count} nodes_treeids");
                Err(reject(node, reason))
            }
            None => Ok(()),
        }
    }

    fn positions(&self) -> BTreeMap<(i64, i64), usize> {
        let pairs = self.tree_ids.iter().zip(&self.node_ids);
        pairs
            .enumerate()
            .map(|(position, (tree, node_id))| ((*tree, *node_id), position))
            .collect()
    }

    fn roots(&self) -> Vec<i64> {
        let sorted: BTreeSet<i64> = self.tree_ids.iter().copied().collect();
        sorted
            .iter()
            .filter_map(|tree| self.tree_ids.iter().position(|held| held == tree))
            .map(|position| position as i64)
            .collect()
    }

    fn child_at(
        &self,
        node: &NodeProto<'_>,
        positions: &BTreeMap<(i64, i64), usize>,
        (position, ids): (usize, &[i64]),
    ) -> Result<usize, LowerError> {
        if self.modes[position].is_none() {
            return Ok(position);
        }
        let key = (self.tree_ids[position], ids[position]);
        positions.get(&key).copied().ok_or_else(|| {
            let (tree, node_id) = key;
            reject(
                node,
                format!("tree {tree} node {node_id} is named as a child but absent"),
            )
        })
    }

    fn children(
        &self,
        node: &NodeProto<'_>,
        positions: &BTreeMap<(i64, i64), usize>,
        ids: &[i64],
    ) -> Result<(Vec<i64>, Vec<i64>), LowerError> {
        let mut found = Vec::new();
        let mut leafs = Vec::new();
        for position in 0..self.modes.len() {
            let child = self.child_at(node, positions, (position, ids))?;
            found.push(child as i64);
            leafs.push(i64::from(self.modes[child].is_none()));
        }
        Ok((found, leafs))
    }

    fn leaf_table(
        &self,
        node: &NodeProto<'_>,
        entries: &[Entry],
    ) -> Result<Vec<Vec<(i64, ConstantLiteral)>>, LowerError> {
        let positions = self.positions();
        let mut leaves = alloc::vec![Vec::new(); self.modes.len()];
        for entry in entries {
            let Some(position) = positions.get(&(entry.tree, entry.node)).copied() else {
                continue;
            };
            if self.modes[position].is_some() {
                continue;
            }
            if leaves[position]
                .iter()
                .any(|(target, _)| *target == entry.target)
            {
                let (tree, node_id, target) = (entry.tree, entry.node, entry.target);
                let reason =
                    format!("duplicate entry for tree {tree} node {node_id} target {target}");
                return Err(reject(node, reason));
            }
            leaves[position].push((entry.target, entry.weight));
        }
        self.refuse_bare_leaves(node, &leaves)?;
        Ok(leaves)
    }

    fn refuse_bare_leaves(
        &self,
        node: &NodeProto<'_>,
        leaves: &[Vec<(i64, ConstantLiteral)>],
    ) -> Result<(), LowerError> {
        let bare = leaves
            .iter()
            .enumerate()
            .find(|(position, held)| self.modes[*position].is_none() && held.is_empty());
        let Some((position, _)) = bare else {
            return Ok(());
        };
        let (tree, node_id) = (self.tree_ids[position], self.node_ids[position]);
        Err(reject(
            node,
            format!("leaf of tree {tree} node {node_id} has no target entry"),
        ))
    }

    fn refuse_one_leaf_roots(
        &self,
        node: &NodeProto<'_>,
        roots: &[i64],
        (true_ids, false_ids): (&[i64], &[i64]),
    ) -> Result<(), LowerError> {
        let shared = |root: &&i64| {
            let slot = **root as usize;
            self.modes[slot].is_some()
                && true_ids[slot] == false_ids[slot]
                && self.modes[true_ids[slot] as usize].is_none()
        };
        match roots.iter().find(shared) {
            Some(root) => {
                let tree = self.tree_ids[*root as usize];
                let reason = format!("root of tree {tree} sends both branches to one leaf");
                Err(reject(node, reason))
            }
            None => Ok(()),
        }
    }
}

pub(super) fn legacy_forest(
    node: &NodeProto<'_>,
    entries: &[Entry],
    targets: usize,
    aggregate: Aggregate,
) -> Result<Forest, LowerError> {
    let layout = Layout::read(node)?;
    let positions = layout.positions();
    let (true_ids, true_leafs) = layout.children(node, &positions, &layout.true_ids)?;
    let (false_ids, false_leafs) = layout.children(node, &positions, &layout.false_ids)?;
    let roots = layout.roots();
    layout.refuse_one_leaf_roots(node, &roots, (&true_ids, &false_ids))?;
    Ok(Forest {
        splits: layout.values.clone(),
        features: layout.features.clone(),
        modes: layout.modes.iter().map(|mode| mode.unwrap_or(0)).collect(),
        true_ids,
        false_ids,
        true_leafs,
        false_leafs,
        leaves: layout.leaf_table(node, entries)?,
        roots,
        targets,
        aggregate,
        divide_after_sum: true,
        seeds: alloc::vec![aggregate.neutral(); targets],
        bases: Vec::new(),
        nan_follows_flag: true,
        tracks_true: layout
            .tracks
            .iter()
            .map(|flag| i64::from(*flag >= 1))
            .collect(),
        members: BTreeMap::new(),
    })
}
