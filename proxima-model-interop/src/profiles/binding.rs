//! Binding profiles: the names a checkpoint's tensor directory uses that a
//! lowered program's `Op::Input` leaves do not, one embedded TOML file per
//! family plus a `default.toml` every family inherits.
//!
//! [`crate::bind_leaves::bind_program_leaves`] walks the leaves of a lowered
//! program and looks each one up in the GGUF tensor directory. A leaf the
//! directory names exactly binds as is. A leaf it does not name falls through
//! to the first [`TensorAlias`] that matches, so a tied output projection, a
//! fused tensor the program splits, or a tensor stored under a different name
//! is data here and never a branch in the binder.
//!
//! This directory is the only place a family name appears, the same rule
//! [`super::family_profile`] states for the descriptor profiles. A family with
//! no file in `binding/` binds with the defaults alone.

use bon::Builder;
use conflaguration::{Error, Settings, Validate, ValidationMessage};
use serde::{Deserialize, Serialize};

use crate::error::InteropError;

const DEFAULT_BINDING: &str = include_str!("binding/default.toml");

const FAMILY_BINDINGS: &[(&str, &str)] = &[
    ("gemma4", include_str!("binding/gemma4.toml")),
    ("qwen35", include_str!("binding/qwen35.toml")),
    ("qwen35moe", include_str!("binding/qwen35moe.toml")),
    ("lfm2", include_str!("binding/lfm2.toml")),
    ("lfm2moe", include_str!("binding/lfm2.toml")),
    ("granitemoe", include_str!("binding/granitemoe.toml")),
];

/// One way a program leaf is satisfied by tensors the directory names
/// differently. `leaf` and every `from` are name suffixes that must start at a
/// `.` boundary (or at the start of the name), and the text before the `leaf`
/// suffix is carried onto each `from`, so `blk.7.` is preserved across the
/// rewrite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TensorAlias {
    /// The leaf reads another tensor's bytes under its own name (a tied output
    /// projection reading the embedding table).
    Rename { leaf: String, from: String },
    /// Directory scale stored as a residual around one.
    UnitOffset { leaf: String, from: String },
    /// Directory parameter stored as the logarithm of its negative.
    NegativeExp { leaf: String, from: String },
    /// The leaf is part `part` of `of` equal slices of one fused tensor's row
    /// axis (`ne1`), taken within every outer index of any axis beyond it.
    Part {
        leaf: String,
        from: String,
        part: u32,
        of: u32,
    },
    /// Consecutive groups of output rows from a fused matrix. The first
    /// group is zero based. All planes use the same logical row boundaries.
    Parts {
        leaf: String,
        from: String,
        first: u32,
        count: u32,
        of: u32,
    },
    /// The leaf is the in-order concatenation of several tensors, bound as one
    /// packed operand.
    Join { leaf: String, from: Vec<String> },
    /// Concatenate complete equal-width group ranges within each output row.
    Columns { leaf: String, from: Vec<String> },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RowGroups {
    pub first: u32,
    pub count: u32,
    pub of: u32,
}

impl RowGroups {
    pub fn valid(self) -> bool {
        self.count != 0 && self.first < self.of && self.count <= self.of - self.first
    }

    pub fn fits(self, rows: u64) -> bool {
        self.valid() && rows.is_multiple_of(u64::from(self.of))
    }

    /// Once the shape is checked, the same groups slice codes and metadata
    /// even though their physical row strides differ.
    pub fn range(self, len: usize) -> core::ops::Range<usize> {
        let stride = len / self.of as usize;
        let start = self.first as usize * stride;
        start..start + self.count as usize * stride
    }
}

impl TensorAlias {
    pub(crate) fn row_groups(&self) -> Option<RowGroups> {
        match *self {
            Self::Part { part, of, .. } => Some(RowGroups { first: part, count: 1, of }),
            Self::Parts { first, count, of, .. } => Some(RowGroups { first, count, of }),
            _ => None,
        }
    }

    fn leaf(&self) -> &str {
        match self {
            Self::Rename { leaf, .. } | Self::Part { leaf, .. } | Self::Parts { leaf, .. } | Self::Join { leaf, .. }
            | Self::UnitOffset { leaf, .. } | Self::NegativeExp { leaf, .. }
            | Self::Columns { leaf, .. } => leaf,
        }
    }
}

/// How one family's tensor directory differs from its lowered program's
/// leaves. Every field defaults to empty, so a family that needs nothing
/// ships no file.
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Deserialize, Serialize, Settings)]
#[builder(derive(Clone, Debug))]
#[serde(deny_unknown_fields, default)]
pub struct BindingProfile {
    /// Tried in order after an exact directory match fails; first match wins.
    #[serde(rename = "alias")]
    #[setting(skip)]
    #[builder(default)]
    pub aliases: Vec<TensorAlias>,
    /// Leaf name suffixes bound as owned `f32`, decoded from whatever codec
    /// the file stores, instead of staying packed.
    #[setting(skip)]
    #[builder(default)]
    pub decode_f32: Vec<String>,
    /// Tensors bound by name although no leaf reads them: a lookup table a
    /// step input derives its values from.
    #[setting(skip)]
    #[builder(default)]
    pub extra: Vec<String>,
    /// Format-level tensors (GGUF `rope_freqs.weight`, the per-pair RoPE
    /// frequency factors) bound by name when the directory carries them and
    /// skipped when it does not, for every family: their meaning is fixed by
    /// the file format, not by an architecture.
    #[setting(skip)]
    #[builder(default)]
    pub optional: Vec<String>,
    /// Tensor-name prefixes the text forward graph never reads, matched from
    /// the start of the name: a vision tower (`v.`, `mm.`) or a multi-token
    /// prediction draft head (`mtp.`) stored beside the trunk. The census
    /// accepts them; nothing binds, decodes or makes them resident.
    #[setting(skip)]
    #[builder(default)]
    pub unread_prefixes: Vec<String>,
}

impl Validate for BindingProfile {
    fn validate(&self) -> conflaguration::Result<()> {
        let errors: Vec<ValidationMessage> = self
            .aliases
            .iter()
            .enumerate()
            .filter_map(|(index, alias)| alias_violation(alias).map(|rule| (index, rule)))
            .map(|(index, rule)| ValidationMessage::new(format!("alias[{index}]"), rule))
            .collect();
        if errors.is_empty() {
            Ok(())
        } else {
            Err(Error::Validation { errors })
        }
    }
}

fn alias_violation(alias: &TensorAlias) -> Option<&'static str> {
    match alias {
        TensorAlias::Part { of: 0, .. } => Some("`of` must be at least 1"),
        TensorAlias::Part { part, of, .. } if part >= of => Some("`part` must be less than `of`"),
        TensorAlias::Parts { .. } if !alias.row_groups().is_some_and(RowGroups::valid) =>
            Some("row groups must select a nonempty range within `of`"),
        TensorAlias::Join { from, .. } | TensorAlias::Columns { from, .. } if from.is_empty() => Some("`from` must name a tensor"),
        _ => None,
    }
}

/// The text before `suffix` when `name` ends with `suffix` at a `.` boundary:
/// `""` for a whole-name match, `"blk.7."` for `blk.7.ssm_in.weight`.
pub(crate) fn name_prefix_before<'name>(name: &'name str, suffix: &str) -> Option<&'name str> {
    let prefix = name.strip_suffix(suffix)?;
    (prefix.is_empty() || prefix.ends_with('.')).then_some(prefix)
}

impl BindingProfile {
    /// Extend the ordered suffixes materialized in the native decoder layout.
    pub(crate) fn extend_host_decodes(&mut self, suffixes: Vec<String>) {
        self.decode_f32.extend(suffixes);
    }

    /// Every alias whose `leaf` suffix ends `name`, in precedence order, each
    /// with the prefix to put back in front of its sources. A caller takes the
    /// first one whose sources the tensor directory actually has.
    pub fn aliases_for<'profile, 'name>(
        &'profile self,
        name: &'name str,
    ) -> impl Iterator<Item = (&'profile TensorAlias, &'name str)> {
        self.aliases
            .iter()
            .filter_map(move |alias| Some((alias, name_prefix_before(name, alias.leaf())?)))
    }

    /// `true` when `name` ends with one of [`Self::decode_f32`] at a `.`
    /// boundary.
    #[must_use]
    pub fn decodes_to_f32(&self, name: &str) -> bool {
        self.decode_f32
            .iter()
            .any(|suffix| name_prefix_before(name, suffix).is_some())
    }

    /// `true` when `name` is a tensor no program leaf reads that the binder
    /// still claims: one of [`Self::extra`] or [`Self::optional`].
    #[must_use]
    pub fn claims_extra(&self, name: &str) -> bool {
        self.extra
            .iter()
            .chain(&self.optional)
            .any(|extra| extra == name)
    }

    /// `true` when `name` starts with one of [`Self::unread_prefixes`]: the
    /// census claims it and the binder never touches it.
    #[must_use]
    pub fn is_unread(&self, name: &str) -> bool {
        self.unread_prefixes
            .iter()
            .any(|prefix| name.starts_with(prefix.as_str()))
    }

    fn inherits(self, defaults: Self) -> Self {
        Self {
            unread_prefixes: self
                .unread_prefixes
                .into_iter()
                .chain(defaults.unread_prefixes)
                .collect(),
            aliases: self.aliases.into_iter().chain(defaults.aliases).collect(),
            optional: self.optional.into_iter().chain(defaults.optional).collect(),
            ..self
        }
    }
}

fn parse(family: &str, text: &str) -> Result<BindingProfile, InteropError> {
    let profile: BindingProfile =
        conflaguration::from_toml_str(text).map_err(|error| invalid(family, error.to_string()))?;
    profile
        .validate()
        .map_err(|error| invalid(family, error.to_string()))?;
    Ok(profile)
}

fn invalid(family: &str, message: String) -> InteropError {
    InteropError::InvalidBindingProfile {
        family: family.into(),
        message,
    }
}

/// The [`BindingProfile`] for `family` (`general.architecture`): the family's
/// own file layered over the defaults, or the defaults alone when the family
/// ships none.
///
/// # Errors
///
/// [`InteropError::InvalidBindingProfile`] when an embedded file does not
/// parse.
pub fn binding_profile(family: &str) -> Result<BindingProfile, InteropError> {
    let defaults = parse("default", DEFAULT_BINDING)?;
    match FAMILY_BINDINGS.iter().find(|(name, _)| *name == family) {
        Some((_, text)) => Ok(parse(family, text)?.inherits(defaults)),
        None => Ok(defaults),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn every_embedded_binding_file_parses() {
        assert_eq!(
            FAMILY_BINDINGS.len(),
            6,
            "one row per embedded family string"
        );
        for (family, _) in FAMILY_BINDINGS {
            binding_profile(family).unwrap_or_else(|error| panic!("{family}: {error}"));
        }
    }

    #[test]
    fn a_family_without_a_file_binds_with_the_defaults_alone() {
        let profile = binding_profile("llama").expect("defaults parse");

        assert_eq!(profile, parse("default", DEFAULT_BINDING).unwrap());
        assert!(profile.decode_f32.is_empty() && profile.extra.is_empty());
    }

    #[test]
    fn an_alias_matches_only_at_a_dot_boundary() {
        let profile = binding_profile("llama").expect("defaults parse");

        assert!(profile.aliases_for("output.weight").next().is_some());
        assert!(
            profile
                .aliases_for("blk.0.attn_output.weight")
                .next()
                .is_none()
        );
    }

    #[test]
    fn the_layer_prefix_is_carried_onto_the_alias_source() {
        let profile = binding_profile("qwen35").expect("qwen35 parses");

        let (alias, prefix) = profile
            .aliases_for("blk.12.ssm_in.weight")
            .next()
            .expect("ssm_in aliases");

        assert_eq!(prefix, "blk.12.");
        assert!(matches!(alias, TensorAlias::Rename { from, .. } if from == "attn_qkv.weight"));
    }

    #[test]
    fn a_family_alias_outranks_the_default_that_names_the_same_leaf() {
        let family = parse(
            "fixture",
            "[[alias]]\nkind = \"rename\"\nleaf = \"output.weight\"\nfrom = \"lm_head.weight\"\n",
        )
        .unwrap()
        .inherits(parse("default", DEFAULT_BINDING).unwrap());

        let (alias, _) = family
            .aliases_for("output.weight")
            .next()
            .expect("output aliases");

        assert!(matches!(alias, TensorAlias::Rename { from, .. } if from == "lm_head.weight"));
    }

    #[test]
    fn an_unknown_key_is_refused() {
        let refused = parse("fixture", "decode = [\"x\"]\n");

        assert!(matches!(
            refused,
            Err(InteropError::InvalidBindingProfile { .. })
        ));
    }

    #[test]
    fn the_gemma4_file_binds_the_rope_factor_table_the_sliding_step_reads() {
        let profile = binding_profile("gemma4").expect("gemma4 parses");

        assert_eq!(profile.extra, ["rope_freqs.weight"]);
    }

    #[test]
    fn the_default_file_equals_its_fluent_build() {
        let built = BindingProfile::builder()
            .aliases(vec![
                TensorAlias::Rename {
                    leaf: "output.weight".into(),
                    from: "token_embd.weight".into(),
                },
                TensorAlias::Part {
                    leaf: "ffn_gate_exps.weight".into(),
                    from: "ffn_gate_up_exps.weight".into(),
                    part: 0,
                    of: 2,
                },
                TensorAlias::Part {
                    leaf: "ffn_up_exps.weight".into(),
                    from: "ffn_gate_up_exps.weight".into(),
                    part: 1,
                    of: 2,
                },
                TensorAlias::Join {
                    leaf: "ffn_gate_up.weight".into(),
                    from: vec!["ffn_gate.weight".into(), "ffn_up.weight".into()],
                },
                TensorAlias::Join {
                    leaf: "attn_qkv.weight".into(),
                    from: vec![
                        "attn_q.weight".into(),
                        "attn_k.weight".into(),
                        "attn_v.weight".into(),
                    ],
                },
            ])
            .optional(vec!["rope_freqs.weight".into()])
            .unread_prefixes(vec!["v.".into(), "mm.".into(), "mtp.".into()])
            .build();

        let loaded = parse("default", DEFAULT_BINDING).expect("default.toml loads");

        assert_eq!(built, loaded);
        assert!(built.validate().is_ok());
    }

    const TENSOR_NAME_FIXTURES: &[(&str, &str)] = &[
        ("flint", include_str!("../../tests/fixtures/tensor_names/flint.txt")),
        ("gemma4", include_str!("../../tests/fixtures/tensor_names/gemma4.txt")),
        ("granite4", include_str!("../../tests/fixtures/tensor_names/granite4.txt")),
        ("granitemoe", include_str!("../../tests/fixtures/tensor_names/granitemoe.txt")),
        ("lfm2", include_str!("../../tests/fixtures/tensor_names/lfm2.txt")),
        ("llama", include_str!("../../tests/fixtures/tensor_names/llama.txt")),
        ("qwen25", include_str!("../../tests/fixtures/tensor_names/qwen25.txt")),
        ("qwen3", include_str!("../../tests/fixtures/tensor_names/qwen3.txt")),
    ];

    #[test]
    fn no_unread_prefix_matches_a_trunk_tensor_of_any_fixture_model() {
        let profile = binding_profile("llama").expect("defaults parse");
        let mut checked = 0;

        for (model, listing) in TENSOR_NAME_FIXTURES {
            for name in listing.lines().filter_map(|line| line.strip_prefix("tensor name=")) {
                let name = name.split_whitespace().next().expect("a name follows the key");
                assert!(!profile.is_unread(name), "{model}: trunk tensor {name} is unread");
                checked += 1;
            }
        }

        assert!(checked > 2000, "the fixtures name real tensors, got {checked}");
    }

    #[test]
    fn the_unread_prefixes_match_from_the_start_of_the_name() {
        let profile = binding_profile("qwen35").expect("qwen35 parses");

        assert!(profile.is_unread("mtp.fc.weight"));
        assert!(profile.is_unread("v.blk.0.attn_k.bias"));
        assert!(profile.is_unread("mm.input_projection.weight"));
        assert!(!profile.is_unread("blk.3.attn_v.weight"));
    }

    #[test]
    fn a_part_index_outside_its_slice_count_is_refused() {
        let refused = parse(
            "fixture",
            "[[alias]]\nkind = \"part\"\nleaf = \"ffn_up_exps.weight\"\nfrom = \"fused.weight\"\npart = 2\nof = 2\n",
        );

        assert!(matches!(
            refused,
            Err(InteropError::InvalidBindingProfile { message, .. }) if message.contains("alias[0]")
        ));
    }

    #[test]
    fn a_join_with_no_sources_is_refused() {
        let refused = parse(
            "fixture",
            "[[alias]]\nkind = \"join\"\nleaf = \"attn_qkv.weight\"\nfrom = []\n",
        );

        assert!(matches!(
            refused,
            Err(InteropError::InvalidBindingProfile { .. })
        ));
    }

    #[test]
    fn the_moe_hybrid_decodes_its_two_small_projections_to_f32() {
        let profile = binding_profile("qwen35moe").expect("qwen35moe parses");

        assert!(profile.decodes_to_f32("blk.3.ssm_alpha.weight"));
        assert!(!profile.decodes_to_f32("blk.3.ssm_out.weight"));
    }
}
