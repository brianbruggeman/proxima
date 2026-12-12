//! The serving seam's profile: built on the fly from a checkpoint's own header
//! plus the architecture facts, in place of a per-family row (PROXNUM-611).
//!
//! Teaching pointer: [`crate::families::infer`] matches the tensor directory to
//! a template, [`crate::families::infer_profile`] reads every field the file
//! states, and [`crate::families::ProfileFacts::settle`] fills the rest from
//! the [`FactsTable`]. [`ProfileSourceSettings`] is the switch, built the three
//! ways the other settings are: fluent, TOML and `PROXIMA_FAMILY_PROFILE_*` env.
//! The old row path stays compiled ([`crate::profiles::family_profile`]) as the
//! differential's incumbent and as the fallback for a checkpoint no template
//! matches, for a GGUF load whose facts refuse while its family has a row, and
//! for an HF load whose facts refuse or have no section.

use std::fs;

use bon::Builder;
use conflaguration::{Settings, Validate};
use proxima_gguf::pipe::ParsedGguf;
use proxima_tensor::spec::FamilyProfile;
use proxima_telemetry::warn;
use serde::{Deserialize, Serialize};

use crate::error::InteropError;
use crate::families::{
    ArchFacts, CheckpointSha, DecoderFamily, FactsTable, InferError, TensorShape, gguf_config,
    infer, infer_profile,
};
use crate::profiles::{family_profile, has_row};

const UNHASHED: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Which source builds the serving profile.
#[derive(Debug, Clone, PartialEq, Eq, Builder, Deserialize, Serialize, Settings, Validate)]
#[settings(prefix = "PROXIMA_FAMILY_PROFILE")]
#[builder(derive(Clone, Debug))]
#[serde(default)]
pub struct ProfileSourceSettings {
    /// `true` builds the profile from the header plus the facts table; `false`
    /// reads the per-family row.
    #[setting(default = true)]
    #[builder(default = true)]
    pub inferred: bool,
    /// A facts TOML replacing the embedded one.
    #[setting(default)]
    #[serde(default)]
    pub facts_file: Option<String>,
}

impl Default for ProfileSourceSettings {
    fn default() -> Self {
        Self::builder().build()
    }
}

impl ProfileSourceSettings {
    fn facts(&self, family: &str) -> Result<FactsTable, InteropError> {
        let invalid = |message: String| InteropError::InvalidFamilyProfile {
            family: family.into(),
            message,
        };
        match &self.facts_file {
            Some(path) => {
                let text = fs::read_to_string(path).map_err(|error| invalid(format!("{path}: {error}")))?;
                Ok(FactsTable::parse(&text)?)
            }
            None => Ok(FactsTable::builtin()?),
        }
    }
}

/// The profile `parsed`'s header and `settings`' facts describe, or `None` when
/// the checkpoint matches no family template, whatever its facts section, so
/// the caller keeps the row path. A checkpoint a template matches whose
/// architecture has no facts section settles against an empty section, so it
/// returns the `Unresolved` refusal naming the fields the file leaves open, or
/// the profile-read refusal, and never `None`.
///
/// # Errors
///
/// [`InteropError::FamilyFacts`] when a fact contradicts the file or a field is
/// still open after the facts; [`InteropError::InvalidFamilyProfile`] when the
/// family, the settings or the facts file cannot be read, or when the header's
/// gating code names no routing function; [`InteropError::TemplateRefused`] when
/// the decoder template refuses the checkpoint for a reason other than no family
/// matching.
pub fn inferred_profile(
    parsed: &ParsedGguf,
    architecture: &str,
    settings: &ProfileSourceSettings,
) -> Result<Option<FamilyProfile>, InteropError> {
    let invalid = |message: String| InteropError::InvalidFamilyProfile {
        family: architecture.into(),
        message,
    };
    let family = DecoderFamily::builtin().map_err(|error| invalid(error.to_string()))?;
    let templates = family.templates().map_err(|error| invalid(error.to_string()))?;
    let tensors: Vec<TensorShape> = parsed
        .tensors
        .iter()
        .map(|tensor| TensorShape {
            name: tensor.name.clone(),
            shape: tensor.dims.to_vec(),
        })
        .collect();
    let config = gguf_config(parsed);
    let sha = CheckpointSha::parse(UNHASHED).map_err(|error| invalid(error.to_string()))?;
    let inferred = match infer(&tensors, &config, &templates, sha) {
        Ok(inferred) => inferred,
        Err(InferError::NoFamily { unmet }) => {
            warn!(family = ?architecture, unmet = ?unmet, "no decoder template matches the checkpoint; no profile is inferred");
            return Ok(None);
        }
        Err(refusal) => {
            return Err(InteropError::TemplateRefused {
                family: architecture.into(),
                refusal,
            });
        }
    };
    let table = settings.facts(architecture)?;
    let empty_facts = ArchFacts::default();
    let facts = table.get(architecture).unwrap_or(&empty_facts);
    let read = infer_profile(&family, &inferred, &config).map_err(|error| invalid(error.to_string()))?;
    Ok(Some(read.settle(facts, architecture)?.into_profile(architecture)?))
}

/// The one place a GGUF load's family profile is resolved: the inferred
/// profile of [`inferred_profile`], or, transitionally and only here, the
/// per-family row when the facts refuse or have no section and the family has
/// a row (PROXNUM-624 and PROXNUM-625 delete that arm). Every GGUF header
/// reader takes the result; none looks a row up itself.
///
/// # Errors
///
/// [`InteropError::FamilyFacts`] when the facts file does not parse, or the
/// facts contradict the file or leave a field open, and the family has no
/// row; [`InteropError::InvalidFamilyProfile`] when the settings, the family
/// templates, the facts file or a row cannot be read, when the gating code
/// names no routing function, or when the family is not a plain file stem;
/// [`InteropError::MissingArchField`] when the family's arch-config file is
/// absent or lacks a field on the row path; [`InteropError::TemplateRefused`] when
/// the decoder template refuses the checkpoint for a reason other than no family
/// matching.
pub(crate) fn resolved_profile(parsed: &ParsedGguf, family: &str) -> Result<FamilyProfile, InteropError> {
    let settings = ProfileSourceSettings::from_env().map_err(|error| InteropError::InvalidFamilyProfile {
        family: family.into(),
        message: error.to_string(),
    })?;
    if settings.inferred {
        match inferred_profile(parsed, family, &settings) {
            Ok(Some(profile)) => return Ok(profile),
            Ok(None) => {}
            Err(InteropError::FamilyFacts(refusal)) => {
                if !has_row(family)? {
                    return Err(InteropError::FamilyFacts(refusal));
                }
                warn!(family = ?family, refusal = ?refusal, "architecture facts refused; serving from the family row");
            }
            Err(other) => return Err(other),
        }
    }
    family_profile(family)
}

pub(crate) fn inferred_profile_from_hf(
    config: &serde_json::Value,
    family: &str,
    tensor_names: &[&str],
    settings: &ProfileSourceSettings,
) -> Result<Option<FamilyProfile>, InteropError> {
    let table = settings.facts(family)?;
    let Some(facts) = table.get(family) else {
        return Ok(None);
    };
    let invalid = |message: String| InteropError::InvalidFamilyProfile {
        family: family.into(),
        message,
    };
    let decoder = DecoderFamily::builtin().map_err(|error| invalid(error.to_string()))?;
    let templates = decoder.templates().map_err(|error| invalid(error.to_string()))?;
    let tensors: Vec<TensorShape> = tensor_names
        .iter()
        .map(|name| TensorShape {
            name: (*name).into(),
            shape: Vec::new(),
        })
        .collect();
    let sha = CheckpointSha::parse(UNHASHED).map_err(|error| invalid(error.to_string()))?;
    let inferred = match infer(&tensors, config, &templates, sha) {
        Ok(inferred) => inferred,
        Err(InferError::NoFamily { unmet }) => {
            warn!(family = ?family, unmet = ?unmet, "no decoder template matches the checkpoint; no profile is inferred");
            return Ok(None);
        }
        Err(refusal) => {
            return Err(InteropError::TemplateRefused {
                family: family.into(),
                refusal,
            });
        }
    };
    let read = infer_profile(&decoder, &inferred, config).map_err(|error| invalid(error.to_string()))?;
    Ok(Some(read.settle(facts, family)?.into_profile(family)?))
}

/// The HF twin of [`resolved_profile`]: the profile a `config.json` and its
/// safetensors tensor names describe plus the `facts.toml` section for
/// `family`, with the transitional row fallback living only here.
///
/// # Errors
///
/// [`InteropError::InvalidFamilyProfile`] when the settings, the family
/// templates, the facts file or a row cannot be read, when the gating code
/// names no routing function, or when the family is not a plain file stem;
/// [`InteropError::MissingArchField`] when the family's arch-config file is
/// absent or lacks a field; [`InteropError::TemplateRefused`] when the decoder
/// template refuses the checkpoint for a reason other than no family matching.
/// A FamilyFacts error (a facts file that does not parse, a contradiction or an
/// open field) is never returned: the family row path runs instead, and the
/// template refusal is returned.
pub(crate) fn resolved_profile_from_hf(
    config: &serde_json::Value,
    family: &str,
    tensor_names: &[&str],
) -> Result<FamilyProfile, InteropError> {
    let settings = ProfileSourceSettings::from_env().map_err(|error| InteropError::InvalidFamilyProfile {
        family: family.into(),
        message: error.to_string(),
    })?;
    if settings.inferred {
        match inferred_profile_from_hf(config, family, tensor_names, &settings) {
            Ok(Some(profile)) => return Ok(profile),
            Ok(None) => {}
            Err(InteropError::FamilyFacts(refusal)) => {
                warn!(family = ?family, refusal = ?refusal, "architecture facts refused; serving from the family row");
            }
            Err(other) => return Err(other),
        }
    }
    family_profile(family)
}

#[cfg(all(test, feature = "std", feature = "toml"))]
mod tests;
