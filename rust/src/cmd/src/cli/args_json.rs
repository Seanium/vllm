// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-rs frontend --args-json`: the arguments the Python launcher passes as
//! one JSON object, which are an internal contract between Python and Rust.
//!
//! Users never write the JSON, so a rejection names each argument as the user
//! set it, and a value that is not a JSON object is reported as a vLLM bug.

use clap::Args as _;
use serde_json::{Map, Value};

use super::SharedRuntimeArgs;
use super::unsupported::warn_noops;

/// Why the `--args-json` object cannot start the frontend.
#[derive(Debug, thiserror::Error)]
pub enum ArgsJsonError {
    /// An argument in the object the Rust frontend does not accept, such as
    /// one it does not implement, named as the user set it. A value of the
    /// wrong type is one too: the launcher tests catch those.
    #[error("{0}")]
    Rejected(String),
    /// The value is not a JSON object, so the Python launcher and the Rust
    /// frontend disagree on the contract itself.
    #[error(
        "the Python launcher passed `--args-json` the Rust frontend cannot read, which is a vLLM \
         bug: {0}"
    )]
    Malformed(String),
}

/// Read the `--args-json` object `value`.
pub(crate) fn parse_runtime_args_json(value: &str) -> Result<SharedRuntimeArgs, ArgsJsonError> {
    // --args-json is parsed with serde, so clap's env support does not run for
    // the Python-supervised frontend path; Python passes the settings it
    // resolves from the environment instead.
    let value: Value = serde_json::from_str(value)
        .map_err(|error| ArgsJsonError::Malformed(format!("invalid JSON: {error}")))?;
    let Some(object) = value.as_object() else {
        return Err(ArgsJsonError::Malformed(format!(
            "expected a JSON object, got `{value}`"
        )));
    };
    // From the parsed value rather than the string, so an error carries no
    // position in a JSON object the user never wrote.
    let args = serde_path_to_error::deserialize(&value).map_err(|error| {
        let path = error.path().to_string();
        let (path, error) = if is_known_path(&path) {
            (path, error.into_inner())
        } else if let Some(failure) = failing_key(object) {
            failure
        } else {
            return ArgsJsonError::Rejected(error.into_inner().to_string());
        };
        ArgsJsonError::Rejected(format!("{}: {error}", argument_name(&path)))
    })?;
    warn_noops::<SharedRuntimeArgs>(object);
    Ok(args)
}

/// The top-level key of the `--args-json` object that fails to deserialize,
/// with its error, for an error serde reports without a path: inside a
/// `#[serde(flatten)]` group of `SharedRuntimeArgs`, serde loses it.
///
/// Every field but `model_tag` has a default, and serde checks each field on
/// its own, so each key is deserialized alone next to `model_tag`.
fn failing_key(object: &Map<String, Value>) -> Option<(String, serde_json::Error)> {
    let model_tag = object.get_key_value("model_tag")?;
    // `model_tag` goes first, since every other key is checked next to it.
    let others = object.iter().filter(|&(key, _)| key != "model_tag");
    std::iter::once(model_tag).chain(others).find_map(|(key, field)| {
        let alone = Map::from_iter([
            (model_tag.0.clone(), model_tag.1.clone()),
            (key.clone(), field.clone()),
        ]);
        let error = serde_json::from_value::<SharedRuntimeArgs>(Value::Object(alone)).err()?;
        Some((key.clone(), error))
    })
}

/// Whether a serde error path names a field, rather than being empty (`.`) or
/// starting at a field serde could not track (`?`).
fn is_known_path(path: &str) -> bool {
    path != "." && !path.starts_with('?')
}

/// The argument at the `--args-json` path `path`, named as the user set it:
/// the environment variable bound to it, or else its `vllm serve` flag, with
/// the rest of the path in Python's dotted form
/// (`--structured-outputs-config.backend`).
fn argument_name(path: &str) -> String {
    let (id, rest) = path.split_at(path.find(['.', '[']).unwrap_or(path.len()));
    let cmd = SharedRuntimeArgs::augment_args(clap::Command::new("vllm-rs"));
    let env = cmd.get_arguments().find(|arg| arg.get_id() == id).and_then(|arg| arg.get_env());
    match env {
        Some(env) => format!("{}{rest}", env.to_string_lossy()),
        None => format!("--{}{rest}", id.replace('_', "-")),
    }
}
