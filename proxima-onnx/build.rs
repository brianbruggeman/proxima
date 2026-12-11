#![allow(clippy::expect_used)]

// bakes onnx-element-types.toml into OUT_DIR/onnx_element_names.rs: the no_std
// tier configuration is constants, so the id -> name map is a const.
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use proxima_build::sizing::SizingSource;

const FIRST_ID: i32 = 1;

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set by cargo");
    let source = SizingSource::load(&manifest_dir, "onnx-element-types.toml", "PROXIMA_ONNX")
        .unwrap_or_else(|err| panic!("{err}"));
    let table = source
        .root()
        .get("element")
        .and_then(|value| value.as_table());
    let last_id = table
        .into_iter()
        .flat_map(|entries| entries.keys())
        .filter_map(|key| key.parse::<i32>().ok())
        .max()
        .unwrap_or(FIRST_ID - 1);
    let mut rows = String::new();
    let mut count = 0usize;
    for id in FIRST_ID..=last_id {
        let env_name = format!("PROXIMA_ONNX_ELEMENT_{id}");
        println!("cargo:rerun-if-env-changed={env_name}");
        let name = env::var(&env_name).ok().or_else(|| {
            table
                .and_then(|entries| entries.get(&id.to_string()))
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        });
        if let Some(name) = name {
            writeln!(rows, "    ({id}, {name:?}),").expect("write to String");
            count += 1;
        }
    }
    let generated = format!(
        "/// onnx element type id -> `NumericFormat::from_name` spelling, from `onnx-element-types.toml`.\npub const ONNX_ELEMENT_NAMES: [(i32, &str); {count}] = [\n{rows}];\n"
    );
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR set by cargo");
    fs::write(Path::new(&out_dir).join("onnx_element_names.rs"), generated)
        .expect("write onnx_element_names.rs");
}
