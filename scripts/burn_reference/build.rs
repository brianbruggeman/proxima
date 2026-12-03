use burn_import::onnx::{ModelGen, RecordType};

// same mnist.onnx path `proxima-onnx/benches/mnist_f32_lane.rs` reads at
// runtime -- one file, two harnesses, no divergence possible.
const MODEL_ENV: &str = "PROXIMA_MNIST_ONNX";

fn main() {
    println!("cargo:rerun-if-env-changed={MODEL_ENV}");
    let model_path = std::env::var(MODEL_ENV)
        .unwrap_or_else(|_| panic!("{MODEL_ENV} is not set: export it as the path to mnist.onnx"));
    if cfg!(feature = "embedded-model") {
        ModelGen::new()
            .input(&model_path)
            .out_dir("model/")
            .record_type(RecordType::Bincode)
            .embed_states(true)
            .run_from_script();
    } else {
        ModelGen::new()
            .input(&model_path)
            .out_dir("model/")
            .run_from_script();
    }
}
