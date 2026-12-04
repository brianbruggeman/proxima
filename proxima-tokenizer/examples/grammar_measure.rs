//! Design-gate measurement for 840.3b: how many states, classes and mask rows
//! the compiled automaton of a vendored grammar takes over a real GGUF
//! vocabulary, at each `max_depth`.
//!
//! ```text
//! cargo run --release -p proxima-tokenizer --features gguf --example grammar_measure -- \
//!     <model.gguf> <grammar.gbnf> <state_cap> <depth>...
//! ```
//!
//! One line per depth: `depth states classes rows table_bytes elapsed`, or the
//! refusal (`StateCap`, `TableBudget`) with the same depth.

// a measurement tool: a bad path or vocabulary should stop it with a message
#[cfg(feature = "gguf")]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]
mod measure {
    use std::fs::{self, File};
    use std::io::{Read, Seek, SeekFrom};
    use std::time::Instant;

    use proxima_tokenizer::{Limits, Vocab, compile, gguf::vocab_from_metadata, lower_gbnf};

    fn load_vocab(path: &str) -> Vocab {
        let mut file = File::open(path).unwrap_or_else(|error| panic!("open {path}: {error}"));
        let mut header = Vec::new();
        for capacity in [4usize << 20, 16 << 20, 64 << 20] {
            header.resize(capacity, 0);
            file.seek(SeekFrom::Start(0)).expect("seek to gguf start");
            let read = file.read(&mut header).expect("read gguf header region");
            header.truncate(read);
            if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header) {
                return vocab_from_metadata(&parsed).expect("vocab from gguf metadata");
            }
        }
        panic!("gguf metadata region did not fit in 64 MiB of {path}");
    }

    pub fn run(args: &[String]) {
        let [model, grammar_path, cap, depths @ ..] = args else {
            panic!("usage: <model.gguf> <grammar.gbnf> <state_cap> <depth>...");
        };
        let vocab = load_vocab(model);
        let text = fs::read_to_string(grammar_path).expect("read grammar");
        let grammar = lower_gbnf(&text, &[]).expect("grammar lowers");
        let state_cap: usize = cap.parse().expect("state_cap is a number");
        println!("vocab={} grammar={grammar_path} rules={}", vocab.len(), grammar.rules.len());
        for depth in depths {
            let max_depth: usize = depth.parse().expect("depth is a number");
            let limits = Limits { max_depth, state_cap, table_budget: usize::MAX };
            let started = Instant::now();
            let result = compile(&grammar, &vocab, &limits);
            let elapsed = started.elapsed();
            match result {
                Ok(automaton) => {
                    let (states, classes, rows) = (automaton.state_count(), automaton.class_count(), automaton.row_count());
                    let bytes = (states * classes + vocab.len() + states) * 4 + rows * automaton.row_words() * 8;
                    println!("depth={max_depth} states={states} classes={classes} rows={rows} table_bytes={bytes} elapsed={elapsed:.1?}");
                }
                Err(error) => println!("depth={max_depth} refused: {error} elapsed={elapsed:.1?}"),
            }
        }
    }
}

fn main() {
    #[cfg(feature = "gguf")]
    measure::run(&std::env::args().skip(1).collect::<Vec<_>>());
    #[cfg(not(feature = "gguf"))]
    eprintln!("build with --features gguf");
}
