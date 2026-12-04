//! The compiled grammar automaton against masks derived by hand.
//!
//! Worked grammar W is `root ::= "a" item* "c"`, `item ::= "b" | "é"`, over a
//! 260-token vocabulary: the 256 byte tokens (ids 0..=255, id == byte), `abé`
//! (256), `bc` (257), `<eos>` (258, control, the one EOG) and `x` (259).
//!
//! Hand derivation, states in breadth-first discovery order (a state is a set
//! of grammar positions plus a pending UTF-8 prefix):
//!
//! | state | position                 | allowed tokens                    | successors                      |
//! |-------|--------------------------|-----------------------------------|---------------------------------|
//! | 0     | start                    | `a` (97), `abé` (256)             | both -> 1                       |
//! | 1     | after `a item*`          | `b` (98), `c` (99), 0xC3 (195), `bc` (257) | 98 -> 1, 99 -> 2, 195 -> 3, 257 -> 2 |
//! | 2     | after `c`, accepting     | `<eos>` (258)                     | 258 -> 2                        |
//! | 3     | after lead byte 0xC3     | 0xA9 (169)                        | 169 -> 1                        |
//!
//! `abé` is `a`, `b`, then `é` = C3 A9, so from 0 it lands where `a` does.
//! 0xC3 is the only lead byte any live position can finish (`é` is U+00E9, in
//! 0xC0..=0xFF), so 0xC2 and every other lead byte are forbidden in state 1.
//! A token's class is its successor vector over states 0..=3: 97 and 256 are
//! (1,-,-,-), 99 and 257 are (-,2,-,-), and 98, 195, 169, 258 each differ;
//! the other 253 tokens (including `x`, 259) are forbidden everywhere. That
//! is 7 classes. Rows {97,256}, {98,99,195,257}, {258}, {169} are distinct,
//! 4 rows of ceil(260/64) = 5 words. Table bytes: (4*7 + 260 + 4) * 4 = 1168
//! fixed, plus 4*5*8 = 160 of rows = 1328.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use proxima_tokenizer::byte_level::byte_to_char;
use proxima_tokenizer::{
    Automaton, Grammar, Limits, RuleId, TokenType, TokenizerError, Vocab, compile, lower_gbnf,
};

const A: u32 = 97;
const B: u32 = 98;
const C: u32 = 99;
const LEAD_C3: u32 = 195;
const CONT_A9: u32 = 169;
const ABE: u32 = 256;
const BC: u32 = 257;
const EOS: u32 = 258;
const X: u32 = 259;
const VOCAB_LEN: usize = 260;
const GRAMMAR_W: &str = "root ::= \"a\" item* \"c\"\nitem ::= \"b\" | \"é\"\n";

fn roomy() -> Limits {
    Limits { max_depth: 8, state_cap: 64, table_budget: 1 << 20 }
}

fn display(text: &str) -> String {
    text.bytes().map(byte_to_char).collect()
}

fn vocab_w() -> Vocab {
    let mut tokens: Vec<String> = (0..=255u8).map(|byte| String::from(byte_to_char(byte))).collect();
    tokens.extend(["abé", "bc", "<eos>", "x"].map(display));
    let mut types = vec![TokenType::Normal; VOCAB_LEN];
    types[EOS as usize] = TokenType::Control;
    Vocab::new(tokens, &[], None, Some(EOS), None).unwrap().with_token_types(types).unwrap()
}

fn compiled(gbnf: &str, limits: &Limits) -> Result<Automaton, TokenizerError> {
    compile(&lower_gbnf(gbnf, &[]).unwrap(), &vocab_w(), limits)
}

fn grammar_w() -> Automaton {
    compiled(GRAMMAR_W, &roomy()).unwrap()
}

fn allowed(automaton: &Automaton, state: u32) -> Vec<u32> {
    let row = automaton.row(automaton.row_of(state).unwrap()).unwrap();
    (0..VOCAB_LEN as u32).filter(|&token| row[token as usize / 64] >> (token % 64) & 1 == 1).collect()
}

fn walk(automaton: &Automaton, tokens: &[u32]) -> Option<u32> {
    tokens.iter().try_fold(0, |state, &token| automaton.step(state, token))
}

fn byte(character: char) -> u32 {
    u32::from(character as u8)
}

#[test]
fn w_has_four_states_seven_classes_and_four_rows() {
    let automaton = grammar_w();

    assert_eq!(automaton.state_count(), 4);
    assert_eq!(automaton.class_count(), 7);
    assert_eq!(automaton.row_count(), 4);
    assert_eq!(automaton.row_words(), 5);
}

#[test]
fn w_tables_take_1168_fixed_bytes_and_1328_with_rows() {
    let refused = |budget: usize| compiled(GRAMMAR_W, &Limits { table_budget: budget, ..roomy() });

    assert!(matches!(refused(1167), Err(TokenizerError::TableBudget { bytes: 1168, budget: 1167 })));
    assert!(matches!(refused(1327), Err(TokenizerError::TableBudget { bytes: 1328, budget: 1327 })));
    assert!(refused(1328).is_ok());
}

#[test]
fn w_start_row_allows_only_a_and_the_whole_token_abe() {
    assert_eq!(allowed(&grammar_w(), 0), vec![A, ABE]);
}

#[test]
fn w_transitions_follow_the_hand_derived_table() {
    let automaton = grammar_w();

    assert_eq!(automaton.step(0, A), Some(1));
    assert_eq!(automaton.step(0, ABE), Some(1));
    assert_eq!(automaton.step(1, B), Some(1));
    assert_eq!(automaton.step(1, C), Some(2));
    assert_eq!(automaton.step(1, LEAD_C3), Some(3));
    assert_eq!(automaton.step(1, BC), Some(2));
    assert_eq!(automaton.step(3, CONT_A9), Some(1));
    assert_eq!(allowed(&automaton, 1), vec![B, C, LEAD_C3, BC]);
    assert_eq!(allowed(&automaton, 3), vec![CONT_A9]);
}

#[test]
fn w_merges_tokens_with_the_same_successors_into_one_class() {
    let automaton = grammar_w();
    let rest = automaton.class_of(byte('z')).unwrap();

    assert_eq!(automaton.class_of(A), automaton.class_of(ABE));
    assert_eq!(automaton.class_of(C), automaton.class_of(BC));
    assert_eq!(automaton.class_of(X), Some(rest));
    assert_eq!(automaton.class_of(0), Some(rest));
    let apart = [A, B, C, LEAD_C3, CONT_A9, EOS].map(|token| automaton.class_of(token).unwrap());
    for (at, class) in apart.iter().enumerate() {
        assert_ne!(*class, rest, "token {} must not share the forbidden class", apart[at]);
        assert_eq!(apart.iter().filter(|other| *other == class).count(), 1);
    }
}

#[test]
fn w_admits_eos_only_in_the_accepting_state_and_stays_there() {
    let automaton = grammar_w();

    assert_eq!(automaton.step(2, EOS), Some(2));
    assert_eq!(allowed(&automaton, 2), vec![EOS]);
    for state in [0, 1, 3] {
        assert_eq!(automaton.step(state, EOS), None, "eos is forbidden in state {state}");
    }
}

#[test]
fn w_refuses_a_lead_byte_no_grammar_character_can_finish() {
    let automaton = grammar_w();

    assert_eq!(automaton.step(1, 0xC2), None, "0xC2 starts U+0080..U+00BF, no item matches");
    assert_eq!(automaton.step(1, 0xE9), None, "0xE9 starts a three byte character");
    assert_eq!(automaton.step(3, 0xA8), None, "C3 A8 is U+00E8, not é");
    assert_eq!(automaton.step(1, CONT_A9), None, "a continuation byte cannot start a character");
}

#[test]
fn w_reaches_the_same_state_by_bytes_and_by_whole_tokens() {
    let automaton = grammar_w();

    let by_bytes = walk(&automaton, &[A, B, LEAD_C3, CONT_A9, C]);
    let by_whole = walk(&automaton, &[ABE, C]);
    let by_merged = walk(&automaton, &[ABE, BC]);

    assert_eq!((by_bytes, by_whole, by_merged), (Some(2), Some(2), Some(2)));
    assert_eq!(walk(&automaton, &[A, LEAD_C3, B]), None);
    assert_eq!(walk(&automaton, &[BC]), None);
}

#[test]
fn acac_has_five_states_and_three_rows_because_alternate_states_share_a_mask() {
    let automaton = compiled(r#"root ::= "acac""#, &roomy()).unwrap();

    assert_eq!(automaton.state_count(), 5);
    assert_eq!(automaton.row_count(), 3);
    assert_eq!(automaton.row_of(0), automaton.row_of(2));
    assert_eq!(automaton.row_of(1), automaton.row_of(3));
    assert_ne!(automaton.row_of(0), automaton.row_of(1));
    assert_eq!(allowed(&automaton, 4), vec![EOS]);
}

#[test]
fn depth_three_masks_two_opens_down_to_the_close_paren() {
    let limits = Limits { max_depth: 3, ..roomy() };
    let automaton = compiled(r#"root ::= "(" root ")" | ")""#, &limits).unwrap();

    let after_two_opens = walk(&automaton, &[byte('('), byte('(')]).unwrap();

    assert_eq!(allowed(&automaton, after_two_opens), vec![byte(')')]);
    assert!(walk(&automaton, &[byte('('), byte(')'), byte(')'), EOS]).is_some());
}

#[test]
fn depth_four_still_admits_a_third_open_paren() {
    let limits = Limits { max_depth: 4, ..roomy() };
    let automaton = compiled(r#"root ::= "(" root ")" | ")""#, &limits).unwrap();

    let after_two_opens = walk(&automaton, &[byte('('), byte('(')]).unwrap();

    assert_eq!(allowed(&automaton, after_two_opens), vec![byte('('), byte(')')]);
}

#[test]
fn a_state_cap_below_the_four_states_w_needs_is_refused() {
    let refused = compiled(GRAMMAR_W, &Limits { state_cap: 3, ..roomy() });
    let fits = compiled(GRAMMAR_W, &Limits { state_cap: 4, ..roomy() });

    assert!(matches!(refused, Err(TokenizerError::StateCap { cap: 3 })));
    assert!(fits.is_ok());
}

#[test]
fn a_root_that_names_no_rule_is_refused() {
    let grammar = Grammar { rules: Vec::new(), root: RuleId(0) };

    let result = compile(&grammar, &vocab_w(), &roomy());

    assert!(matches!(result, Err(TokenizerError::MissingRootRule)));
}

#[cfg(feature = "gguf")]
mod json_over_real_vocab {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::PathBuf;

    use proxima_tokenizer::{Vocab, encode_with_bos_eos, gguf::vocab_from_metadata};

    use super::*;

    // json.gbnf itself over this vocabulary trips the state cap (65536 at
    // depth 32, 16384 at depth 6, logs `core-gguf.log`, `core-json.log`):
    // that is 840.3b's measurement. This is its flat shape, one object of
    // string keys, so the masks stay hand-checkable.
    const FLAT_JSON: &str = r#"
root ::= "{" ws key ws ":" ws value ws "}"
ws ::= [ ]?
key ::= "\"" [a-z]+ "\""
value ::= key | [0-9]+ | "true" | "null"
"#;

    fn flint_vocab() -> Vocab {
        let home = std::env::var("HOME").expect("HOME is set");
        let path = PathBuf::from(home).join("models/llm/flint-gguf/flint-UD-Q4_K_XL.gguf");
        let mut file = File::open(&path).unwrap_or_else(|error| panic!("open {path:?}: {error}"));
        let mut header = Vec::new();
        for capacity in [4usize << 20, 16 << 20, 64 << 20] {
            header.resize(capacity, 0);
            file.seek(SeekFrom::Start(0)).expect("seek to gguf start");
            let read = file.read(&mut header).expect("read gguf header region");
            header.truncate(read);
            if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header) {
                return vocab_from_metadata(&parsed).expect("vocab from flint metadata");
            }
        }
        panic!("gguf metadata region did not fit in 64 MiB of {path:?}");
    }

    #[test]
    fn flat_json_object_is_held_to_the_grammar_over_a_real_vocabulary() {
        let vocab = flint_vocab();
        let grammar = lower_gbnf(FLAT_JSON, &[]).unwrap();
        let limits = Limits { max_depth: 8, state_cap: 1 << 12, table_budget: 1 << 31 };
        let automaton = compile(&grammar, &vocab, &limits).unwrap();
        let open_brace = vocab.token_id("{").unwrap();
        let open_bracket = vocab.token_id("[").unwrap();

        let first = allowed(&automaton, 0);
        assert!(first.contains(&open_brace), "json root is an object, `{{` must start it");
        assert!(!first.contains(&open_bracket), "the root object forbids a leading `[`");
        assert!(first.iter().all(|&token| vocab.token_bytes(token).is_some_and(|bytes| bytes.first() == Some(&b'{'))));

        let text = r#"{"name": "kvgate"}"#;
        let ids = encode_with_bos_eos(text, &vocab, false, false).unwrap();
        let end = ids.iter().try_fold(0, |state, &token| automaton.step(state, token));
        let accepting = end.expect("every token of a valid document is allowed in turn");
        let eog = vocab.eog_token_ids().first().copied().expect("flint has an EOG token");
        assert_eq!(automaton.step(accepting, eog), Some(accepting));
        assert_eq!(automaton.step(0, eog), None);
    }
}
