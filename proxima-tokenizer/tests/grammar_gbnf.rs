use proxima_tokenizer::sized::MAX_GRAMMAR_REPETITION;
use proxima_tokenizer::{CharRange, Element, Grammar, Rule, RuleId, TokenizerError, lower_gbnf};

const JSON: &str = include_str!("fixtures/grammars/json.gbnf");
const ARITHMETIC: &str = include_str!("fixtures/grammars/arithmetic.gbnf");
const LIST: &str = include_str!("fixtures/grammars/list.gbnf");
const CHESS: &str = include_str!("fixtures/grammars/chess.gbnf");

fn lower(text: &str) -> Result<Grammar, TokenizerError> {
    lower_gbnf(text, &[])
}

fn named<'a>(grammar: &'a Grammar, name: &str) -> &'a Rule {
    grammar
        .rule_named(name)
        .unwrap_or_else(|| panic!("grammar has no rule named {name}"))
}

fn id_of(grammar: &Grammar, name: &str) -> RuleId {
    let index = grammar
        .rules
        .iter()
        .position(|rule| rule.name == name)
        .unwrap_or_else(|| panic!("grammar has no rule named {name}"));
    RuleId(index as u32)
}

fn only_rule_ref(alternative: &[Element]) -> RuleId {
    match alternative.last() {
        Some(Element::Rule(id)) => *id,
        other => panic!("expected a trailing rule reference, got {other:?}"),
    }
}

fn single_chars(alternative: &[Element]) -> Vec<u32> {
    alternative
        .iter()
        .map(|element| match element {
            Element::Chars(set) if !set.negated && set.ranges.len() == 1 => set.ranges[0].lo,
            other => panic!("expected a single literal char, got {other:?}"),
        })
        .collect()
}

#[test]
fn unterminated_character_class_is_refused_as_syntax() {
    let result = lower("root ::= [a-z\n");

    assert!(
        matches!(result, Err(TokenizerError::Syntax { .. })),
        "{result:?}"
    );
}

#[test]
fn reference_to_an_unwritten_rule_is_refused_as_undefined_rule() {
    let result = lower("root ::= expr \"=\"\n");

    assert_eq!(
        result,
        Err(TokenizerError::UndefinedRule {
            name: "expr".into()
        })
    );
}

#[test]
fn rule_that_starts_with_itself_is_refused_as_left_recursion() {
    let text = "root ::= expr\nexpr ::= expr \"+\" term | term\nterm ::= [0-9]+\n";

    assert_eq!(
        lower(text),
        Err(TokenizerError::LeftRecursion {
            rule: "expr".into()
        })
    );
}

#[test]
fn repetition_past_the_sized_limit_is_refused() {
    let count = MAX_GRAMMAR_REPETITION as u64 + 1;
    let text = format!("root ::= [a-z]{{{count}}}\n");

    assert_eq!(
        lower(&text),
        Err(TokenizerError::RepetitionTooLarge {
            count,
            limit: MAX_GRAMMAR_REPETITION
        })
    );
}

// llama.cpp b11671 `llama_grammar_parser::parse`, run on the same text: an
// empty `[]` or `[^]` is ACCEPTED and pushes no element, so `"a" [] "b"` is
// one rule `[a] [b]`.
#[test]
fn empty_character_class_lowers_to_nothing_as_llama_cpp_does() {
    for text in ["root ::= \"a\" [] \"b\"\n", "root ::= \"a\" [^] \"b\"\n"] {
        let grammar = lower(text).expect("llama.cpp accepts an empty class");

        assert_eq!(grammar.rules.len(), 1, "{text}");
        assert_eq!(single_chars(&grammar.rules[0].alternatives[0]), vec![97, 98], "{text}");
    }
    let alone = lower("root ::= []\n").expect("llama.cpp accepts a rule that is only []");
    assert_eq!(alone.rules[0].alternatives, vec![Vec::new()]);
}

// llama.cpp: `"a" []*` is "expecting preceding item to */+/?/{": the empty
// class is still an item boundary, so the repetition has nothing to repeat.
#[test]
fn repetition_after_an_empty_character_class_is_refused_as_syntax() {
    let result = lower("root ::= \"a\" []*\n");

    assert!(matches!(result, Err(TokenizerError::Syntax { .. })), "{result:?}");
}

// llama.cpp: `std::stoull` throws out_of_range, the parse returns false.
#[test]
fn repetition_count_that_overflows_u64_is_refused_as_llama_cpp_rejects_it() {
    for count in ["99999999999999999999", "1,99999999999999999999"] {
        let result = lower(&format!("root ::= \"a\"{{{count}}}\n"));

        assert!(
            matches!(result, Err(TokenizerError::RepetitionTooLarge { .. })),
            "{count}: {result:?}"
        );
    }
}

#[test]
fn vocabulary_token_terminal_is_refused_at_its_offset() {
    let result = lower("root ::= \"a\" <[1234]>\n");

    assert_eq!(result, Err(TokenizerError::TokenTerminal { offset: 13 }));
}

#[test]
fn lazy_grammar_with_trigger_patterns_is_refused() {
    let result = lower_gbnf(JSON, &["<tool_call>"]);

    assert_eq!(result, Err(TokenizerError::LazyGrammar { triggers: 1 }));
}

#[test]
fn json_grammar_lowers_to_78_rules_with_a_twenty_deep_optional_whitespace_chain() {
    let grammar = lower(JSON).expect("json.gbnf lowers");

    assert_eq!(grammar.rules.len(), 78);
    assert_eq!(grammar.root, id_of(&grammar, "root"));
    assert_eq!(
        named(&grammar, "root").alternatives,
        vec![vec![Element::Rule(id_of(&grammar, "object"))]]
    );
    let ws = named(&grammar, "ws");
    assert_eq!(ws.alternatives.len(), 3);
    assert!(ws.alternatives[0].is_empty());
    assert_eq!(single_chars(&ws.alternatives[1]), vec![u32::from(b' ')]);
    let mut depth = 0;
    let mut link = only_rule_ref(&ws.alternatives[2]);
    loop {
        depth += 1;
        let body = &grammar
            .rule(link)
            .expect("chain rule is defined")
            .alternatives;
        assert!(
            body[1].is_empty(),
            "each optional link ends in the empty alternative"
        );
        match body[0].last() {
            Some(Element::Rule(next)) => link = *next,
            _ => break,
        }
    }
    assert_eq!(depth, 20);
}

#[test]
fn arithmetic_grammar_lowers_to_13_rules_and_whitespace_star_is_a_self_recursive_rule() {
    let grammar = lower(ARITHMETIC).expect("arithmetic.gbnf lowers");

    assert_eq!(grammar.rules.len(), 13);
    let ws = named(&grammar, "ws");
    let star = only_rule_ref(&ws.alternatives[0]);
    let star_rule = grammar.rule(star).expect("star rule is defined");
    assert_eq!(star_rule.name, "ws_12");
    assert_eq!(star_rule.alternatives.len(), 2);
    assert!(star_rule.alternatives[1].is_empty());
    let Element::Chars(blank) = &star_rule.alternatives[0][0] else {
        panic!("star body starts with the blank class");
    };
    let expected = (*b" \t\n").map(|byte| CharRange {
        lo: u32::from(byte),
        hi: u32::from(byte),
    });
    assert_eq!(blank.ranges, expected);
    assert_eq!(star_rule.alternatives[0][1], Element::Rule(star));
}

#[test]
fn list_grammar_lowers_to_4_rules_and_item_ends_in_a_newline_after_its_plus_loop() {
    let grammar = lower(LIST).expect("list.gbnf lowers");

    assert_eq!(grammar.rules.len(), 4);
    let item = &named(&grammar, "item").alternatives;
    assert_eq!(item.len(), 1);
    let sequence = &item[0];
    assert_eq!(
        single_chars(&sequence[..2]),
        vec![u32::from(b'-'), u32::from(b' ')]
    );
    let Element::Chars(body) = &sequence[2] else {
        panic!("third element is the line-break exclusion class");
    };
    assert!(body.negated);
    assert!(body.matches(u32::from(b'a')));
    assert!(!body.matches(0x2028));
    assert!(matches!(sequence[3], Element::Rule(_)));
    assert_eq!(single_chars(&sequence[4..]), vec![u32::from(b'\n')]);
}

#[test]
fn chess_grammar_lowers_to_18_rules_and_castle_repeats_its_whole_optional_literal() {
    let grammar = lower(CHESS).expect("chess.gbnf lowers");

    assert_eq!(grammar.rules.len(), 18);
    let castle = &named(&grammar, "castle").alternatives;
    assert_eq!(castle.len(), 1);
    assert_eq!(
        single_chars(&castle[0][..3]),
        vec![u32::from(b'O'), u32::from(b'-'), u32::from(b'O')]
    );
    let optional = grammar
        .rule(only_rule_ref(&castle[0]))
        .expect("optional rule is defined");
    assert_eq!(
        single_chars(&optional.alternatives[0]),
        vec![u32::from(b'-'), u32::from(b'O')]
    );
    assert!(optional.alternatives[1].is_empty());
}
