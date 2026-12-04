//! Stale-citation scan over `docs/omega/*.md` and `docs/proxima-vs-x/*.md`.
//!
//! The omega and comparison pages cite source as backticked `path/to/file.rs:N` or `:A-B` or a
//! comma list of both (`:281,287,299`, `:7,9-11`), and a bare `:N` that
//! continues the last path cited in the same paragraph or table row. Nothing used to fail when a
//! commit shifted those lines (commit 723a16f12f4 moved 55 of them in `08-the-ir.md`). This scan
//! asserts three things from the text itself: the cited file exists and has that many lines, a
//! bare citation has a path to continue, and a backticked identifier right before a citation
//! appears within lines N-1 to N+2 of the cited file.
//!
//! A path without a `/` (`backend.rs:490`) is looked up by file name across the workspace and
//! must match exactly one file; the omega pages may fall back to a preferred root when several
//! match, but the comparison pages may not, so they cite `./Cargo.toml:N` or a directory path.
//! A table row with no path of its own continues the path that was last cited before the table
//! began, because the page introduces the table's file in the sentence above it.
//!
//! A path whose first component is version-rooted (`tokio-1.48.0/src/lib.rs`,
//! `llama.cpp@f1ea2062/ggml.c`) cites the incumbent's own source, so it is counted as an
//! incumbent citation and never resolved against the workspace. A bare `:N` after one
//! continues that incumbent path and is an incumbent citation too.

// the helpers outside #[test] fns state their failures through expect messages
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

const CITED_EXTENSIONS: [&str; 20] = [
    "rs", "toml", "md", "sh", "json", "jsonl", "yaml", "yml", "c", "h", "cc", "cpp", "hpp", "cu",
    "cuh", "m", "mm", "metal", "py", "wgsl",
];

const IDENTIFIER_GAPS: [&str; 6] = [" (", " at ", ", ", " in ", " on ", " | "];

const SKIPPED_DIRECTORIES: [&str; 2] = ["target", "node_modules"];

const PREFERRED_ROOTS: [&str; 3] = ["omega/src", "proxima-tensor/src", "proxima-numeric/src"];

const MINIMUM_CITATIONS: usize = 100;

#[derive(Debug, PartialEq)]
struct Citation {
    path: Option<String>,
    spans: Vec<(usize, usize)>,
}

#[derive(Debug, Default)]
struct Report {
    checked: usize,
    incumbent: usize,
    failures: Vec<String>,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate sits one level under the workspace root")
        .to_path_buf()
}

fn index_by_file_name(directory: &Path, index: &mut HashMap<String, Vec<PathBuf>>) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if !name.starts_with('.') && !SKIPPED_DIRECTORIES.contains(&name.as_str()) {
                index_by_file_name(&path, index);
            }
        } else {
            index.entry(name).or_default().push(path);
        }
    }
}

fn is_cited_extension(name: &str) -> bool {
    name.rsplit_once('.')
        .is_some_and(|(_, extension)| CITED_EXTENSIONS.contains(&extension))
}

fn is_version_directory(component: &str) -> bool {
    let versioned = component.match_indices('-').any(|(index, _)| {
        let version = &component[index + 1..];
        index > 0
            && version.starts_with(|digit: char| digit.is_ascii_digit())
            && version.contains('.')
    });
    let revisioned = component
        .split_once('@')
        .is_some_and(|(name, revision)| !name.is_empty() && !revision.is_empty());
    versioned || revisioned
}

fn is_incumbent_path(path: &str) -> bool {
    path.split_once('/').is_some_and(|(first, _)| {
        is_version_directory(first) && !workspace_root().join(first).exists()
    })
}

fn parse_span(element: &str) -> Option<(usize, usize)> {
    match element.split_once('-') {
        Some((from, until)) => Some((from.parse().ok()?, until.parse().ok()?)),
        None => element.parse().ok().map(|line| (line, line)),
    }
}

fn parse_citation(content: &str) -> Option<Citation> {
    let (left, right) = content.rsplit_once(':')?;
    let spans = right
        .split(',')
        .map(parse_span)
        .collect::<Option<Vec<_>>>()?;
    if left.is_empty() {
        return Some(Citation { path: None, spans });
    }
    let plain = !left.contains(char::is_whitespace) && !left.contains(':');
    (plain && is_cited_extension(left)).then(|| Citation {
        path: Some(left.to_string()),
        spans,
    })
}

// a path with a directory and no line (`crate/src/x.rs`) is what a following bare `:N` continues
fn names_a_path(content: &str) -> bool {
    content.contains('/')
        && !content.contains(char::is_whitespace)
        && !content.contains(':')
        && is_cited_extension(content)
}

fn backtick_spans(line: &str) -> Vec<(usize, usize)> {
    let ticks: Vec<usize> = line.match_indices('`').map(|(index, _)| index).collect();
    ticks
        .iter()
        .step_by(2)
        .zip(ticks.iter().skip(1).step_by(2))
        .map(|(open, close)| (*open, *close))
        .collect()
}

fn innermost_type(content: &str) -> &str {
    match content.rfind('<') {
        Some(open) if content.ends_with('>') && !content.contains(char::is_whitespace) => {
            content[open + 1..].trim_end_matches('>')
        }
        _ => content,
    }
}

fn is_identifier_gap(gap: &str) -> bool {
    let one_word = gap
        .strip_prefix(' ')
        .and_then(|rest| rest.strip_suffix(" ("))
        .is_some_and(|word| {
            !word.is_empty() && word.chars().all(|letter| letter.is_ascii_lowercase())
        });
    IDENTIFIER_GAPS.contains(&gap) || one_word
}

fn identifier_of(content: &str) -> Option<&str> {
    let content = innermost_type(content);
    let name = content.strip_suffix("()").unwrap_or(content);
    let name = name.rsplit("::").next()?;
    let mut chars = name.chars();
    let starts_well = chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_');
    (starts_well && chars.all(|next| next.is_ascii_alphanumeric() || next == '_')).then_some(name)
}

fn contains_word(text: &str, word: &str) -> bool {
    let is_word_char = |character: char| character.is_ascii_alphanumeric() || character == '_';
    // case-insensitive so a toml node kind (`reduce`) finds its variant (`Reduce`)
    let lowered = text.to_ascii_lowercase();
    lowered
        .match_indices(&word.to_ascii_lowercase())
        .any(|(start, _)| {
            let before = lowered[..start].chars().next_back();
            let after = lowered[start + word.len()..].chars().next();
            !before.is_some_and(is_word_char) && !after.is_some_and(is_word_char)
        })
}

fn identifier_before<'a>(
    line: &'a str,
    spans: &[(usize, usize)],
    position: usize,
) -> Option<&'a str> {
    let (previous_open, previous_close) = *spans.get(position.checked_sub(1)?)?;
    let (open, _) = spans[position];
    let gap = &line[previous_close + 1..open];
    let previous = &line[previous_open + 1..previous_close];
    (is_identifier_gap(gap) && parse_citation(previous).is_none())
        .then(|| identifier_of(previous))
        .flatten()
}

fn check_lines<R>(
    resolve: &R,
    citation: &Citation,
    path: &str,
    identifier: Option<&str>,
) -> Result<(), String>
where
    R: Fn(&str) -> Result<String, String>,
{
    let content = resolve(path)?;
    let line_count = content.lines().count();
    for &(first, last) in &citation.spans {
        if first > last {
            return Err(format!(
                "{path} citation is inverted, it runs from line {first} down to {last}"
            ));
        }
        if first == 0 || last > line_count {
            return Err(format!(
                "{path} has {line_count} lines, citation reaches {last}"
            ));
        }
    }
    let Some(name) = identifier else {
        return Ok(());
    };
    let lines: Vec<&str> = content.lines().collect();
    let windows: Vec<(usize, usize)> = citation
        .spans
        .iter()
        .map(|&(first, _)| (first.saturating_sub(2), first + 2))
        .collect();
    let found = windows.iter().any(|&(from, until)| {
        lines
            .iter()
            .skip(from)
            .take(until - from)
            .any(|line| contains_word(line, name))
    });
    let ranges: Vec<String> = windows
        .iter()
        .map(|(from, until)| format!("{}-{}", from + 1, until))
        .collect();
    let elsewhere: Vec<String> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| contains_word(line, name))
        .map(|(index, _)| (index + 1).to_string())
        .take(4)
        .collect();
    found.then_some(()).ok_or_else(|| {
        format!(
            "`{name}` is not in lines {} of {path} (it appears at lines {})",
            ranges.join(", "),
            elsewhere.join(", ")
        )
    })
}

// a table row or list item is its own scope that starts from the path cited above the block
fn starts_a_row(trimmed: &str) -> bool {
    let numbered = trimmed.split_once(". ").is_some_and(|(number, _)| {
        !number.is_empty() && number.chars().all(|digit| digit.is_ascii_digit())
    });
    trimmed.starts_with('|') || trimmed.starts_with("- ") || trimmed.starts_with("* ") || numbered
}

fn check_document<R>(doc: &str, text: &str, resolve: &R) -> Report
where
    R: Fn(&str) -> Result<String, String>,
{
    let mut report = Report::default();
    let mut fenced = false;
    let mut last_path: Option<String> = None;
    let mut carried: Option<String> = None;
    let mut table_path: Option<String> = None;
    let mut in_table = false;
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        let continues_item = in_table && line.starts_with(char::is_whitespace);
        let is_row = !continues_item && starts_a_row(trimmed);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            if !in_table {
                carried = last_path.take().or(carried);
            }
            last_path = None;
            in_table = false;
            continue;
        }
        if is_row && !in_table {
            last_path = carried.clone();
            table_path = last_path.clone();
        }
        if is_row && trimmed.starts_with('|') {
            last_path = table_path.clone();
        }
        in_table = is_row || continues_item;
        scan_line(doc, index + 1, line, resolve, &mut last_path, &mut report);
    }
    report
}

fn scan_line<R>(
    doc: &str,
    number: usize,
    line: &str,
    resolve: &R,
    last_path: &mut Option<String>,
    report: &mut Report,
) where
    R: Fn(&str) -> Result<String, String>,
{
    let spans = backtick_spans(line);
    for (position, (open, close)) in spans.iter().enumerate() {
        let content = &line[open + 1..*close];
        let Some(citation) = parse_citation(content) else {
            if names_a_path(content) {
                *last_path = Some(content.to_string());
            }
            continue;
        };
        if let Some(path) = &citation.path {
            *last_path = Some(path.clone());
        }
        let Some(path) = last_path.clone() else {
            report.checked += 1;
            report.failures.push(format!("{doc}:{number}: `{content}` is a bare citation with no earlier path in its paragraph or row"));
            continue;
        };
        if is_incumbent_path(&path) {
            report.incumbent += 1;
            continue;
        }
        report.checked += 1;
        let identifier = identifier_before(line, &spans, position);
        if let Err(problem) = check_lines(resolve, &citation, &path, identifier) {
            report
                .failures
                .push(format!("{doc}:{number}: `{content}` -> {problem}"));
        }
    }
}

// a file name shared by several crates resolves to the one under the first source root that has exactly one
fn preferred_match(root: &Path, candidates: &[PathBuf]) -> Option<PathBuf> {
    PREFERRED_ROOTS.iter().find_map(|preferred| {
        let top_level = candidates
            .iter()
            .filter(|candidate| candidate.parent() == Some(root.join(preferred).as_path()))
            .collect::<Vec<_>>();
        if let [only] = top_level.as_slice() {
            return Some((*only).clone());
        }
        let under: Vec<&PathBuf> = candidates
            .iter()
            .filter(|candidate| candidate.starts_with(root.join(preferred)))
            .collect();
        match under.as_slice() {
            [only] => Some((*only).clone()),
            _ => None,
        }
    })
}

#[derive(Clone, Copy)]
enum BareNames {
    Preferred,
    Exact,
}

fn exactly_one_file<'a>(
    index: &'a HashMap<String, Vec<PathBuf>>,
    name: &str,
) -> Result<&'a PathBuf, String> {
    match index.get(name).map(Vec::as_slice) {
        Some([only]) => Ok(only),
        Some(many) => Err(format!(
            "{name} names {} files in the workspace; cite a path with a directory",
            many.len()
        )),
        None => Err(format!("{name} names no file in the workspace")),
    }
}

fn workspace_resolver(
    root: &Path,
    bare_names: BareNames,
) -> impl Fn(&str) -> Result<String, String> {
    let mut index = HashMap::new();
    index_by_file_name(root, &mut index);
    let root = root.to_path_buf();
    move |path: &str| {
        let name = path.rsplit('/').next().unwrap_or(path);
        let exact_bare = matches!(bare_names, BareNames::Exact) && !path.contains('/');
        let full = if exact_bare {
            exactly_one_file(&index, path)?.clone()
        } else if root.join(path).is_file() {
            root.join(path)
        } else if path.contains('/') {
            let tails: Vec<&PathBuf> = index
                .get(name)
                .map(|found| found.iter().filter(|file| file.ends_with(path)).collect())
                .unwrap_or_default();
            match tails.as_slice() {
                [only] => (*only).clone(),
                _ => return Err(format!("{path} names no file in the workspace")),
            }
        } else {
            match index.get(path).map(Vec::as_slice) {
                Some([only]) => only.clone(),
                Some(many) => match preferred_match(&root, many) {
                    Some(found) => found,
                    None => {
                        return Err(format!(
                            "{path} names {} files in the workspace; cite a path with a directory",
                            many.len()
                        ));
                    }
                },
                None => return Err(format!("{path} names no file in the workspace")),
            }
        };
        fs::read_to_string(&full)
            .map_err(|problem| format!("{path} is not a readable file: {problem}"))
    }
}

fn markdown_pages(directory: &Path) -> Vec<PathBuf> {
    let mut pages: Vec<PathBuf> = fs::read_dir(directory)
        .expect("the scanned docs directory is readable")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "md"))
        .collect();
    pages.sort();
    pages
}

fn scan_directory(relative: &str, bare_names: BareNames) -> (usize, Report) {
    let root = workspace_root();
    let resolve = workspace_resolver(&root, bare_names);
    let pages = markdown_pages(&root.join(relative));
    let mut total = Report::default();
    for page in &pages {
        let text = fs::read_to_string(page).expect("a scanned page is readable");
        let name = page.file_name().expect("a page has a name");
        let doc = format!("{relative}/{}", name.to_string_lossy());
        let report = check_document(&doc, &text, &resolve);
        total.checked += report.checked;
        total.incumbent += report.incumbent;
        total.failures.extend(report.failures);
    }
    (pages.len(), total)
}

fn assert_directory_citations_are_real(relative: &str, bare_names: BareNames) {
    let (pages, report) = scan_directory(relative, bare_names);
    println!(
        "doc_citations: {relative} checked {} workspace citations and {} incumbent citations across {pages} pages",
        report.checked, report.incumbent
    );
    assert!(
        report.failures.is_empty(),
        "{} stale citations:\n{}",
        report.failures.len(),
        report.failures.join("\n")
    );
    assert!(
        report.checked > MINIMUM_CITATIONS,
        "only {} citations found in {relative}; the scan lost its subject",
        report.checked
    );
}

#[test]
fn every_omega_doc_citation_names_a_real_line() {
    assert_directory_citations_are_real("docs/omega", BareNames::Preferred);
}

#[test]
fn every_comparison_page_citation_names_a_real_line() {
    assert_directory_citations_are_real("docs/proxima-vs-x", BareNames::Exact);
}

fn fixture_resolver(path: &str) -> Result<String, String> {
    match path {
        "crate/src/shape.rs" => Ok("// header\n\npub struct Shape {\n    rank: usize,\n}\n\nimpl Shape {\n    pub fn rank(&self) -> usize {\n        self.rank\n    }\n}\n".to_string()),
        other => Err(format!("{other} names no file in the workspace")),
    }
}

fn failures_of(text: &str) -> Vec<String> {
    check_document("fixture.md", text, &fixture_resolver).failures
}

#[test]
fn citation_at_the_right_line_passes() {
    let report = check_document(
        "fixture.md",
        "`Shape` (`crate/src/shape.rs:3`) owns the rank.",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (1, Vec::new()));
}

#[test]
fn citation_with_a_wrong_line_number_fails() {
    let failures = failures_of("`Shape` (`crate/src/shape.rs:9`) owns the rank.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].contains("`Shape` is not in lines 8-11"),
        "{failures:?}"
    );
}

#[test]
fn citation_past_the_end_of_the_file_fails() {
    let failures = failures_of("see `crate/src/shape.rs:40-44` for the rest.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].contains("has 11 lines, citation reaches 44"),
        "{failures:?}"
    );
}

#[test]
fn inverted_range_is_rejected_and_ordered_range_is_accepted_on_a_real_file() {
    let root = workspace_root();
    let resolve = workspace_resolver(&root, BareNames::Preferred);
    let path = "proxima-tensor/src/bind/types_layout_boundop.rs";
    let ordered = parse_citation(&format!("{path}:407-410")).expect("an ordered range parses");
    let inverted = parse_citation(&format!("{path}:410-407")).expect("an inverted range parses");

    let accepted = check_lines(&resolve, &ordered, path, None);
    let rejected = check_lines(&resolve, &inverted, path, None);

    assert_eq!(accepted, Ok(()));
    let message = rejected.expect_err("an inverted range must be rejected");
    assert!(message.contains("inverted"), "{message}");
}

#[test]
fn inverted_range_in_a_document_is_reported_as_a_stale_citation() {
    let failures = failures_of("see `crate/src/shape.rs:8-3` for the rank.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(failures[0].contains("is inverted"), "{failures:?}");
}

#[test]
fn citation_of_a_missing_file_fails() {
    let failures = failures_of("see `crate/src/gone.rs:3`.");
    assert!(failures[0].contains("names no file"), "{failures:?}");
}

#[test]
fn bare_citation_continues_the_path_cited_earlier_in_the_paragraph() {
    let text = "`Shape` (`crate/src/shape.rs:3`), whose `rank` method (`:8`) returns it.";
    let report = check_document("fixture.md", text, &fixture_resolver);
    assert_eq!((report.checked, report.failures), (2, Vec::new()));
}

#[test]
fn bare_citation_with_a_wrong_line_number_fails() {
    let failures = failures_of("`Shape` (`crate/src/shape.rs:3`), whose `rank` (`:1`) returns it.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].contains("`rank` is not in lines"),
        "{failures:?}"
    );
}

#[test]
fn bare_citation_without_an_earlier_path_fails() {
    let failures = failures_of("`Shape` (`:3`) owns the rank.");
    assert!(
        failures[0].contains("bare citation with no earlier path"),
        "{failures:?}"
    );
}

#[test]
fn bare_citation_does_not_cross_a_paragraph_break() {
    let failures =
        failures_of("`Shape` (`crate/src/shape.rs:3`).\n\nA second paragraph cites `:3`.");
    assert!(
        failures[0].contains("bare citation with no earlier path"),
        "{failures:?}"
    );
}

#[test]
fn table_rows_continue_the_path_cited_above_the_table() {
    let text = "The shape lives in `crate/src/shape.rs:3`.\n\n| type | where |\n|---|---|\n| `Shape` | `:3` |\n| `rank` | `:8` |\n";
    let report = check_document("fixture.md", text, &fixture_resolver);
    assert_eq!((report.checked, report.failures), (3, Vec::new()));
}

#[test]
fn registry_rooted_citation_is_counted_as_incumbent_and_not_resolved() {
    let report = check_document(
        "fixture.md",
        "`Tensor` (`candle-core-0.9.1/src/tensor.rs:68`) is candle's.",
        &fixture_resolver,
    );
    assert_eq!(
        (report.checked, report.incumbent, report.failures),
        (0, 1, Vec::new())
    );
}

#[test]
fn rev_rooted_citation_is_counted_as_incumbent_and_not_resolved() {
    let text = "see `llama.cpp@f1ea2062/ggml/src/ggml-metal.m:3281` and `burn@v0.18.0/crates/burn-tensor/src/lib.rs:9`.";
    let report = check_document("fixture.md", text, &fixture_resolver);
    assert_eq!(
        (report.checked, report.incumbent, report.failures),
        (0, 2, Vec::new())
    );
}

#[test]
fn bare_citation_after_an_incumbent_citation_is_incumbent_and_not_pinned_to_a_workspace_path() {
    let text = "`Shape` (`crate/src/shape.rs:3`) differs from `llama.cpp@f1ea2062/ggml/src/ggml-metal.m:10`, see `:3281`.";
    let report = check_document("fixture.md", text, &fixture_resolver);
    assert_eq!(
        (report.checked, report.incumbent, report.failures),
        (1, 2, Vec::new())
    );
}

#[test]
fn unrooted_objective_c_path_that_is_not_in_the_workspace_fails() {
    let failures = failures_of("see `ggml-metal.m:3281`.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(failures[0].contains("names no file"), "{failures:?}");
}

#[test]
fn workspace_rooted_citation_is_unaffected_by_the_incumbent_rule() {
    let report = check_document(
        "fixture.md",
        "`Shape` (`crate/src/shape.rs:3`) owns the rank.",
        &fixture_resolver,
    );
    assert_eq!(
        (report.checked, report.incumbent, report.failures),
        (1, 0, Vec::new())
    );
}

#[test]
fn citations_inside_code_fences_are_not_scanned() {
    let report = check_document(
        "fixture.md",
        "```\n`crate/src/gone.rs:3`\n```\n",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (0, Vec::new()));
}

#[test]
fn comma_list_with_every_line_in_the_file_passes() {
    let report = check_document(
        "fixture.md",
        "`Shape` (`crate/src/shape.rs:3,5-6,11`) owns the rank.",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (1, Vec::new()));
}

#[test]
fn comma_list_with_a_line_past_the_end_of_the_file_fails() {
    let failures = failures_of("see `crate/src/shape.rs:3,12` for the rest.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].contains("has 11 lines, citation reaches 12"),
        "{failures:?}"
    );
}

#[test]
fn bare_comma_list_continues_the_path_cited_earlier() {
    let text = "`Shape` (`crate/src/shape.rs:3`), then lines (`:3,5-6`).";
    let report = check_document("fixture.md", text, &fixture_resolver);
    assert_eq!((report.checked, report.failures), (2, Vec::new()));
}

#[test]
fn inverted_range_inside_a_comma_list_is_rejected() {
    let failures = failures_of("see `crate/src/shape.rs:3,8-5` for the rank.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(failures[0].contains("is inverted"), "{failures:?}");
}

#[test]
fn comma_list_passes_when_the_identifier_is_at_a_later_element() {
    let report = check_document(
        "fixture.md",
        "`Shape` (`crate/src/shape.rs:9,3`) owns the rank.",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (1, Vec::new()));
}

fn file_index(entries: &[(&str, &str)]) -> HashMap<String, Vec<PathBuf>> {
    let mut index: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for (name, path) in entries {
        index
            .entry((*name).to_string())
            .or_default()
            .push(PathBuf::from(path));
    }
    index
}

#[test]
fn a_bare_name_held_by_one_file_resolves_to_that_file() {
    let index = file_index(&[
        ("Cargo.toml", "proxima/Cargo.toml"),
        ("lib.rs", "omega/src/lib.rs"),
    ]);
    let found = exactly_one_file(&index, "lib.rs").expect("one file holds the name");
    assert_eq!(found, &PathBuf::from("omega/src/lib.rs"));
}

#[test]
fn a_bare_name_shared_by_two_files_is_refused_naming_two_files() {
    let index = file_index(&[
        ("lib.rs", "omega/src/lib.rs"),
        ("lib.rs", "proxima-numeric/src/lib.rs"),
    ]);
    let message = exactly_one_file(&index, "lib.rs").expect_err("two files share the name");
    assert!(message.contains("lib.rs names 2 files"), "{message}");
    assert!(
        message.contains("cite a path with a directory"),
        "{message}"
    );
}

#[test]
fn a_bare_name_no_file_has_is_refused() {
    let index = file_index(&[("lib.rs", "omega/src/lib.rs")]);
    let message = exactly_one_file(&index, "gone.rs").expect_err("no file holds the name");
    assert_eq!(message, "gone.rs names no file in the workspace");
}

#[test]
fn a_current_directory_citation_keeps_its_path_when_parsed() {
    let citation = parse_citation("./Cargo.toml:12").expect("a dot-slash citation parses");
    assert_eq!(citation.path.as_deref(), Some("./Cargo.toml"));
    assert_eq!(citation.spans, vec![(12, 12)]);
}

#[test]
fn generic_identifier_is_checked_against_the_cited_window() {
    let report = check_document(
        "fixture.md",
        "`Option<Shape>` (`crate/src/shape.rs:3`) holds the shape.",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (1, Vec::new()));
}

#[test]
fn a_command_line_ending_in_a_placeholder_names_no_identifier() {
    let report = check_document(
        "fixture.md",
        "`run --path <cores>` (`crate/src/shape.rs:9`) is how it starts.",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (1, Vec::new()));
}

#[test]
fn generic_identifier_missing_from_the_cited_window_fails() {
    let failures = failures_of("`Vec<Shape>` (`crate/src/shape.rs:9`) holds the shape.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].contains("`Shape` is not in lines 8-11"),
        "{failures:?}"
    );
}

#[test]
fn one_word_gap_identifier_is_checked_against_the_cited_window() {
    let report = check_document(
        "fixture.md",
        "`Shape` fact (`crate/src/shape.rs:3`) owns the rank.",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (1, Vec::new()));
}

#[test]
fn one_word_gap_identifier_missing_from_the_cited_window_fails() {
    let failures = failures_of("`Shape` field (`crate/src/shape.rs:9`) owns the rank.");
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].contains("`Shape` is not in lines 8-11"),
        "{failures:?}"
    );
}

#[test]
fn two_word_gap_leaves_the_identifier_unchecked() {
    let report = check_document(
        "fixture.md",
        "`Shape` fact table (`crate/src/shape.rs:9`) owns the rank.",
        &fixture_resolver,
    );
    assert_eq!((report.checked, report.failures), (1, Vec::new()));
}
