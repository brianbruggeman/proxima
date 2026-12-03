use alloc::vec;
use alloc::vec::Vec;

use crate::error::TokenizerError;
use crate::grammar::{Element, Rule};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    Unseen,
    Open,
    Done,
}

pub(super) fn check(rules: &[Rule]) -> Result<(), TokenizerError> {
    let nullable = nullable_rules(rules);
    let mut marks = vec![Mark::Unseen; rules.len()];
    for start in 0..rules.len() {
        if let Some(cycle) = find_cycle(rules, &nullable, &mut marks, start) {
            return Err(TokenizerError::LeftRecursion {
                rule: rules[cycle].name.clone(),
            });
        }
    }
    Ok(())
}

fn nullable_rules(rules: &[Rule]) -> Vec<bool> {
    let mut nullable = vec![false; rules.len()];
    loop {
        let mut changed = false;
        for (index, rule) in rules.iter().enumerate() {
            if !nullable[index]
                && rule
                    .alternatives
                    .iter()
                    .any(|alt| derives_empty(alt, &nullable))
            {
                nullable[index] = true;
                changed = true;
            }
        }
        if !changed {
            return nullable;
        }
    }
}

fn derives_empty(alternative: &[Element], nullable: &[bool]) -> bool {
    alternative.iter().all(|element| match element {
        Element::Rule(id) => nullable[id.0 as usize],
        Element::Chars(_) => false,
    })
}

// rules reachable without consuming input: each alternative's leading
// references, continuing past a reference only while it can derive empty.
fn leftmost_edges(rule: &Rule, nullable: &[bool]) -> Vec<usize> {
    let mut edges = Vec::new();
    for alternative in &rule.alternatives {
        for element in alternative {
            let Element::Rule(id) = element else { break };
            edges.push(id.0 as usize);
            if !nullable[id.0 as usize] {
                break;
            }
        }
    }
    edges
}

fn find_cycle(
    rules: &[Rule],
    nullable: &[bool],
    marks: &mut [Mark],
    start: usize,
) -> Option<usize> {
    if marks[start] != Mark::Unseen {
        return None;
    }
    let mut stack = vec![(start, leftmost_edges(&rules[start], nullable), 0usize)];
    marks[start] = Mark::Open;
    while let Some((node, edges, next)) = stack.last_mut() {
        let Some(&target) = edges.get(*next) else {
            marks[*node] = Mark::Done;
            stack.pop();
            continue;
        };
        *next += 1;
        match marks[target] {
            Mark::Open => return Some(target),
            Mark::Done => {}
            Mark::Unseen => {
                marks[target] = Mark::Open;
                stack.push((target, leftmost_edges(&rules[target], nullable), 0));
            }
        }
    }
    None
}
