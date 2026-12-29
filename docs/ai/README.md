# Proxima AI Docs

This tree is the agent-facing **project memory** for Proxima. It records
decisions, failures, open questions, and the evidence behind them, in a
shape an agent can query before touching code.

**If you are a person new to proxima, this is not your entry point** — these
are terse, evidence-bearing routing records for an agent that already knows
the vocabulary (`Pipe`, sans-IO, tier, and so on), not teaching material.
Start at [`docs/tutorials/00-foundations.md`](../tutorials/00-foundations.md)
instead, which defines every term before using it. Come back here once you
know the algebra and want the agent-facing index.

## Choose what to read

Read the [repository rules](../../AGENTS.md) and [bootstrap](AGENT.md).
Run `docs/ai/query.sh` from the repository root to list tasks, then pass a
task name, for example `docs/ai/query.sh sans-io`.

- [Agents](agents/) describe a job, its boundaries and the expected result.
  Start with the [general engineer](agents/proxima.md) for routine changes.
- [Experts](experts/) answer narrow questions about [IR lowering](experts/omega-ir-expert.md),
  [descriptor resolution](experts/descriptor-resolution-expert.md) and
  [card postmortems](experts/card-postmortem-expert.md).
- [Personas](personas/) shape how you approach an existing job. Choose a
  [critic](personas/critic.md), [judge](personas/judge.md),
  [debugger](personas/debugger.md) or [teacher](personas/teacher.md).
  A persona does not change permissions or the required output.
- [Skills](skills/) contain reusable procedures. Resolve each role's listed
  skills as `docs/ai/skills/<name>/SKILL.md`. Read them explicitly.
  Tool lists describe capabilities. Map them to the tools available in your
  environment and respect read-only roles.

## What belongs here, and what does not

The line is **standing rule versus recorded event** — not topic.

| | Lives in | Shape | Changes |
|---|---|---|---|
| **Standing rules** | `AGENTS.md`, `docs/ai/skills/` | prose, hand-curated, read start-to-finish | when policy changes |
| **Recorded events** | JSONL files here | JSONL, evidence-bearing, read by task-route | every landing |

"Box-free by default" is a standing rule — it lives in `AGENTS.md`.
"The pgwire codec stays tier-3 on `thumbv7em-none-eabihf`, decode
borrowed" is a decision with evidence — it lives here. "On the ARM64
Hypervisor.framework HVC path, resume at the PC reported after the
exit" is a recorded failure — it lives here, and **nothing else can
hold it**. That is the justification for this tree.

**Do not restate a rule in project memory.** Rules were duplicated into
`invariants.jsonl` as `proxima.rule.*` and `proxima.guiding.*` records
and drifted from the prose; 21 such records were removed on 2026-07-27.
Point at `proxima.AGENTS.hot_path` or
`proxima.guiding_principles.skill` instead — those index entries
resolve to the prose that owns the rule.

## Files

- `AGENT.md` - immediate bootstrap instructions for agents.
- `query.sh` - task query helper for agents.
- `index.jsonl` - top-level routing index.
- `task-routes.jsonl` - task-specific read plans and done criteria.
- `invariants.jsonl` - decisions, failures, and open questions, with
  their evidence. Not rules.
- `protocols.jsonl` - the protocol surface, one record per codec
  (generated from `proxima-protocols/src/inventory.rs`).
- `examples-index.jsonl` - the combinator vocabulary and where each
  example lives.
- `projections/` - long-form readable documents for a named audience
  (e.g. an operator wiring OTLP), not summaries of the JSONL.

## Record Shape

Records intentionally mirror the local memory taxonomy:

- `kind=3` concept
- `kind=5` decision or rule
- `kind=7` failure to avoid repeating

Relations use the shared index vocabulary:

- `idx=3` depends_on
- `idx=6` resolves
- `idx=7` grounded_in

Every record should include concrete evidence or the evidence required
to accept an exception. A rule without instrumentation requirements is
not an invariant; it is just advice.
