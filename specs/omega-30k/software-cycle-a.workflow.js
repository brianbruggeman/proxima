export const meta = {
  name: 'omega-30k-software-a',
  description: 'PROXIMAOMEGA-88 software cycle part A for one card: Intake and Planning stations (gather -> write -> judge), then the execution gate check',
  phases: [
    { title: 'Intake', detail: 'haiku gathers, sonnet writes <ID>.intake.md, opus judges (2 rounds max)' },
    { title: 'Planning', detail: 'sonnet writes <ID>.plan.md and opencode prompts, opus judges (2 rounds max)' },
    { title: 'Gate', detail: 'haiku: planning converged in cycle.md and card text unchanged since intake' },
  ],
}

const ID = (args && args.card) || 'PROXIMAOMEGA-89'
const NUM = ID.split('-')[1]
const WT = '/Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88'
const DIR = 'specs/omega-30k/cards'
const CARD = `${DIR}/${ID}.card.md`
const CYCLE = '/Users/brianbruggeman/.local/share/ragd/cards/PROXIMAOMEGA-88/cycle.md'
const PRE = `Card ${ID} (child of epic PROXIMAOMEGA-88: cut omega/ from 310,656 lines at 86351f7bc to <= 31,500 with every api capability kept, one api like proxima's Pipe, one path for every hardware target, variants as degenerate config cases). Budget: 20 minutes.
Work only in the epic worktree. First command: cd ${WT} && git rev-parse --show-toplevel && git branch --show-current
Tripwire: the toplevel must be ${WT} and the branch card/proximaomega-88. If you are in /Users/brianbruggeman/repos/mine/proxima itself (the dirty main checkout) or any sibling under .wt/card/, stop and say so; never substitute a sibling. Every shell command starts with cd ${WT} && welded in.
No cargo builds, tests or model runs in this part (cargo val --help is allowed). No Perl and no Python, scripts or one-liners (owner rule: Rust, shell, or ss). Cite file:line for every claim. proxima's AGENTS.md is binding: reuse an existing pipe, type or helper before writing one; no bespoke backend path; no numeric format named in code (numeric-format-guard).
SPEC.md rev 8 (blob 7d2fec9d) and the card file ${CARD} are read-only here: triage may still edit the card, so record its sha256.`
const RO = 'Read-only: do not edit any file. Report only.'
const FINDING = 'A finding must change what the writer produces or what a check reads; anything else is a note, not a finding.'

const VERDICT = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['YES', 'NO'] },
    checked_cites: { type: 'number' },
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: { section: { type: 'string' }, defect: { type: 'string' }, evidence: { type: 'string' }, fix: { type: 'string' } },
        required: ['section', 'defect', 'evidence', 'fix'],
      },
    },
  },
  required: ['verdict', 'checked_cites', 'findings'],
}

const GATE = {
  type: 'object',
  properties: {
    go: { type: 'boolean' },
    reason: { type: 'string' },
    card_sha_now: { type: 'string' },
    card_sha_intake: { type: 'string' },
    last_pass_lines: { type: 'array', items: { type: 'string' } },
  },
  required: ['go', 'reason', 'card_sha_now', 'card_sha_intake', 'last_pass_lines'],
}

const GATHER = `${PRE}\n${RO}\nTask: Intake gather for ${ID}. Report raw facts with file:line; no opinions.
1. cd ${WT} && shasum -a 256 ${CARD}  (report the hash).
2. Read ${CARD} whole. For every artifact, ac and precedent cite in it, open the cited file:line and quote the line.
3. Carried findings: search specs/omega-30k/reviews/ (triage-p*.json, tasks-r2.judge.json, cut-r2.judge.json, ask-r7.judge.json) for every item that names this card (PROXIMAOMEGA-${NUM}, card ${NUM}, cards lists containing ${NUM}, or ${NUM}:<line>). Quote each item in full with its source file.
4. Reuse inventory: for each artifact the card adds, name the existing code that already does part of it (git grep in omega/, proxima-model-interop/, proxima-primitives/, proxima-tensor/), with file:line and a one-line description.
5. Base facts, build-free only: git ls-files omega | xargs cat | wc -l; sh specs/omega-30k/acceptance.sh; echo EXIT=$?; and any build-free command among the card's ac (scan.sh, tallies, greps) with its output.`

function intakeWrite(gathered) {
  return `${PRE}\nYou may write only ${WT}/${DIR}/${ID}.intake.md.\nTask: write the Intake record for ${ID} (at most 100 lines) from the gather below.
Sections: card sha256 at intake; goal and criteria; base facts (measured, with the command); carried findings: one line each, "resolved: <file:line>" when the current card text already settles it, otherwise "adopted: <the corrected command, count or step the plan must carry>"; reuse: the existing code each artifact builds on (file:line), and what is genuinely new; each ac with its runnable command and exact expected count (correct any command a carried finding shows broken); risks (GPU runs serialize; Versailles CUDA run; anything unmeasured).
Settle empirical questions by running the build-free command once.\n\nGather:\n${gathered}`
}

const INTAKE_JUDGE = `${PRE}\n${RO}\nTask: judge ${DIR}/${ID}.intake.md (Intake). You did not write it. ${FINDING}
Score: (a) the recorded card sha256 matches shasum -a 256 ${CARD} now; (b) every carried item naming this card in specs/omega-30k/reviews/ is listed as resolved (cite checked) or adopted; search the reviews yourself; (c) open at least 8 cites and confirm each; (d) reuse: every artifact names the existing code it builds on, and nothing listed as new already exists (git grep to check); (e) base facts are measured, not derived; (f) every ac has a runnable command and an exact expected count.
verdict YES only if every score passes; otherwise NO with findings.`

function planWrite(intake) {
  return `${PRE}\nYou may write only ${WT}/${DIR}/${ID}.plan.md and ${WT}/${DIR}/${ID}.opencode-<k>.md files.\nTask: write the Plan for ${ID} from its card and ${DIR}/${ID}.intake.md (read both; the intake writer reported: ${intake}).
plan.md (at most 120 lines): ordered steps; per step the file, the exact change (signatures, table rows), the existing items reused (file:line), and estimated hand-written lines; the fewest new lines that satisfy every ac. Then the verification sequence with exact expected counts: Mac capability run (one model-loading or GPU run at a time), clippy and rustfmt on the touched crates, numeric-format-guard --diff main HEAD after commit, the Versailles run if the card has one (git archive export under /mnt/data4/bix-onnx, touch every exported file, PATH=$HOME/.cargo/bin cargo val), scripts/feature-target-gate.sh main.
opencode prompts: one ${ID}.opencode-<k>.md per writer run (k = 1, 2, ...; each run fits in 9 minutes of deepseek flash). Read /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/tickets/OPENCODE-RULES.md and follow it. Each prompt is self-contained: the worktree path, the files to create or edit and the files not to touch, the items to reuse with file:line, the exact signatures, the one build-free or cargo check to run at the end and its expected output, no commits, no Perl or Python.
Return the paths and the step count.`
}

const PLAN_JUDGE = `${PRE}\n${RO}\nTask: judge ${DIR}/${ID}.plan.md and its ${ID}.opencode-*.md prompts (Planning). You did not write them. ${FINDING}
Score: (a) every ac of the card and every adopted item of ${ID}.intake.md is reached by a step or a verification command; (b) minimal code: no new type, helper or abstraction where an existing one serves (git grep to check each new item); (c) each opencode prompt is self-contained and follows OPENCODE-RULES.md (read it at /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/tickets/OPENCODE-RULES.md); (d) GPU and Versailles runs are serial and use the gate profile and cargo val; (e) no bespoke backend path and no numeric format named in code; (f) every verification command has an exact expected count.
verdict YES only if every score passes; otherwise NO with findings.`

const GATE_CHECK = `${PRE}\n${RO}\nTask: execution gate for ${ID}. Run: cd ${WT} && grep '^pass ' ${CYCLE} | tail -2 ; shasum -a 256 ${CARD} ; grep -m1 -iE 'sha256' ${DIR}/${ID}.intake.md
go = true only if both last pass lines read unnecessary=0 insufficient=0 AND the card's sha256 now equals the one recorded in the intake. Report the two pass lines, both shas, and the reason.`

async function station(title, write, judge, rounds) {
  phase(title)
  let feedback = ''
  let draft = ''
  let verdict = null
  for (let round = 1; round <= rounds; round++) {
    draft = await agent(`${write}${feedback}`, { label: `${title}: write r${round}`, phase: title, model: 'sonnet' })
    verdict = await agent(`${judge}\nThe writer reported: ${draft}`, { label: `${title}: judge r${round}`, phase: title, schema: VERDICT, model: 'opus' })
    log(`${title} r${round}: ${verdict ? verdict.verdict : 'no verdict'} (${verdict ? verdict.findings.length : 0} findings, ${verdict ? verdict.checked_cites : 0} cites)`)
    if (verdict && verdict.verdict === 'YES') return { title, round, draft, verdict }
    feedback = `\n\nRevision: an independent judge returned NO. Fix every finding in place and keep what passed:\n${JSON.stringify(verdict ? verdict.findings : [], null, 1)}`
  }
  return { title, round: rounds, draft, verdict, capped: true }
}

phase('Intake')
const gathered = await agent(GATHER, { label: 'Intake: gather', phase: 'Intake', model: 'haiku' })
const intake = await station('Intake', intakeWrite(gathered), INTAKE_JUDGE, 2)
const plan = await station('Planning', planWrite(intake.draft), PLAN_JUDGE, 2)
phase('Gate')
const gate = await agent(GATE_CHECK, { label: 'Gate: converged and card unchanged', phase: 'Gate', schema: GATE, model: 'haiku' })
log(`gate: go=${gate ? gate.go : 'none'} ${gate ? gate.reason : ''}`)
return { card: ID, intake, plan, gate }
