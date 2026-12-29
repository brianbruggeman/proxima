---
name: model-calibration
description: Choose verification, scope, delegation and reporting practices for the task.
---

# Calibrate the work

- Start with the requested outcome and the evidence that would establish it.
  For a simple change, one direct check may suffice. For a risky one, test
  boundary cases and failure paths. Repeat a check when inputs change or
  evidence conflicts. A second reading cannot replace a required test.
- Read the relevant sources before deciding. When context is limited, carry
  forward paths, commands, observations and unresolved questions.
- Delegate only when authorized and the work can be checked independently.
  Keep coupled decisions together. Match reasoning effort to uncertainty and
  cost of error. Keep the acceptance criteria fixed across workers.
- Report progress when it affects the user's decisions. Give the outcome,
  evidence and remaining limits. In reviews, include every grounded finding
  and distinguish severity from confidence.
- When writing a role, specify inputs, allowed actions and observable outputs.
  Keep model selection and tool configuration outside the role.

## Evidence requirements

- **Ground claims in source.** Read the file, cite `file:line`. An inferred
  claim is wrong at any model size (guiding-principles principle 6).
- **A perf claim without a bench number is not a claim** (principle 18).
- **The evidence ladder** — measurement → result → conclusion → decision
  (principle 19). No generation gets to skip a rung.
- **Do the correct thing, no punt** (principle 15).
- **The incumbent's behaviour is the oracle** (principle 14).
