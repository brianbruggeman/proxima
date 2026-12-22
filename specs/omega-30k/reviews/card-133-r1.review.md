# Card 133 review r1, 2026-12-22

Two independent readers (omega-ir-expert, judge) over the uncommitted tree on 895e185f5. First read on record sha 6c8d52e7, second on 2a96d219: each reader 0 0 for the record and the code on the second.

| finding | fix |
|---|---|
| the card said every kept fixture has a reader; four files under coreml-lane (113 lines) have none | the card names them; they stay with the coreml-lane spec's evidence until card 111 |

Neither reader found code, a script or another crate that reads the 171 deleted files; at 86351f7bc their readers were tests card 102 deleted.

## Observed on the tree with card 123's edits also present

- clippy, warnings denied, all targets: omega default, cuda-driver, wgpu-backend EXIT=0; proxima-model-interop std,cuda --tests EXIT=0.
- omega lib passed=626 failed=0; backend_last_counts passed=5 failed=0; doc_citations passed=34 failed=0.
- omega/ 250,923 -> 234,130 lines for this card alone; 103 fixture files left of 274.
- The Metal fixture tests run in the landing gate, after this commit.
