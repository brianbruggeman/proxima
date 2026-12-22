# Cards 102 and 98 review r2, 2026-12-22

Two independent readers on record sha b2dc4a43, over the uncommitted tree on e82ab86a7.

## Reader 1: judge (opus), planning record. Unnecessary 0, insufficient 5

| finding | fix |
|---|---|
| 104 needs omega/src/msl empty, but 110 owned the three kept builder files and runs later | the deletion moves from card 110 to card 104 |
| the kernel text guard compared two fields with a three-field file that has a header | guard text names kernel-text.sh, three fields and the header filter in 94, 97, 103, 104 |
| 111 and 112 still count lines card 131 removes | 111 to 33,308 and 112 to 1,938 |
| 97 (d) limit of 16 had no source | 80, from TASKS.md:22-23 |
| measured figures predate the writer's last edit | 276,694 lines, pattern A 2,959, card 102 net 33,543 |

It read cells-mac.txt in specs/, which is card 89's run. The run for this tree is
~/.cache/proxima-onnx/proximaomega-102/writer-3/cells-mac.txt: cpu=5 metal=20 passed=35 failed=0, 0 differing identity lines.
That file is byte-identical to the tracked one, so the tracked one is not touched.
