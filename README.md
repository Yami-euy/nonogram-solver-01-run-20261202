[![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Yami-euy/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Yami-euy/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver

Entry for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202): one program that answers a set of 10 nonogram puzzles in a single run.

## How it works

`main.ts` (Node 22, stdlib only, no dependencies, no network, no wall clock) reads each `puzzle.txt` from `/input/<id>/` and writes `/output/<id>/solution.txt`:

1. **Exact line solving** — forward/backward DP over each row/column clue enumerates every consistent placement; cells forced by all placements are fixed. Propagates to a fixed point over dirty rows/columns.
2. **Full probing** — every unknown cell is tried both ways; contradictions prune, agreements force cells.
3. **Deterministic DFS search** — branches on the line with the fewest unknown cells, trying each consistent placement (fewest first); a single-cell branch is the fallback. All budgets are counted in work (line solves / search nodes), never in wall-clock time, so two runs produce byte-identical output.

## Practice-set result

| Puzzles | Score |
| --- | --- |
| i001–i006 (15–50 a side) | 1000 each |
| i007–i010 (60–70 a side) | 0 (budget-capped) |
| **Total** | **600,000 / 1,000,000 in ~8.3 s of the 60 s wall** |

The house baseline (line-guess 1.0.0) scores 200,000 on the same practice set.

## Run locally

```sh
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

SPDX-License-Identifier: MIT — see [LICENSE](LICENSE).
