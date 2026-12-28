# Sliding 15-Puzzle Blitz — Fastest Solver

[![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/shincanx/puzzle-blitz-d28a3/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/shincanx/puzzle-blitz-d28a3/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Entry for the make.fun bounty
[Sliding 15-Puzzle Blitz: Fastest Solver](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012):
given solvable 4x4 sliding-puzzle boards (several per input file, four
lines of four integers each, `0` is the blank), print the minimum number
of single-tile slides for each board, one per line. Pure Python 3
standard library, no stored tables.

## Approach

A* over packed 64-bit states (one nibble per cell), guided by the maximum
of several **additive (disjoint) pattern-database partitions**. Each
partition splits the 15 tiles into disjoint groups; a group's table is
the exact minimum number of moves of that group's tiles needed to bring
them home ignoring the other tiles, so a partition sum is admissible,
and so is the maximum over partitions.

- Tables are built at run time by a **bitset BFS**: one Python `int` is
  the frontier bitset over the `16^k` abstract states of a `k`-tile
  group, and frontier expansion is a few big-int AND/shift/OR operations
  per level. Groups that are mirror/transpose images of each other share
  one canonical table through a position transform, so the four
  partitions used for medium files need only four 4-tile tables and
  three 3-tile tables.
- For hard files a **5-5-5 partition** is added. Its tables are kept as
  **gradient bitsets** (for each abstract state and slide direction,
  whether the slide raises the group's exact distance), avoiding a
  byte-per-state table for `16^5` states.
- Every partition sum changes by exactly ±1 per slide, so a child's
  heuristic is `h+1` iff some partition attaining the parent's maximum
  increases, else `h-1`. Child generation therefore only tests the
  maximal partitions instead of recomputing every sum.
- A node's partition sums are **materialised once when popped**, from
  the parent sums stored in the node, not for every generated child.
- The open list is bucketed by `(f, g)` with `g` descending inside each
  `f` — heap A* tie-breaking (deepest first on the f plateau) at O(1)
  per push/pop. Tie-breaking alone roughly halves expansions versus a
  plain LIFO bucket on these boards.
- Mode is chosen from the Manhattan + linear-conflict value of the
  input boards: easy files use two partitions (block + shift), medium
  files four (block + row + col + shift), hard files four plus 5-5-5.
  An expansion budget upgrades the mode mid-file if a board turns out
  harder than estimated.

## Verification

- Brief sample `2 3 7 4 / 1 5 0 8 / 9 6 10 12 / 13 14 11 15` → `9`;
  solved board → `0`; one-move board → `1`.
- Public examples `ex1-brief` and `ex2-near` match the reference output.
- Practice files `p1`–`p5` (depths 31–60) all match the reference
  output exactly.
- Cross-checked against an independent IDA* solver (Manhattan + linear
  conflicts) on random-walk boards (walk 30 and walk 36, 12 boards
  each): identical optimal depths.

## Benchmark vs the previous entry (e2)

Random-walk boards without reversal, 12 boards per process, fixed seed
20261228, minimum of 3 subprocess repetitions (whole process, Python
startup and table construction included), measured on a shared,
CPU-throttled VM (Python startup alone ≈25 ms there):

| boards | depths | expansions | this entry | e2 (reported earlier session) |
|---|---|---|---|---|
| walk 30 | 22–30 | 3,919 | ≈79 ms | 61 ms |
| walk 40 | 26–40 | 54,926 | ≈323 ms | 284 ms |
| walk 50 | 24–44 | 112,457 | ≈806 ms | 895 ms |

The e2 figures come from an earlier, less throttled session, so the
absolute numbers are not directly comparable. In a same-session,
interleaved in-process comparison against a faithful replica of the e2
design (heap A*, `h = max(Manhattan+linear-conflict, 2x2-block PDB)`),
this solver's search was ≈2.6x faster on walk 40 (241 ms vs 626 ms,
54,926 vs 80,513 expansions) and ≈1.7x faster on walk 50 (1,152 ms vs
1,932 ms before the 5-5-5 component was added; 112,457 expansions with
it). Practice files p1–p5 take ≈1.6–2.7 s per file on the throttled VM
(e2: 2.3–5.2 s per file reported), with identical correct output.

## Usage

```sh
python3 main.py < boards.txt
```

## License

MIT — see [LICENSE](LICENSE).
