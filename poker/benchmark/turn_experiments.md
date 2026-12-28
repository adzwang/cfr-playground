# PLO4 turn precision and traversal experiments

These historical measurements used a third array for cached action probabilities.
Current builds only store regret and strategy sums, reducing the figures for
training arrays by one third. The initial measurements predate the flat execution tree. They used isolated
builds with dynamic subtree scheduling, the same worker synchronization
and the same betting rules. The current solver offers FP32 training with
`--fp32` and defaults to doubles. See the [benchmark guide](README.md#two-street-measurements)
for the current CPU and GPU commands.

The two cases in [omaha_cases.py](omaha_cases.py) use `AKQJ&ds` against
`QJT9&ds`, 100 in the pot, 400 behind, standard turn bets and raises, and
pot-sized river openings. Both use alternating DCFR, exact public chance,
suit grouping and summary output. These are small ranges on a Ryzen 5
5600X under WSL2 with GCC 14 and `-O3`.

## What the CPU reads

The [training arrays](../solver.cpp) store a contiguous row per action.
For three hands and two actions, one decision occupies six consecutive
entries in **each** of the three arrays.

```text
                check                   bet
current_policy  [h0   h1   h2]          [h0   h1   h2]
regret_sum      [h0   h1   h2]          [h0   h1   h2]
strategy_sum    [h0   h1   h2]          [h0   h1   h2]
```

The index is `node.offset + action * hand_count + hand`. Advancing a hand
advances one element. A 64-byte cache line holds eight doubles or sixteen
floats. Checking regret signs only needs the regret array. Updating regrets
and averages touches all three arrays. The blocker loop has a different
access pattern. Its subset IDs are contiguous, but an ID selects a weight
at a potentially unrelated address.

The [betting tree](../betting_tree.hpp) stores siblings together in a
vector. A depth-first walk follows the first child to its own separate
vector before returning to the next sibling. On this build, each node
occupies 80 bytes including two 24-byte vector objects, even at a terminal.
Action strings live separately. Counts below include the expanded river
copies. Byte totals exclude spare capacity, allocator overhead and scratch.

| | AcKc8c7c | AcKd8c7h |
| --- | ---: | ---: |
| River representatives | 22 | 48 |
| Decision nodes | 34,680 | 74,824 |
| Chance nodes | 711 | 711 |
| Terminals | 51,816 | 112,214 |
| Stored action names | 71,564 | 153,620 |
| Nodes and string objects, MiB | 8.84 | 19.01 |
| Entries per persistent array | 772,876 | 3,947,888 |

## Precision

The first three builds perform training arithmetic in double precision.
Mixed stores only the cached policy as floats. Float storage also rounds
regrets and cumulative strategies to floats on write. FP32 training uses
floats for the training arithmetic including reach, blockers and chance.
All four evaluate the average strategy and best responses in double
precision. The last variant transfers strategy sums to a separate evaluator.
The measurements include both best-response passes. They exclude setup,
file transfer, final EV reporting and strategy export.

Medians of four rotated runs pinned to one logical CPU. The boards used
30 and 12 iterations respectively. The short runs measure throughput.
Their iteration counts are too small to judge convergence.

| Build | Bytes per hand and action | AcKc8c7c MiB | AcKd8c7h MiB | AcKc8c7c ms/iter | AcKd8c7h ms/iter |
| --- | ---: | ---: | ---: | ---: | ---: |
| Double | 24 | 17.69 | 90.36 | 22.44 | 66.62 |
| Mixed storage | 20 | 14.74 | 75.30 | 23.17 | 67.85 |
| Float storage | 12 | 8.84 | 45.18 | 24.94 | 69.62 |
| FP32 training | 12 | 8.84 | 45.18 | 22.36 | 57.41 |

MiB counts only the three training arrays. Float storage halves those bytes.
Only FP32 training showed a clear speed improvement on the mixed-suit board
in this sample. Its additional evaluator has a different cache warmup.

### Quality at fixed iteration counts

Six workers, 350 iterations on AcKc8c7c and 100 on AcKd8c7h. EV and
exploitability are in chips. The target is 0.1 chips in these games.

| Build | AcKc8c7c OOP EV | Exploitability | AcKd8c7h OOP EV | Exploitability |
| --- | ---: | ---: | ---: | ---: |
| Double | 26.3435 | 0.07609 | 91.9892 | 0.07114 |
| Mixed storage | 26.3323 | 0.05589 | 91.9879 | 0.06957 |
| Float storage | 26.3286 | 0.09297 | 91.9871 | 0.07251 |
| FP32 training | 26.3255 | 0.08621 | 91.9873 | 0.07220 |

All four met the target at these checkpoints. The differences in
exploitability show how rounding can change later decisions. These
snapshots cannot establish which variant reaches a target fastest.
The mixed and float storage builds also passed the 13 independent
[turn replay](../verification/verify_turn.py) cases.

## Traversal

A warm iteration on AcKd8c7h made 606,536 calls to resize the measured
decision workspace vectors. Of those, 565,096 kept the same size.
None increased capacity. On AcKc8c7c the counts were 281,848 and 106,632,
also with zero capacity growth. Shrinking and later growing a vector can
still initialize elements again while reusing the allocation.

Six single-thread runs per variant with rotated order, 16 and 6 iterations
respectively. Compare within each experiment since system load varied.

| Traversal | AcKc8c7c ms/iter | AcKd8c7h ms/iter |
| --- | ---: | ---: |
| Original | 22.93 | 73.25 |
| One flat utility buffer per depth | 21.93 | 73.80 |
| Direct terminal calls and skipping unused hero reach | 22.34 | 71.15 |

A separate layout trial replaced stored action strings with a typed
incoming action and chip amount, formatting names only at export. That
reduced the node to 56 bytes and eliminated the separate label vectors.
On the mixed-suit board, peak process memory dropped from 115.5 to
105.4 MiB. Median ms/iteration went from 78.36 to 75.82. On the four-club
board memory went from 31.4 to 26.6 MiB and time from 26.35 to 26.41.
These timings overlap substantially. The clearest benefit was memory.

## Integrated flat tree and FP32 training

A follow-up comparison used 12 CPU threads, exact chance, suit grouping
and the same workloads. These are medians of three runs in rotating order
with GNU time reporting peak resident memory for the whole process.
The two double builds returned the same EV and exploitability on both
boards. FP32 uses separate double workspaces for evaluation.

| Board | Iterations | Original MiB | Flat FP64 MiB | Flat FP32 MiB | FP32 training arrays MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| AcKc8c7c | 350 | 31.75 | 25.13 | 16.38 | 8.84 |
| AcKd8c7h | 100 | 116.00 | 101.13 | 56.13 | 45.18 |

To repeat the current builds, run the following commands with and without
`--fp32` and compare the grouped rows.

```sh
bazel build //poker:turn
python3 -B poker/benchmark/turn_benchmark.py --case turn4-full --threads 12 --iterations 350 --fp32
python3 -B poker/benchmark/turn_benchmark.py --case turn4-full-mixed --threads 12 --iterations 100 --fp32
```
