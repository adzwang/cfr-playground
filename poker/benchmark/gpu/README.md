# CUDA turn experiment

For the main solver, see [how to profile CUDA traversal](PROFILE.md) or run
[the CPU and GPU comparison](traversal.py). The fixed turn experiment follows.

This benchmark trains alternating DCFR on small PLO4, PLO5 and PLO6
fixtures. It uses the solver's betting rules, hand rankings and legal
river cards. It has a fixed menu, a 100-chip pot and 400 effective.

Run from the repository root on Linux or WSL with an NVIDIA driver,
Bazel, GCC 14 and CUDA headers plus NVRTC. The runner looks in
`CUDA_HOME`, system paths and the Python environment's NVIDIA runtime
and NVRTC packages. It builds `//poker:solver`, links a temporary C++
driver and compiles [turn.cu](turn.cu) at runtime. No nvcc is needed.

```sh
python3 -B poker/benchmark/gpu/run.py --verify
python3 -B poker/benchmark/gpu/run.py --case mixed --cpu-threads 12 --repeat 3
python3 -B poker/benchmark/gpu/run.py --case clubs --cpu-threads 12 --repeat 3
```

Use `--iterations N` to override the fixture length. Cases `plo5` and
`plo6` use tiny explicit ranges for correctness checks. The two PLO4
cases use `AKQJ&ds` against `QJT9&ds`, the standard turn menu, repeated
raises and pot-sized river openings. Both enumerate all legal rivers.

## Isolated blocker benchmark

```sh
python3 -B poker/benchmark/gpu/blockers.py
```

The [benchmark](BLOCKERS.md) times fold and showdown evaluation in isolation. The two GPU kernels
compare hands directly using card masks and ranks. They avoid storing a
hand-pair matrix but still visit every pair. Open [scan.html](scan.html)
locally in a browser to explore a different algorithm. Change a hand's
reach and follow its contribution through the blocker prefix sums.

## Work distribution

[game.hpp](game.hpp) expands the public tree in breadth-first order.
Each node keeps the turn hand order for every runout. The GPU allocates
a row as wide as the larger range for each public node, even for blocked
hands. Zero entries in the terminal tables remove impossible deals.

[turn_gpu.cpp](turn_gpu.cpp) uploads the tree, initial reaches and
board-specific payoff tables once. For each player the host launches
three kinds of work in order on one CUDA stream.

1. Descend one level at a time. Compute regret-matched action probabilities
   and send both players' reaches to the children.
2. Evaluate all folds and showdowns together. Each thread handles one
   terminal and one hero hand. Adjacent hero hands occupy adjacent
   addresses for a given opponent hand.
3. Ascend one level at a time. Combine action or chance values and update
   the acting hero's regrets and cumulative strategy. At chance, divide
   by the number of legal river cards for a disjoint deal, 40, 38 or 36.

The device keeps FP32 policies, regrets, strategy sums, reaches and
values across all iterations. The host downloads the strategy sums once.
It evaluates both seats' EVs and best responses in double precision using
the production blocker sweeps and chance projections. It checks that the
EVs sum to the starting pot.

## Reading the device arrays

Each [`Buffer<float>`](device.hpp) owns one contiguous allocation in GPU
memory. In [turn.cu](turn.cu), the entry at `node * WIDTH + h` has two
different interpretations depending on the array.

* `oop` and `ip` hold the two players' reaches at the node. `values`
  holds the current hero's counterfactual value there.
* `policy`, `regrets` and `sums` describe the **incoming action** for
  hand `h` of the parent decision's acting player. Even a fold terminal
  can hold a regret for folding. The root and children of chance nodes
  have no incoming player action.

For the mixed PLO4 case there are 187,749 rows per buffer. The root takes
one, player actions take 153,620 and river deals take 34,128. With width
36, each buffer holds 6,758,964 floats. Regrets and cumulative strategy
must survive between iterations. Reaches, current policies and values
can be recomputed or recycled after their last use. The current prototype
uses the same rectangular layout for all six.

`--verify` runs three iterations on all four fixtures. A [scalar CPU
reference](verify.hpp) recursively visits the tree, tests masks and
compares hand ranks directly. It adds opponent hands in the same order
as the GPU and compares every accumulated strategy entry exactly.
Both builds disable fused multiply-add contraction for this comparison.
The production CPU solver groups hands by rank and sums subsets in a
different order. Even small rounding differences can break ties in
regret matching and change the next iteration.

## Measurements

Medians of three runs on a Ryzen 5 5600X and RTX 3060 under WSL2.
The CPU comparison uses 12 threads, FP32 and suit grouping. The GPU
uses physical hands without grouping. Gaps are exploitability in chips.

| Board | Iterations | GPU training ms/iter | GPU total s | CPU total s | GPU gap | CPU gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AcKd8c7h | 100 | 2.43 | 0.77 | 1.14 | 0.0741 | 0.0722 |
| AcKc8c7c | 350 | 2.51 | 1.41 | 1.66 | 0.0948 | 0.0679 |

Training time starts after one discarded warm-up iteration. GPU total
includes CUDA initialization, runtime compilation, tree construction,
transfers, warm-up, training and CPU evaluation. CPU total times the
regular `solve` call without strategy export. Neither total includes the
Bazel build, compiling the host executable or the scalar verification run.
These are fixed iteration counts. Time to a common exploitability can
differ, especially on the four-club board where the CPU groups rivers.

Both PLO4 cases use 187,749 public nodes and 157.4 MiB in device buffers.
The experiment caps ranges at 128 hands per player and has no sampling.
It stores dense hand-pair tables per board, with space and terminal work
quadratic in range width. For wider ranges, the main research question is
how to parallelize the CPU solver's rank and blocker sweeps while keeping
intermediate state within the VRAM budget.
