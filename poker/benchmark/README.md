# CPU measurements

Run from the repository root.

## CPU flop equity

```sh
bazel build //poker:equity
python3 -B poker/benchmark/flop_equity.py --cards 6 --games 272 --width 16 --threads 6
python3 -B poker/benchmark/flop_equity.py --cards 4 --games 18 --width 64 --threads 6
```

The benchmark generates seeded weighted ranges with the specified number
of hands per seat. It measures whole processes including table construction,
input parsing, exact runouts and CSV output. It checks both seats' masses,
their combined pot share and identical output on repeats. The default is
three runs. These synthetic games need no hand histories. The
[equity tool](../flop.md#exact-equity-without-betting) does no CFR training.

## Persistent GPU equity

```sh
bazel build --config=cuda //poker:equity
python3 -B poker/benchmark/flop_equity.py --compare-gpu --repeat 5 --cards 6 --games 16 --width 128
bazel test --config=cuda //poker:gpu_test --test_filter='GpuEquity.*'
```

The comparison starts two [streaming workers](../flop.md#persistent-gpu-equity)
and checks each CSV response byte for byte. It reports startup separately,
discards one warm-up per worker and alternates the order of the requests.
The timings include input and output pipes, parsing, CUDA transfers and
weighted reduction. They measure exact equity features only.

Medians of five requests with six host threads on the RTX 3060. The GPU
worker took 231–303 ms to start. Keeping it alive matters for small games.

| Game | Flops | Hands per seat | CPU | GPU | Saved |
|---|---:|---:|---:|---:|---:|
| PLO4 | 16 | 64 | 44.09 ms | 8.00 ms | 36.09 ms (81.9%) |
| PLO5 | 16 | 128 | 118.80 ms | 19.90 ms | 98.89 ms (83.2%) |
| PLO6 | 16 | 128 | 106.29 ms | 20.80 ms | 85.49 ms (80.4%) |
| PLO6 | 272 | 16 | 53.03 ms | 23.37 ms | 29.66 ms (55.9%) |
| PLO6 | 6 | 512 | 464.51 ms | 124.61 ms | 339.90 ms (73.2%) |
| PLO6 | 1 | 16 | 0.81 ms | 0.74 ms | 0.07 ms (8.5%) |

## First PLO profile

```sh
python3 -B poker/benchmark/omaha_profile.py
```

This builds a separate single-thread binary with GCC 14, then runs 40 DCFR
iterations of PLO6. The spot uses `rundown&ss` against `rundown&ts` on
`AcKd8c7h2c` with a 100-chip pot, 400 effective and standard bets.
Change the workload with `--case plo4`, `--case plo5` or `--case symmetric`.
For a longer sample, add `--iterations 150`.

The script prints a temporary directory and the most frequently sampled
source lines. Inside that directory, start with `less -S functions.txt`.
Press `q` to exit. GNU gprof estimates CPU usage by periodically recording
the instruction address. At 100 Hz, one sample represents about 10 ms
of CPU time. For example, 90 of 300 samples gives an estimate of 30%.

* **% time** and **self seconds** estimate the time spent in a function's
  own instructions. Look at the first few rows for optimisation candidates.
* **calls** counts instrumented function entries. Inlining can eliminate
  calls. A frequently called function may still be cheap.
* **cumulative seconds** adds the self times of all rows so far.
* **lines.txt** uses `addr2line` to locate samples in the solver and Omaha
  sources. Compiler optimisations can move instructions between lines.
* **commands.txt** records how the binary was built and run. The `-g` flag
  supplies source locations and `-pg` enables profiling. To inspect the call
  graph, run `gprof -b -q ./river gmon.out | less -S` in the profile directory.

The profile covers startup, range expansion and solving. It cannot count
cache misses or establish that a particular load stalled the CPU.
Use the release benchmark to check whether a change made solves faster.

## PLO blocker loops and hardware counters

```sh
bazel run //poker/benchmark:omaha_blockers
```

This times the terminal calculations for the same PLO4, PLO5 and PLO6 ranges
as the wall-time benchmark. Each repetition evaluates both seats on one
thread. Range expansion, blocker construction and the first allocation of
the worker's temporary arrays happen before timing. The synthetic reaches
are deterministic. `active=1/1` gives every hand positive weight and
`active=1/4` gives every fourth hand positive weight.

Compare `median_us` for the same row across builds. It is the median of
five samples in microseconds per pair of seat evaluations. The checksum
is a quick sanity check. Use the solver tests for correctness.

On Linux the benchmark uses `perf_event_open` for user-space counts per
repetition, averaged over all five samples. Unavailable events show
`n/a`. Counts are scaled by the fraction of time the event ran when
the kernel multiplexed counters. The generic cache events depend on the
CPU and VM, so avoid interpreting them as specific L1 or L2 misses.

Use gprof for a quick source-line sample. If the `perf` command is
installed, use it to measure the whole release process, including setup,
without the profiling build's `-pg` instrumentation.

```sh
bazel build //poker:river
perf stat -r 5 -e cycles:u,instructions:u,branches:u,branch-misses:u,cache-references:u,cache-misses:u \
    bazel-bin/poker/river --game=plo6 AcKd8c7h2c 'rundown&ss' 'rundown&ts' \
    100 400 standard 40 --algorithm=dcfr --threads=1 --summary --stats
```

## Two-street measurements

See the [turn experiments](turn_experiments.md) for the earlier precision
and traversal experiments. The [flat execution tree](../turn.md#memory-layout-and-precision)
is now used in all CPU solves. The scripts `turn_benchmark.py`, `omaha_benchmark.py`
and `omaha_profile.py` accept `--fp32` for single-precision training.

The optional [NVIDIA GPU benchmark](gpu/README.md) runs the entire DCFR
training loop on the GPU for small turn ranges. Its runner builds the CPU
library through Bazel. The regular solver and tests have no CUDA dependency.

Run these commands on Linux with GNU time installed. The benchmark uses the
same executable as the river CLI. Choose `turn4`, `turn5` or `turn6` for the
small trees with pot-sized openings and `click,max` raises.

The main deep turn cases `turn4-deep`, `turn5-deep` and `turn6-deep` use
100 in the pot, 800 behind, half-pot and pot openings on the turn,
`click,3x,max` raises and pot openings on the river. The weighted and
other `-deep` variants use the same menu. `turn4-deep-sizes` expands the
opening sizes. `turn4-deep-raises` keeps the full raise menu at 600 behind.
`turn5-packed` and `turn6-ties` exercise packed indices and rank grouping
respectively at 400 behind with `click,max` raises.

```sh
bazel build //poker:turn
python3 -B poker/benchmark/turn_benchmark.py --case turn5 --iterations 100 --repeat 5
python3 -B poker/benchmark/omaha_profile.py --case turn5 --iterations 260
```

For the expanded PLO4 tree, use `turn4-full` on `AcKc8c7c` or
`turn4-full-mixed` on `AcKd8c7h`. Both use `AKQJ&ds` against `QJT9&ds`,
100 in the pot, 400 behind, standard turn openings and repeated raises,
and pot-sized river openings. The first board permits suit grouping.
The second keeps all 48 river cards distinct.

```sh
python3 -B poker/benchmark/omaha_profile.py --case turn4-full --isomorphism --iterations 350
python3 -B poker/benchmark/omaha_profile.py --case turn4-full-mixed --isomorphism --iterations 150
python3 -B poker/benchmark/omaha_benchmark.py --case turn4-full --isomorphism --threads 1 2 4 6 --iterations 40
python3 -B poker/benchmark/omaha_benchmark.py --case turn4-full-mixed --isomorphism --threads 1 2 4 6 --iterations 20
python3 -B poker/benchmark/turn_benchmark.py --case turn4-full-mixed --fp32 --threads 12 --iterations 100
```

The first two commands profile one thread with gprof. These run lengths
give each profile several hundred samples on a Ryzen 5 5600X. The next
two commands time the release binary, checking that EV and exploitability
match across thread counts. Divide loop time by iterations to compare boards.

`turn_benchmark.py` rotates the order of exact, suit-grouped, sampled and
combined solves. See [omaha_cases.py](omaha_cases.py) for ranges and menus.

* Wall time includes startup and final evaluation. Loop time includes the
  best-response checks. The last check always covers every possible river.
* Peak MiB is the highest resident set reported by GNU time. CFR MiB counts
  the two persistent training arrays. The benchmark omits strategy export.
* Rivers counts trained representative subtrees per chance node.
* Exploitability is in chips. The same number of sampled iterations can
  produce a much less accurate strategy. To compare time to a target use
  the [turn CLI](../turn.md) with `--target`, `--interval` and `--progress`.

## PLO wall time and thread scaling

```sh
bazel build //poker:river
python3 -B poker/benchmark/omaha_benchmark.py --threads 1 2 4 6
python3 -B poker/benchmark/omaha_benchmark.py --case symmetric --threads 1 4 --compare
```

Each row gives the median of three runs, rotating execution order. Adjust
with `--repeat` and `--iterations`. Wall time includes startup and range
expansion. Loop time starts after setup and includes best-response checks.
For a speedup, divide the one-thread time by the multi-thread time in the
same column. The script checks full-precision EV and exploitability across
thread counts within each mode. `--compare` adds sparse terminal evaluation
and suit grouping, each separately. The symmetric board has three absent
suits. The ordinary PLO6 board has no nontrivial suit symmetry.

## NLH workloads

The following NLH modes use one solver thread, board
`2c4d6h8sTc`, a 100-chip pot, 400 effective and the standard betting tree.
Full ranges mean 1,081 combos per player. Keep compiler flags, machine load
and CPU affinity consistent when comparing runs.

### Wall time

```sh
bazel run //poker/benchmark
bazel run //poker/benchmark -- --convergence
```

The first command is also available as `bazel run //poker:benchmark`. It reports
median time over five end-to-end CFR+ solves including output table construction.
The two cases use 1,000 iterations of QQ versus AA/JJ and 50 full-range iterations.

The second command compares alternating CFR, CFR+, two linear averaging
schedules and DCFR. Each case uses full ranges, checks exploitability every
50 iterations and stops at 0.5% of the pot or 2,000 iterations. It reports
the median of three solves, rotating the order. The timer includes setup
and best responses and excludes table construction. Compare elapsed time
for rows marked `reached`. A `capped` row missed the target. Equal iteration
counts mean the variants passed at the same checkpoint.

## SIMD builds

The solver uses GCC 14's `<experimental/simd>` to normalise independent
hands together. The default x86-64 build uses two doubles per batch. On
an AVX2 host you can opt into four. Only `poker/solver.cpp` gets the extra
compiler flags. There is no runtime CPU dispatch in the AVX2 build.

```sh
bazel test --config=avx2 //poker/...
bazel run --config=avx2 //poker/benchmark -- --convergence
bazel run --config=avx2 //poker:river -- 2c4d6h8sTc all all 100 400 standard 400 --algorithm=dcfr --summary
```

Compare the two binaries on the same CPU. Save the default executable
before rebuilding, since Bazel updates the same output path.

```sh
work=$(mktemp -d)
bazel build //poker:river
cp bazel-bin/poker/river "$work/default"
bazel build --config=avx2 //poker:river
cp bazel-bin/poker/river "$work/avx2"
python3 poker/benchmark/compare.py "$work/default" "$work/avx2" --repeats 7
```

To inspect GCC's automatic vectorisation decisions and the instructions
generated for explicit batches, run these from the repository root.

```sh
work=$(mktemp -d)
g++-14 -I. -std=c++23 -O3 -mavx2 -ffp-contract=off -fopt-info-vec-all="$work/loops.txt" \
    -c poker/solver.cpp -o "$work/solver.o"
grep 'solver.cpp:.*optimized: loop vectorized' "$work/loops.txt" | sort -u
objdump -d "$work/solver.o" | grep 'vdivpd.*ymm'
```

The regret update and reach multiplication use automatic vectorisation.
The policy division uses a mask for hands with zero positive regret and a
scalar loop for any remaining hands. Tiny ranges may never fill a batch.
Blocker totals remain scalar because different hands can write the same
card's running total.

## Sampling profile

Requires Python 3, GCC 14 and GNU binutils on 64-bit little-endian Linux
with glibc. Set `CXX` to select another compatible compiler. The script builds
a separate executable with `-O3 -g -pg -no-pie` so profiling instrumentation
stays out of release timings.

```sh
python3 poker/benchmark/cpu_profile.py
python3 poker/benchmark/cpu_profile.py --algorithm cfr+ --iterations 3000
```

The default is 2,000 full-range DCFR iterations. The script prints a new
temporary directory or accepts `--output PATH` for a new directory. It saves
the compiler version and commands, binary, solver source, solve summary,
raw `gmon.out`, GNU gprof flat profile in `functions.txt` and a source
breakdown in `lines.txt`. Use `--source PATH` to compile another solver directory.

The line report maps sampled instruction addresses to the first solver.cpp
frame reported by addr2line, including inlined code. Percentages use all
recorded histogram samples as the denominator. Treat them as estimates.
Optimisation can move instructions between source lines and profiling adds
overhead. Use release builds for timing comparisons.

## Comparing revisions

This example compares the pre-optimisation solver at `0fc48de` with the
working tree without switching branches. Supply a different commit if needed.

```sh
work=$(mktemp -d)
git archive 0fc48de nlh | tar -x -C "$work"
g++-14 -std=c++23 -O3 "$work"/nlh/{cards,solver,main}.cpp -o "$work/before"
g++-14 -I. -std=c++23 -O3 poker/{holdem,main,omaha,omaha_cards,omaha_range,omaha_symmetry,solver}.cpp -o "$work/after"
python3 poker/benchmark/compare.py "$work/before" "$work/after"
```

The script alternates execution order and compares medians of five runs
per executable. It times the whole process with `--summary` and aborts on
any difference in printed EV or exploitability. It checks full ranges at
170 DCFR and 130 CFR+ iterations and the polar case at 4,500 CFR+ iterations.
Optionally prefix the Python command with `taskset -c 4` to pin both binaries
to a single available logical CPU.

The solver precomputes rank boundaries and caches current strategies until
regrets change. The latter costs one extra double per action and acting
hand at each decision. For the full-range default tree, 296 action edges
times 1,081 hands times 8 bytes is about 2.44 MiB of extra strategy data.

## Flop and turn memory

```sh
bazel build //poker:flop
python3 -B poker/benchmark/turn_benchmark.py --case flop4 --threads 3 --iterations 25
python3 -B poker/benchmark/turn_benchmark.py --case flop4-standard --threads 6 --iterations 3
python3 -B poker/benchmark/turn_benchmark.py --case turn4-wide --fp32 --iterations 6 --repeat 5
```

The flop cases compare exact enumeration with and without suit grouping.
`flop4`, `flop5` and `flop6` have a 100-chip pot, 100 behind and only
all-in bets. `flop4-standard` uses the standard opening menu on all three
streets. The rivers column counts representative ordered turn-river pairs.
Use the [flop CLI](../flop.md) to measure time to an exploitability target.

The wide turn case uses four double-suited hand classes per player.
At six iterations, compare peak memory and training time. This short test
does not establish convergence. The two persistent arrays take 8 bytes per
hand and action in FP32 or 16 bytes in FP64. Peak memory also includes
the tree, runout data and each worker's temporary action probabilities.
