# CPU measurements

Run from the repository root. All modes use one solver thread, board
`2c4d6h8sTc`, a 100-chip pot, 400 effective and the standard betting tree.
Full ranges mean 1,081 combos per player. Keep compiler flags, machine load
and CPU affinity consistent when comparing runs.

## Wall time

```sh
bazel run //nlh/benchmark
bazel run //nlh/benchmark -- --convergence
```

The first command is also available as `bazel run //nlh:benchmark`. It reports
median time over five end-to-end CFR+ solves including output table construction.
The two cases use 1,000 iterations of QQ versus AA/JJ and 50 full-range iterations.

The second command compares alternating CFR, CFR+, two linear averaging
schedules and DCFR. Each case uses full ranges, checks exploitability every
50 iterations and stops at 0.5% of the pot or 2,000 iterations. It reports
the median of three solves, rotating the order. The timer includes setup
and best responses and excludes table construction. Compare elapsed time
for rows marked `reached`. A `capped` row missed the target. Equal iteration
counts mean the variants passed at the same checkpoint.

## Sampling profile

Requires Python 3, GCC 14 and GNU binutils on 64-bit little-endian Linux
with glibc. Set `CXX` to select another compatible compiler. The script builds
a separate executable with `-O3 -g -pg -no-pie` so profiling instrumentation
stays out of release timings.

```sh
python3 nlh/benchmark/cpu_profile.py
python3 nlh/benchmark/cpu_profile.py --algorithm cfr+ --iterations 3000
```

The default is 2,000 full-range DCFR iterations. The script prints a new
temporary directory or accepts `--output PATH` for a new directory. It saves
the compiler version and commands, binary, solver source, solve summary,
raw `gmon.out`, GNU gprof flat profile in `functions.txt` and a source
breakdown in `lines.txt`. Use `--source PATH` to compile another nlh directory.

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
g++-14 -std=c++23 -O3 nlh/{cards,solver,main}.cpp -o "$work/after"
python3 nlh/benchmark/compare.py "$work/before" "$work/after"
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
