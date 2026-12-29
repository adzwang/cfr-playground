# Heads-up PLO4, PLO5 and PLO6

See [flop solving](flop.md) for three-card boards and [turn solving](turn.md)
for four-card boards. All streets use the same range syntax. The examples below start on the river.

Run these from the repository root. The built-in example gives OOP queens
against equally weighted aces and jacks on `2c2d6h8sTc`. Each game has the
same bluff-catching problem and an OOP value of 25 chips from a 100-chip pot.

```sh
bazel run //poker:river -- --game=plo4 --summary
bazel run //poker:river -- --game=plo5 --algorithm=dcfr --summary
bazel run //poker:river -- --game=plo6 --algorithm=dcfr --summary
```

## Build a range

Start with a rank pattern and add filters with `&`. A comma combines
alternatives. Quote the whole range in the shell. The syntax is local to
this solver. Choose the game with `--game=plo4`, `plo5` or `plo6`. Without it
`//poker:river` solves NLH.

| Expression | Hands selected |
| --- | --- |
| `AA` | At least two aces, with any other cards |
| `AA&!AAA` | Exactly two aces |
| `suited-ace` | At least one ace with another hole card of its suit |
| `AA&suited-ace` | Aces with at least one suited ace |
| `QQ+&side<=8` | Remove two cards of the highest paired rank, queens or higher. All remaining ranks must be eight or lower. Side pairs are allowed. |
| `AKQJ` | At least one of each listed rank in any order. Extra cards in PLO5 and PLO6 are unrestricted. |
| `rundown&ds` | Every hole card belongs to one gapless run of distinct ranks, with exactly two suits appearing at least twice each |
| `JT98&ds` | A specific four-rank core with double-suitedness evaluated across the entire hand |
| `rundown&suits=2211` | PLO6 rundown with two cards in each of two suits plus two singletons |
| `AA&ds,KK&ss:0.4` | Full weight for double-suited aces and 40% for single-suited kings |
| `AsAhKcKd:0.75` | One exact PLO4 combo at 75% weight |
| `all` | Every combo available on this board |

`!` negates one filter. A rundown can use the ace high or low, so A234
and AKQJ qualify in PLO4 and KA23 does not.

Weights are relative starting reaches in (0, 1], defaulting to 1. A combo
matching several alternatives receives the highest matching weight once.
For example, `AA:0.3,AA&ds` gives double-suited aces weight 1 and the
remaining aces weight 0.3. Repeating the same exact combo is an input error.
Use `@path` for a file of comma-separated or newline-separated alternatives.

Count combos before training, especially in PLO6. This applies board removal
and reports the **unweighted** fraction of available hands. It skips ranking,
opponent filtering and CFR allocations.

```sh
bazel run //poker:river -- --game=plo6 --count 2c2d6h8sTc 'AA&suited-ace'
bazel run //poker:river -- --game=plo6 --count 2c2d6h8sTc 'rundown&suits=2211'
```

### Suit counts

These filters apply to the hole cards alone. Combine them with rank
patterns or with each other using `&`.

| Filter | Meaning |
| --- | --- |
| `rainbow` | Every card has a different suit. Only possible in PLO4. |
| `ss` or `single-suited` | Exactly one suit appears at least twice. Includes PLO4 shapes 211, 31 and 4. |
| `ds` or `double-suited` | Exactly two suits appear at least twice. Includes PLO6 shapes 42, 33, 321 and 2211. |
| `ts` or `triple-suited` | Three suits appear at least twice, giving 222 in PLO6. |
| `max-suit=3` | The largest suit contains exactly three cards. In PLO5 this covers 311 and 32. |
| `monotone` | All cards have the same suit. |
| `suits=211` | Exactly one pair of suited cards and two different singleton suits. |

Write exact suit counts in descending order after `suits=`. They must
sum to the number of hole cards. For example, `ss&max-suit=2` selects
the 211 shape in PLO4 and 2111 in PLO5.

### Which cards share a suit?

Read positions from highest rank to lowest, always ace high. The two
filters `top2=same` and `top2=different` split any range into disjoint
groups. With a pair at the top, the two cards always have different suits.
If several cards tie for second, `top2=same` matches if any of them shares
the highest card's suit. For example, `AsKhKsQd` qualifies via the spade king.

Use `pattern=` to specify more positions. Supply one character per hole
card. Equal letters share a suit, different letters require different suits,
and `?` leaves a position unrestricted. Letters `a` through `d` can stand
for any suits. Cards of equal rank may be arranged in any order that
satisfies the pattern. Each combo counts once.

| Expression | Example match | What shares a suit |
| --- | --- | --- |
| `AKQJ&ds&top2=same` | `AsKsQhJh` | AK and QJ |
| `AKQJ&ds&top2=different` | `AsKhQsJh` or `AsKhQhJs` | AQ and KJ, or AJ and KQ |
| `AKQJ&pattern=abab` | `AsKhQsJh` | AQ and KJ only |
| `AKQJ&pattern=a?a?` | `AsKhQsJd` | AQ, with no constraint on K or J |
| `rundown&pattern=ababc` | `KsQhJsTh9d` | First with third, second with fourth, fifth in a third suit |
| `pattern=abcabc` | `AsKhQdJsTh9d` | First with fourth, second with fifth, third with sixth |

For tied ranks, `pattern=ab??` asks whether **some** ordering has two
different suits at the top. Use `top2=different` to exclude every hand
that can make a suited top two.

## Solve a spot

Positional arguments are `BOARD OOP IP POT STACK BETS ITERATIONS [IP_RAISES]`.
The PLO4 example pits double-suited aces against double-suited rundowns.

```sh
bazel run //poker:river -- --game=plo4 2c2d6h8sTc 'AA&ds' 'rundown&ds' 100 400 standard 5000 \
    --algorithm=dcfr --target=0.001 --summary
```

This PLO6 example uses weighted exact combos. OOP holding the king and
queen of clubs blocks both flushes in the IP range. Only the last IP hand
is possible against that combo.

```sh
bazel run //poker:river -- --game=plo6 AcKd8c7h2c \
    'KcQcQsJd9d5s,AhAdTs9s6h4d,KcJsTd9d6s5s:0.5' \
    'KcJcAsQd9h4s,QcTcKhKs6d4h,AsQhJhTh9h3d' \
    100 400 standard 5000 --algorithm=dcfr --target=0.001 --progress
```

The solver removes hands with no compatible opponents. Each legal deal starts
with the product of the two hand weights. The sum of those products normalises
EV. Omit `--summary` to see the average policy for each hand at each decision.
See the [shared solver options](README.md#solve-to-an-exploitability-target)
for CFR+, CFR, DCFR, averaging and stopping criteria.

## Betting tree

This section covers the river. On the [flop](flop.md) and [turn](turn.md#turn), both seats
can use the full raise menu throughout the betting round.

Both players can check or open for 1/4, 1/3, 1/2, 2/3, 3/4 or the full pot.
The solver rounds to whole chips, caps at the effective stack and merges
duplicates. A custom list such as `25,50,100` specifies chip amounts.
Custom openings above pot or stack are rejected.

Facing an OOP lead, IP can raise to 2x, 2.5x, 3x, 4x or the legal maximum.
Supply `click,3x,max` to change the menu, or `max` for the maximum alone.
The maximum is always included. Check-raises and subsequent reraises use
only that maximum. The 95% all-in merge applies only when a jam is legal.
Exploitability measures the configured tree.

For a starting pot P and an opponent's total river contribution B, calling
makes the pot P + 2B. A pot-sized raise brings your total contribution to
`min(stack, P + 3B)`. With P = 100 and stack = 1000 the sequence can be
50 → 250 → 850 → 1000. This calculation lives in `plo::pot_raise_to`.

## Implementation and scale

* [omaha_range.cpp](omaha_range.cpp) expands a range expression into weighted
  hole-card combinations. For `rundown&ss` in PLO6, it starts with nine
  possible rank sequences, including the ace-low run. It skips card choices
  that cannot complete one of those sequences, excludes board cards and
  checks suitedness on the completed hands. Exact lists bypass enumeration.
  A suit-only alternative such as `ds` still requires a full scan.
  The solver keeps the filtered hands from the memory check for training.
  For `all` it computes the count directly and delays expansion until the
  estimated memory fits the budget.
* [omaha_cards.cpp](omaha_cards.cpp) caches the best of ten board triples for each pair
  of hole cards. A PLO6 hand needs 15 pair lookups. The evaluator follows
  the [two-hole-card and three-board-card rule](https://www.pokerstars.com/poker/learn/news/pot-limit-6-card-omaha-now-running-on-pokerstars/).
  For flop starts the [flop rank cache](flop.md#how-the-flop-rank-cache-works)
  shares work across boards. The same cache powers the standalone
  [exact equity tool](flop.md#exact-equity-without-betting).
* [omaha.cpp](omaha.cpp) accumulates opponent reach by hole-card subset.
  To find compatible mass, start with total reach, subtract the single-card
  masses, add back pairs, subtract triples and continue through the full
  hand. Two shared cards give a multiplier of 1 − 2 + 1 = 0. Two sorted
  sweeps count wins and losses, with ties excluded from both. During setup,
  a temporary hash table assigns integer IDs to subsets. Its nodes share
  an arena released after construction. Training uses the precomputed IDs
  to update a flat array of reach weights for each worker.
  `add_opponent_hand` counts one opponent hand in the current sweep.
  `compatible_weight` then queries the table for a specific hand of ours.
  Neither function divides by the remaining weight. If an opponent combo
  with reach 0.25 shares both As and Ks with us, it contributes
  0.25 − 0.25 − 0.25 + 0.25 = 0 to our compatible weight.
* [betting_tree.cpp](betting_tree.cpp) builds the betting tree.
  [solver.cpp](solver.cpp) shares SIMD policy
  normalisation, CFR updates and best-response traversal with NLH.
  In C++, set `Spot::game` and pass the same game to `standard_bets`.

| Game | Hands on a fixed board | Nonempty subsets per hand |
| --- | ---: | ---: |
| PLO4 | 178,365 | 15 |
| PLO5 | 1,533,939 | 31 |
| PLO6 | 10,737,573 | 63 |

For K hole cards, a showdown after sorting costs O(2^K × (N + M)) for
ranges of size N and M. The solver stores dense strategy and regret rows
per decision. Broad PLO5 and PLO6 ranges can require many GiB. Before
allocating these rows, it checks an estimated budget of 2048 MiB. This is
an estimate of process memory. Use [`--estimate`](flop.md#estimate-memory-before-training)
to see the breakdown or adjust the budget with `--memory-mib=N`.
Narrow the ranges or reduce the action menu to save memory. `--summary`
also skips the output tables.

## CPU options and verification

See [profiling and benchmarks](benchmark/README.md#first-plo-profile) for
a walkthrough. For a single timed solve, run

```sh
bazel run //poker:river -- --game=plo6 AcKc8c7c2c 'rundown&ss' 'rundown&ts' \
    100 400 standard 40 --algorithm=dcfr --threads=4 --isomorphism --stats --summary
```

* `--threads=N` includes the caller and defaults to one. River-only workers
  handle different root actions, so the standard river tree uses at most
  seven. [Turn solves](turn.md#parallel-traversal) also split large branches
  below the root. Each worker has private reach and blocker buffers. The
  solver combines results in action order before updating the next player.
* Only subsets present in both ranges need blocker slots. `--stats` prints
  this count, the number of hands and representatives by seat, actual
  threads and elapsed training loop seconds to stderr.
* `--isomorphism` canonicalises the board and both weighted ranges.
  `--stats` prints the canonical board. Within a spot, the solver shares
  policies and regrets across hands related by a suit permutation
  preserving the board and both ranges, including weights.
  At terminals the solver restores individual opponent reaches to account
  for partial blocking. Output still lists every combo. The memory estimate
  uses the original hand counts before grouping.
* `--sparse` compares masks directly when at most four opponent combos have
  nonzero reach. The rest of the solver still uses dense vectors. Exactly
  zero is the only skipped weight. This changes the order of floating-point
  additions and can change later CFR updates. The default uses dense sweeps.
* Training uses double precision by default. On both streets, `--fp32`
  (`SolveConfig::fp32`) uses floats for regret matching, reaches, blocker
  sums, chance weighting and updates. This halves the two persistent
  training arrays from 16 to 8 bytes per action and hand. The tree, cards
  and indices still take space, and evaluation needs its own scratch buffers.
* The solver normalizes the accumulated strategy in double precision for
  export, EV and best responses in both modes. `--full-precision` prints 17
  significant digits so a separate program can replay the strategy. Rounding
  in training can change regret signs and later decisions. Compare
  exploitability at your target accuracy when choosing a precision.

### Suit isomorphism across river spots

The 24 ways to rename suits generate an **orbit** of equivalent spots.
The solver picks the smallest board bit mask, breaking ties by comparing
the sorted (hand mask, weight) pairs for OOP and then IP. The **stabiliser**
consists of the permutations that leave the spot unchanged. On five clubs
with suit-symmetric ranges, all six ways to permute the other three suits
belong to the stabiliser.

In C++, use one batch to train equivalent PLO spots once.

```cpp
river::Spot first{"AcKd8c7h2c", {"rundown&ss", "rundown&ts"}, 100, 400, {100}};
first.game = river::Game::PLO6;
auto second = first;
second.board = "AdKc8d7s2d";

river::SolveConfig config;
config.suit_isomorphism = true;
config.max_iterations = 40;
auto results = river::solve_batch(std::array{first, second}, config);
// results[1].stats.reused is true. Each table uses its input's suits.
```

The game, canonical board, both weighted ranges, pot, stack, opening bets
and raise menu must match. Each batch shares a single solve configuration.
Progress callbacks run only during actual training. Keys and results are
held in memory for the batch, and the memory estimate applies per solve.
Separate CLI runs do independent work. This river solver treats the board
as a set and relies on the input weights to capture earlier street actions.

### Independent strategy replay

```sh
bazel test //poker:omaha_verify --test_output=all
bazel test //poker:omaha_verify --test_arg=--threads=4 --test_arg=--isomorphism --test_arg=--sparse --test_output=all
```

[verify.py](verification/verify.py) uses the Python 3.10+ standard library.
It runs small weighted games through the CLI, checks the menus and
probabilities and independently enumerates all disjoint deals. For each deal
it tries all hole-card pairs and board triples. It computes chip payoffs from
the action history, weighting legal deals by the product of starting reaches.

For a best response, the verifier fixes the responding hand and propagates
the opponent's action probabilities. It sums over hidden opponent hands
**before** maximising over actions. The mean gain of the two best responses
is exploitability. Both EVs and exploitability must agree with the solver
within 1e-8 chips. This checks the exported strategies and their evaluation.
It does not require convergence or check every training update.

## GoogleTest

```sh
bazel test //... --test_output=errors
bazel test //poker:omaha_test --test_filter='OmahaRanges.*' --test_output=all
bazel test //poker:omaha_test --test_filter='Variants/Omaha.BlockersMatchEnumeration/PLO6' --test_output=all
```

The parameterised tests check hand ranking, blocker sweeps against direct
enumeration, and a known equilibrium in all three games. On AVX2 hosts,
add `--config=avx2` to exercise the shared vectorised solver.
