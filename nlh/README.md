# Heads-up NLH river solver

Run these from the repository root. Bazel builds the executable before running it.

```sh
bazel run //nlh:river
bazel test //nlh:all
```

In `//nlh:river`, `//nlh` selects the directory containing `BUILD.bazel` and
`river` selects the executable defined there. The executable and tests both
depend on the `solver` library. The package uses the repo's C++23 settings
and shared compiler flags. To compile without running, use `bazel build //nlh:river`.

## Default bet sizes

The default example uses a 100-chip pot and a 400-chip effective stack.
Both players can check or open for any of these amounts.

| Fraction of pot | ¼ | ⅓ | ½ | ⅔ | ¾ | 1 | 1¼ | 1½ | 2 | 3 | Jam |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chips | 25 | 33 | 50 | 67 | 75 | 100 | 125 | 150 | 200 | 300 | 400 |

Use `standard` in the bet sizes argument to scale this menu to any pot and
stack. The solver rounds to the nearest chip (half up), skips zero and
duplicate amounts, and includes the effective stack exactly once. The jam
appears as `bet-400` in this example. The default ranges are QsQh against AsAh and JsJh on 2c4d6h8sTc.

```sh
bazel run //nlh:river -- 2c4d6h8sTc QsQh AsAh,JsJh 100 400 standard 100000
```

## All-in threshold

After rounding, any opening bet (including a custom chip amount) or raise-to
total at least 95% of the effective stack becomes a single all-in action.
For example, with 101 behind, 95 stays separate and 96 through 101 merge.
Change `ALL_IN_THRESHOLD_PERCENT` in `solver.hpp` to tune the cutoff.
Set it to 100 to keep all distinct legal sizes.

## IP raises

Facing an OOP lead, IP can fold, call, click back, raise to 2.5x, 3x or
4x the lead, or jam. The optional last argument replaces the non-all-in
sizes. Use `jam` alone to omit them. Jam is always available with chips behind.

| Input | Meaning | Total facing 50 |
| --- | --- | ---: |
| `click` or `2x` | Minimum raise | 100 |
| `+1.5x` or `2.5x` | Add 1.5 times the bet | 125 |
| `+2x` or `3x` | Add twice the bet | 150 |
| `+3x` or `4x` | Add three times the bet | 200 |
| `jam` | Effective stack | 400 |

A bare `1.5x` is below the minimum raise to an opening bet. Use `jam` for
a short all-in. Targets are rounded to the nearest chip (half up), capped
at the effective stack and deduplicated. Output such as `raise-to-125`
shows the total river contribution. OOP can check-raise or reraise all-in
only. A player facing a jam can fold or call.

## Your own spot

Bazel passes everything after `--` to the program in this order.

```text
BOARD OOP_RANGE IP_RANGE POT EFFECTIVE_STACK BET_SIZES ITERATIONS [IP_RAISES]
```

```sh
bazel run //nlh:river -- 2c4d6h8sTc QsQh,9c9d AsAh,JsJh:0.8 100 400 50,100,200 5000 click,+1.5x,3x,4x,jam
```

Amounts are positive integer chips. OOP acts first. Either player can
open for any listed size up to the stack. Include the stack or a size at the
all-in threshold to allow an opening shove when listing chip amounts. No rake.

## Range format

Each player supplies `all` or a comma-separated list of exact two-card
combos without spaces. Use ranks `23456789TJQKA` and suits `cdhs`.

| Input | Meaning |
| --- | --- |
| `QsQh` | Exactly the queen of spades and queen of hearts |
| `AsAh,JsJh:0.5` | Aces have twice the starting weight of jacks |
| `all` | All 1,081 combos that avoid the five board cards, with equal weights |

Weights default to 1 and must be greater than 0 and at most 1. Omit zero-weight
combos. Avoid board cards and duplicate combos, including reversed ones such
as `AsAh,AhAs`. Shorthand like `QQ` or `AKs` isn't supported.

### How reach changes

Supply the combos and relative weights that reached this river via the earlier
betting line. Each legal deal has weight OOP weight times IP weight. The
solver excludes overlapping cards and normalizes over legal deals.

At a given history each player has one reach weight per combo. When that
player acts, multiply each combo's weight by its probability of taking the
chosen action. For example, after OOP checks in the default spot, suppose
IP plays the following strategy using one bet size.

| IP combo | Starting weight | Bet frequency | Weight after bet | Weight after check |
| --- | ---: | ---: | ---: | ---: |
| `JsJh` | 1 | 0.5 | 0.5 | 0.5 |
| `AsAh` | 1 | 1 | 1 | 0 |

OOP holds `QsQh`, so both combos are possible. Given a bet, the probability
of jacks is 0.5 / (0.5 + 1) = 1/3. CFR keeps the unnormalized weights so
it retains how often each combo took that branch.

### How showdown stays linear

On `2c4d6h8sTc`, consider our sorted range `9s9h,QsQh,KsKh` against
`7s7h,Qs8d,JsJh,AsAh`, all with weight 1. Scan from weakest to strongest,
adding newly beaten opponent combos to a running total.

| Our combo | Newly beaten by rank | Running total | Blocked weight | Win weight |
| --- | --- | ---: | ---: | ---: |
| `9s9h` | `7s7h`, `Qs8d` | 2 | 0 | 2 |
| `QsQh` | `JsJh` | 3 | 1 | 2 |
| `KsKh` | None | 3 | 0 | 3 |

The running total keeps `Qs8d` even when we hold `QsQh`. A separate total
for each card lets us subtract combos containing either hole card just for
the current lookup. A combo containing both cards would tie, so it never
enters the strictly weaker or stronger totals.

The opponent cursor advances at most once per opponent combo in each pass.
A reverse pass counts losses. After the initial sort, each showdown costs
O(N + M) for ranges of sizes N and M, compared with O(N × M) for checking
every pair. This bound applies to one showdown evaluation.

## Reading the code and output

* `card.hpp` defines the integer encoding. `parse_card("Ah")` gives 50,
  `card_name(50)` gives "Ah", `rank_of(50)` gives 14 and `suit_of(50)` gives 2.
  These small functions live in the header-only Bazel target `//nlh:card`.
* `solver.hpp` defines the inputs and outputs. A `Hand` contains two card IDs,
  a showdown rank and a starting weight. A `Strategy` groups all hands at
  one public decision. Picking one hand gives the equivalent of one Kuhn
  information set. For example, at `root/check/bet-100`, OOP checked and IP
  bet 100. With actions fold and call, `probabilities[1][0]` is the first
  hand's call frequency.
* `cards.cpp` ranks each combo once by checking all 21 five-card subsets.
* `solver.cpp` builds the tree and alternates regret-matching+ updates.
  Each traversal handles a vector of hands. At showdown, two passes over
  sorted hands count weaker and stronger opponent hands, subtracting blocked
  cards. Ties have zero value relative to half the starting pot.
* Reported strategies are averages weighted by each player's own reach.
  EV includes the share of the starting pot and deducts river contributions.
  Exploitability is the mean of both players' gains from switching to a best
  response against the other's average strategy, in chips. It measures only
  the configured tree. Decisions rarely reached can have noisy frequencies
  even when overall exploitability is low.
