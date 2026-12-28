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

## The default example

On 2c 4d 6h 8s Tc, OOP always has QsQh. IP has AsAh or JsJh with equal
weight. The pot and remaining stack are both 100 chips. OOP checks almost
always. After a check, IP shoves aces for value and sometimes bluffs jacks.

* A bluff risks 100 to win 100. To make IP indifferent between bluffing
  and checking jacks, OOP must call half the time.
* OOP calls 100 to contest a final pot of 300. To make that call break even,
  one third of IP's bets must be bluffs. With one combo of aces always
  betting, IP needs half a combo of bluffs, so jacks bets half the time.

Try halving the weight of aces. Jacks should now bluff about 25% of the time.

```sh
bazel run //nlh:river -- 2c4d6h8sTc QsQh AsAh:0.5,JsJh 100 100 100 10000
```

## Your own spot

Bazel passes everything after `--` to the program in this order.

```text
BOARD OOP_RANGE IP_RANGE POT EFFECTIVE_STACK BET_SIZES ITERATIONS
```

```sh
bazel run //nlh:river -- 2c4d6h8sTc QsQh,9c9d AsAh,JsJh:0.8 100 200 50,100,200 5000
```

Amounts are positive integer chips. OOP acts first. Either player can
open for any listed size up to the stack. Include the stack to allow an
opening shove. Facing a bet, a player may fold, call or raise all-in if
chips remain. Facing a shove, only fold and call are available. No rake.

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
IP plays the following strategy.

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
