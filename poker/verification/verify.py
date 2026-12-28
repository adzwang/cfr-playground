"""Replay small weighted Omaha games with exhaustive deals and independent best responses."""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations, permutations
import math
import re
import subprocess

POT = 100
STACK = 400
TOLERANCE = 1e-8


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def cards(text):
    return tuple(text[i:i + 2] for i in range(0, len(text), 2))


def five(hand):
    ranks = Counter("23456789TJQKA".index(card[0]) + 2 for card in hand)
    flush = len({card[1] for card in hand}) == 1

    if len(ranks) == 5:
        if max(ranks) - min(ranks) == 4:
            return (8 if flush else 4, max(ranks))
        if set(ranks) == {2, 3, 4, 5, 14}:
            return (8 if flush else 4, 5)

    groups = sorted(((n, rank) for rank, n in ranks.items()), reverse=True)
    categories = {(4, 1): 7, (3, 2): 6, (3, 1, 1): 3, (2, 2, 1): 2,
                  (2, 1, 1, 1): 1, (1, 1, 1, 1, 1): 0}

    category = 5 if flush else categories[tuple(n for n, _ in groups)]
    return (category, *(rank for _, rank in groups))


@cache
def score(hand, board):
    return max(five(pair + triple)
               for pair in combinations(cards(hand), 2)
               for triple in combinations(cards(board), 3))


def actions(actor, paid):
    # The fixtures use pot 100, stack 400, standard openings and IP raises.
    if paid == (0, 0):
        return ["check", "bet-25", "bet-33", "bet-50", "bet-67", "bet-75", "bet-100"]

    bet = max(paid)
    targets = set()
    if bet < STACK:
        call = bet - paid[actor]
        pot_after_call = POT + sum(paid) + call
        maximum = min(STACK, bet + pot_after_call)
        targets.add(maximum)

        if actor == 1 and not paid[actor]:
            for multiple in (2, 2.5, 3, 4):
                target = math.floor(bet * multiple + 0.5)
                if target < maximum and (maximum < STACK or target < 0.95 * STACK):
                    targets.add(target)

    return ["fold", "call"] + [f"raise-to-{t}" for t in sorted(targets)]


def read_output(text):
    header, *blocks = text.strip().split("\n\n")
    reported = tuple(map(float, re.findall(r"(?:EV |exploitability )([^ ]+)", header)))
    policy = {}

    for block in blocks:
        history, *rows = block.splitlines()
        path, seat = history.split()
        require(path not in policy and seat in ("OOP", "IP"), history)
        node = {}

        for row in rows:
            hand, *items = row.split()
            probs = dict(zip(items[::2], map(float, items[1::2])))
            require(hand not in node and len(items) == 2 * len(probs), row)
            require(min(probs.values()) >= 0 and abs(sum(probs.values()) - 1) < 1e-12, row)
            node[hand] = probs

        policy[path] = (int(seat == "IP"), node)

    return policy, reported


def replay(board, weights, policy):
    deals = [(a, b, x * y) for a, x in weights[0].items() for b, y in weights[1].items()
             if set(cards(a)).isdisjoint(cards(b))]
    mass = sum(w for _, _, w in deals)
    active = [{deal[p] for deal in deals} for p in (0, 1)]
    visited = set()

    def evaluate(hero, hand):
        # Reach includes both starting weights and only the opponent's play.
        reach = {deal[1 - hero]: deal[2] / mass for deal in deals if deal[hero] == hand}
        share = {}
        for other in reach:
            a, b = score(hand, board), score(other, board)
            share[other] = 1 if a > b else 0 if a < b else 0.5

        def walk(path, actor, paid, reach):
            seat, node = policy[path]
            menu = actions(actor, paid)
            if path not in visited:
                require(seat == actor and node.keys() == active[actor], path)
                require(all(list(row) == menu for row in node.values()), path)
                visited.add(path)

            average = 0
            responses = []

            for action in menu:
                branch = reach
                if actor != hero:
                    branch = {h: w * node[h][action] for h, w in reach.items()}

                if action == "fold":
                    payoff = -paid[hero] if actor == hero else POT + paid[actor]
                    value = best = payoff * sum(branch.values())
                elif action == "call" or (path == "root/check" and action == "check"):
                    stake = max(paid)
                    value = best = sum(w * (share[h] * (POT + 2 * stake) - stake)
                                       for h, w in branch.items())
                else:
                    chips = list(paid)
                    if action != "check":
                        chips[actor] = int(action.split("-")[-1])
                    value, best = walk(path + "/" + action, 1 - actor, tuple(chips), branch)

                average += value * node[hand][action] if actor == hero else value
                responses.append(best)

            # Each action already sums over all hidden opponent hands.
            return average, max(responses) if actor == hero else sum(responses)

        return walk("root", 0, (0, 0), reach)

    ev, gains = [], []
    for hero in (0, 1):
        results = [evaluate(hero, h) for h in sorted(active[hero])]
        ev.append(sum(v for v, _ in results))
        gains.append(sum(best - v for v, best in results))

    require(visited == policy.keys(), "Unexpected decision in output")
    require(abs(sum(ev) - POT) < TOLERANCE and min(gains) >= -TOLERANCE, (ev, gains))
    return (*ev, sum(gains) / 2)


def check(binary, k, board, weights, iterations, algorithm, flags):
    ranges = [",".join(f"{hand}:{weight}" for hand, weight in side.items()) for side in weights]
    command = [binary, f"--game=plo{k}", board, *ranges, str(POT), str(STACK), "standard",
               str(iterations), f"--algorithm={algorithm}", "--full-precision", *flags]
    policy, reported = read_output(subprocess.check_output(command, text=True))
    expected = replay(board, weights, policy)
    error = max(abs(x - y) for x, y in zip(expected, reported, strict=True))
    require(error < TOLERANCE, (command, expected, reported))
    print(f"PLO{k} {board} {algorithm} {iterations:4}  OOP {expected[0]:.8f}  "
          f"exploitability {expected[2]:.8f}  max error {error:.2g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    fixtures = [
        {"KcQcQsJd9d5s": 1, "AhAdTs9s6h4d": 1, "KcJsTd9d6s5s": 0.5,
         "7c6c8h8d4c9s": 0.7, "AdKhQdJc7s3s": 1},
        {"KcJcAsQd9h4s": 1, "QcTcKhKs6d4h": 1, "AsQhJhTh9h3d": 1,
         "AsKsTs8s3c5c": 0.7, "7c6c8h8d4c9s": 1, "AdAhQdJs5d4c": 0.3},
    ]

    for k in (4, 5, 6):
        weights = [{h[:2 * k]: w for h, w in side.items()} for side in fixtures]
        for n, algo in [(1, "cfr"), (20, "cfr+"), (250, "dcfr")]:
            check(args.binary, k, "AcKd8c7h2c", weights, n, algo, args.flags)

        # Close both ranges under all six permutations of the three absent suits.
        symmetric = []
        for side in ({"QcJcAsKh9d5s": 1, "AhAdTs9s6h4d": 0.25},
                     {"QcTcKhKs6d4h": 1, "AsQhJhTh9h3d": 0.7}):
            orbit = {}
            for hand, weight in side.items():
                for suits in permutations("dhs"):
                    name = hand[:2 * k].translate(str.maketrans("dhs", "".join(suits)))
                    orbit["".join(sorted(cards(name)))] = weight
            symmetric.append(orbit)

        check(args.binary, k, "AcKc8c7c2c", symmetric, 35, "dcfr", args.flags)


if __name__ == "__main__":
    main()
