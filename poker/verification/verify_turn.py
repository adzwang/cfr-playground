"""Independently replay both streets, including the public chance distribution."""

import argparse
from functools import cache
from itertools import product
import math
import subprocess

from verify import POT, STACK, TOLERANCE, cards, read_output, require, score


def replay(turn, weights, policy, k, *, standard=False):
    deck = sorted(set(map("".join, product("23456789TJQKA", "cdhs"))) - set(cards(turn)))
    deals = [(a, b, x * y) for a, x in weights[0].items() for b, y in weights[1].items()
             if set(cards(a)).isdisjoint(cards(b))]
    mass = sum(w for _, _, w in deals)
    visited = set()

    @cache
    def possible(seat, river):
        return {d[seat] for d in deals if river not in cards(d[0]) + cards(d[1])}

    def evaluate(hero, hand):
        initial = {d[1 - hero]: d[2] / mass for d in deals if d[hero] == hand}
        rivers = [card for card in deck if card not in cards(hand)]

        @cache
        def payout(other, river, invested):
            us = score(hand, turn + river)
            them = score(other, turn + river)
            if us == them:
                return POT / 2
            return POT + invested if us > them else -invested

        def close_round(path, reach, river, invested):
            if river:
                value = sum(w * payout(other, river, invested) for other, w in reach.items())
                return value, value

            # Split each legal joint deal over its own remaining deck. Hero
            # can react to the river, but cannot see the opponent's cards.
            ev = br = 0
            for card in rivers:
                branch = {h: w / (len(rivers) - k) for h, w in reach.items()
                          if card not in cards(h)}
                if not branch:
                    continue
                if invested == STACK:
                    value, best = close_round(path, branch, card, invested)
                else:
                    value, best = walk(path + "/river-" + card, branch, card, invested,
                                       0, (0, 0), False)
                ev += value
                br += best
            return ev, br

        def walk(path, reach, river, invested, actor, paid, checked):
            seat, node = policy[path]
            current = max(paid)
            pot = POT + 2 * invested + sum(paid)
            left = STACK - invested
            if current:
                menu = ["fold", "call"]
                if current < left:
                    call = current - paid[actor]
                    maximum = min(left, current + pot + call)
                    targets = {maximum}
                    if standard and (not river or (actor == 1 and not paid[actor])):
                        for extra in (call, (3 * current + 1) // 2, 2 * current, 3 * current):
                            total = current + extra
                            if total < maximum and (maximum < left or 100 * total < 95 * left):
                                targets.add(total)
                    menu.extend(f"raise-to-{t}" for t in sorted(targets))
            elif standard and not river:
                menu = ["check", "bet-25", "bet-33", "bet-50", "bet-67", "bet-75", "bet-100"]
            else:
                menu = ["check", f"bet-{min(left, pot)}"]

            if path not in visited:
                require(seat == actor and node.keys() == possible(actor, river), path)
                require(all(list(row) == menu for row in node.values()), path)
                visited.add(path)

            average = 0
            responses = []
            for action in menu:
                child = path + "/" + action
                branch = reach
                if actor != hero:
                    branch = {h: w * node[h][action] for h, w in reach.items()}

                if action == "fold":
                    lost = invested + paid[actor]
                    value = best = (-lost if actor == hero else POT + lost) * sum(branch.values())
                elif action == "call" or (action == "check" and checked):
                    value, best = close_round(child, branch, river, invested + current)
                else:
                    next_paid = list(paid)
                    if action != "check":
                        next_paid[actor] = int(action.split("-")[-1])
                    value, best = walk(child, branch, river, invested, 1 - actor,
                                       tuple(next_paid), action == "check")

                average += node[hand][action] * value if actor == hero else value
                responses.append(best)

            return average, max(responses) if actor == hero else sum(responses)

        return walk("root", initial, None, 0, 0, (0, 0), False)

    ev, gains = [], []
    for hero in (0, 1):
        results = [evaluate(hero, hand) for hand in sorted(possible(hero, None))]
        ev.append(sum(value for value, _ in results))
        gains.append(sum(best - value for value, best in results))

    require(visited == policy.keys(), "Unexpected turn or river decisions")
    require(abs(sum(ev) - POT) < TOLERANCE and min(gains) >= -TOLERANCE, (ev, gains))
    return (*ev, sum(gains) / 2)


def check(binary, k, board, weights, options, *, standard=False):
    ranges = [",".join(f"{h}:{w}" for h, w in side.items()) for side in weights]
    menu = ["standard", "2"] if standard else ["100", "15", "max"]
    command = [binary, f"--game=plo{k}", board, *ranges, str(POT), str(STACK),
               *menu, "--full-precision", *options]
    policy, reported = read_output(subprocess.check_output(command, text=True))
    expected = replay(board, weights, policy, k, standard=standard)
    error = max(abs(x - y) for x, y in zip(expected, reported, strict=True))
    require(math.isfinite(error) and error < TOLERANCE, (command, expected, reported))
    print(f"PLO{k} {board} {' '.join(options)} {len(policy)} nodes, max error {error:.2g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    args = parser.parse_args()
    check(args.binary, 4, "2c2d6h8s", [{"QsQh3c4c": 1}, {"AsAh3h4h": 1}],
          ["--threads=2"], standard=True)

    for k in (4, 5, 6):
        weights = [{h[:2 * k]: w for h, w in side.items()} for side in (
            {"KcQcQsJd9d5s": 1, "AhAdTs9s6h4d": 0.25, "7c6c8h8d4c9s": 0.7},
            {"KcJcAsQd9h4s": 0.4, "QcTcKhKs6d4h": 1, "AsQhJhTh9h3d": 1})]
        check(args.binary, k, "AcKd8c7h", weights, ["--algorithm=dcfr"])
        check(args.binary, k, "AcKd8c7h", weights, ["--algorithm=dcfr", "--fp32", "--threads=3"])
        check(args.binary, k, "AcKd8c7h", weights,
              ["--sample-rivers", "--seed=9", "--threads=2", "--sparse"])

        # Two absent suits, including a partial blocker between the orbits.
        symmetric = []
        for base in ("AsKsQsJs9c5d", "AsTs9s8s6d4c"):
            h = base[:2 * k]
            symmetric.append({h: 1, h.replace("s", "h"): 1})
        check(args.binary, k, "AcKc8d7d", symmetric, ["--isomorphism", "--threads=2"])

        # The three absent suits allow both public-card reduction and private
        # hand reduction within a representative river subtree.
        three_suits = []
        for base in ("AsKsQsJs9c5c", "AsTs9s8s6c4c"):
            three_suits.append({base[:2 * k].replace("s", suit): 1 for suit in "dhs"})
        check(args.binary, k, "AcKc8c7c", three_suits,
              ["--isomorphism", "--sample-rivers", "--seed=22"])
        check(args.binary, k, "AcKc8c7c", three_suits,
              ["--fp32", "--isomorphism", "--sample-rivers", "--seed=22", "--sparse"])


if __name__ == "__main__":
    main()
