"""Shared single-board workloads for CPU profiling and wall-clock comparisons."""

CASES = {
    "plo4": ("plo4", "AcKd8c7h2c", "rundown&ss", "AA&ds"),
    "plo5": ("plo5", "AcKd8c7h2c", "rundown&ds", "rundown&ss"),
    "plo6": ("plo6", "AcKd8c7h2c", "rundown&ss", "rundown&ts"),
    "flop4": ("plo4", "AcKc8c", "AKQJ&ds", "QJT9&ds"),
    "flop4-standard": ("plo4", "AcKc8c", "AKQJ&ds", "QJT9&ds"),
    "flop5": ("plo5", "AcKc8c", "AKQJ9&ds", "QJT98&ds"),
    "flop6-small": ("plo6", "Qc7s8c",
                    "AsKsAd5d4cKc,AcKdJhTs4s3s:0.25,5s8s9dAdAhTc:0.5",
                    "QdJsTc9h8s6d,QhJcTs9c8h6h:0.4,AcKdQsQh4d3c"),
    "flop6": ("plo6", "AcKc8c", "AKQJ95&ts", "QJT986&ts"),
    "turn4-wide": ("plo4", "AcKd8c7h", "AKQJ&ds,AKQT&ds,AKJT&ds,AQJT&ds",
                   "QJT9&ds,JT98&ds,T987&ds,9876&ds"),
    "turn4": ("plo4", "AcKc8c7c", "AKQJ&ds", "QJT9&ds"),
    "turn4-full": ("plo4", "AcKc8c7c", "AKQJ&ds", "QJT9&ds"),
    "turn4-full-mixed": ("plo4", "AcKd8c7h", "AKQJ&ds", "QJT9&ds"),
    "turn5": ("plo5", "AcKc8c7c", "AKQJ9&ds", "QJT98&ds"),
    "turn6": ("plo6", "AcKc8c7c", "AKQJ95&ts", "QJT986&ts"),
    "turn5-packed": ("plo5", "AcKd8c7h", "AKQJ9,AKQT9,AKJT9", "AKQJ9,AKQT9,AKJT9"),
    "turn6-ties": ("plo6", "AcKd8c7h", "AKQJ95&ds", "AKQJ95&ds"),
    "turn4-deep": ("plo4", "AcKd8c7h", "AKQJ,AKQT,AKJT,AQJT", "QJT9,JT98,T987,9876"),
    "turn5-deep": ("plo5", "AcKd8c7h", "AKQJ9&ds,AKQT9&ds,AKJT9&ds",
                   "QJT98&ds,JT987&ds,T9876&ds"),
    "turn6-deep": ("plo6", "AcKd8c7h", "AKQJ95&ts,AKQT95&ts,AKJT95&ts",
                   "QJT986&ts,JT9875&ts,T98764&ts"),
    "turn6-weighted-deep": ("plo6", "AcKd8c7h", "AKQJ95&ts:0.25,AKQT95&ts,AKJT95&ts:0.5",
                            "QJT986&ts,JT9875&ts:0.75,T98764&ts:0.1"),
    "turn4-weighted-deep": ("plo4", "AcKd8c7h", "rundown&ss,AA&ds,KK&ds,AQJT:0.5",
                            "rundown&ss,QQ&ds,JJ&ds,JT98,T987,AKQJ&ss"),
    "symmetric": ("plo6", "AcKc8c7c2c", "rundown&ss", "rundown&ts"),
}

# Keep ranges fixed across betting menus so their costs can be compared.
CASES["turn4-deep-sizes"] = CASES["turn4-deep"]
CASES["turn4-deep-raises"] = CASES["turn4-wide"]


# Same widths, different numbers of shared blocker subsets.
game, board, oop, ip = CASES["turn6-deep"]
CASES["turn6-overlap-deep"] = (game, board, oop, oop)
CASES["turn6-apart-deep"] = (game, board, oop, "876432&ts,876532&ts,876542&ts")
CASES["turn6-monotone-deep"] = (game, "AcKc8c7c", oop, ip)


def arguments(case, iterations):
    game, board, oop, ip = CASES[case]
    # Standard depth comparisons add a raise to 3x at SPR 8.
    # The full-menu stress tests keep all the solver's default raises.
    if case.endswith("-deep"):
        return [f"--game={game}", board, oop, ip, "100", "800", "50,100", str(iterations),
                "click,3x,max", "--algorithm=dcfr", "--summary"]
    if case == "turn4-deep-sizes":
        return [f"--game={game}", board, oop, ip, "100", "800", "standard", str(iterations),
                "click,3x,max", "--river-bets=50,100", "--algorithm=dcfr", "--summary"]
    if case == "turn4-deep-raises":
        return [f"--game={game}", board, oop, ip, "100", "600", "standard", str(iterations),
                "--algorithm=dcfr", "--summary"]
    if case in ("turn5-packed", "turn6-ties"):
        return [f"--game={game}", board, oop, ip, "100", "400", "50,100", str(iterations),
                "click,max", "--algorithm=dcfr", "--summary"]
    if case.startswith("flop"):
        sizes = "standard" if case == "flop4-standard" else "pot"
        opening = "standard" if sizes == "standard" else "100"
        return [f"--game={game}", board, oop, ip, "100", "100", opening, str(iterations),
                f"--turn-bets={sizes}", f"--river-bets={sizes}", "--algorithm=dcfr", "--summary"]
    if case in ("turn4", "turn5", "turn6"):
        return [f"--game={game}", board, oop, ip, "100", "400", "100", str(iterations),
                "click,max", "--algorithm=dcfr", "--summary"]
    if case == "turn4-wide":
        return [f"--game={game}", board, oop, ip, "100", "400", "standard", str(iterations),
                "click,max", "--algorithm=dcfr", "--summary"]
    return [f"--game={game}", board, oop, ip, "100", "400", "standard",
            str(iterations), "--algorithm=dcfr", "--summary"]
