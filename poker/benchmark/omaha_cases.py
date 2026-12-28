"""Shared single-board workloads for CPU profiling and wall-clock comparisons."""

CASES = {
    "plo4": ("plo4", "AcKd8c7h2c", "rundown&ss", "AA&ds"),
    "plo5": ("plo5", "AcKd8c7h2c", "rundown&ds", "rundown&ss"),
    "plo6": ("plo6", "AcKd8c7h2c", "rundown&ss", "rundown&ts"),
    "flop4": ("plo4", "AcKc8c", "AKQJ&ds", "QJT9&ds"),
    "flop4-standard": ("plo4", "AcKc8c", "AKQJ&ds", "QJT9&ds"),
    "flop5": ("plo5", "AcKc8c", "AKQJ9&ds", "QJT98&ds"),
    "flop6": ("plo6", "AcKc8c", "AKQJ95&ts", "QJT986&ts"),
    "turn4-wide": ("plo4", "AcKd8c7h", "AKQJ&ds,AKQT&ds,AKJT&ds,AQJT&ds",
                   "QJT9&ds,JT98&ds,T987&ds,9876&ds"),
    "turn4": ("plo4", "AcKc8c7c", "AKQJ&ds", "QJT9&ds"),
    "turn4-full": ("plo4", "AcKc8c7c", "AKQJ&ds", "QJT9&ds"),
    "turn4-full-mixed": ("plo4", "AcKd8c7h", "AKQJ&ds", "QJT9&ds"),
    "turn5": ("plo5", "AcKc8c7c", "AKQJ9&ds", "QJT98&ds"),
    "turn6": ("plo6", "AcKc8c7c", "AKQJ95&ts", "QJT986&ts"),
    "symmetric": ("plo6", "AcKc8c7c2c", "rundown&ss", "rundown&ts"),
}


def arguments(case, iterations):
    game, board, oop, ip = CASES[case]
    if case.startswith("flop"):
        sizes = "standard" if case == "flop4-standard" else "pot"
        opening = "standard" if sizes == "standard" else "100"
        return [f"--game={game}", board, oop, ip, "100", "100", opening, str(iterations),
                f"--turn-bets={sizes}", f"--river-bets={sizes}", "--algorithm=dcfr", "--summary"]
    if case in ("turn4", "turn5", "turn6"):
        return [f"--game={game}", board, oop, ip, "100", "400", "100", str(iterations),
                "max", "--algorithm=dcfr", "--summary"]
    return [f"--game={game}", board, oop, ip, "100", "400", "standard",
            str(iterations), "--algorithm=dcfr", "--summary"]
