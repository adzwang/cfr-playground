#!/usr/bin/env python3
"""Profile one fixed-iteration solve with GNU gprof on 64-bit Linux."""

import argparse
import collections
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import struct
import subprocess
import tempfile


def source_report(binary, histogram, sources):
    # glibc's little-endian gmon v1 histogram contains 16-bit sample counts.
    # Map each nonempty bin to its first selected source frame, including inlined code.
    if histogram[:5] != b"gmon\x01" or histogram[20] != 0:
        raise ValueError("Expected a glibc gmon v1 histogram")

    layout = struct.Struct("<QQII15sc")
    low, high, bins, rate, _, _ = layout.unpack_from(histogram, 21)
    counts = struct.unpack_from(f"<{bins}H", histogram, 21 + layout.size)
    samples = {low + i * (high - low) // bins: count
               for i, count in enumerate(counts) if count}

    if not samples:
        raise ValueError("No CPU samples recorded. Increase --iterations.")

    addresses = "".join(f"{address:x}\n" for address in samples)
    output = subprocess.check_output(
        ["addr2line", "-a", "-i", "-e", binary], input=addresses, text=True
    )

    lines = collections.Counter()
    for record in re.split(r"(?m)^0x", output)[1:]:
        address, *frames = record.splitlines()
        for frame in frames:
            match = re.search(r"([^/]+\.cpp):(\d+)", frame)
            if match and match[1] in sources and int(match[2]) > 0:
                lines[match[1], int(match[2])] += samples[int(address, 16)]
                break

    total = sum(counts)
    report = [f"{total} total samples at {rate} Hz, {sum(lines.values())} in {', '.join(sources)}",
              "   CPU  Location            Source"]
    for (file, line), count in lines.most_common():
        location = f"{file}:{line}"
        report.append(f"{count / total:6.1%}  {location:18}  {sources[file][line - 1].strip()}")
    return report


def main(cases=None, arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if cases:
        parser.add_argument("--case", choices=cases, default="plo6")
        parser.add_argument("--isomorphism", action="store_true", help="Group equivalent suits")
        parser.add_argument("--fp32", action="store_true", help="Train in single precision")
    parser.add_argument("--iterations", type=int, default=40 if cases else 2000)
    parser.add_argument("--algorithm", choices=["cfr", "cfr+", "dcfr"], default="dcfr")
    parser.add_argument("--output", type=Path, help="New directory for binary and reports")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Solver directory to compile")
    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Use a positive iteration count")

    compiler = os.environ.get("CXX", "g++-14")
    for tool in [compiler, "gprof", "addr2line"]:
        if not shutil.which(tool):
            parser.error(f"Missing executable: {tool}")

    if args.output:
        directory = args.output.resolve()
        directory.mkdir(parents=True)
    else:
        directory = Path(tempfile.mkdtemp(prefix="river-profile-"))

    print(f"Profile directory: {directory}", flush=True)
    src = args.source.resolve()
    binary = directory / "river"
    # Older revisions have different file names, so take every source except the tests.
    files = sorted(file for file in src.glob("*.cpp") if not file.stem.endswith("_test"))

    reports = [src / "solver.cpp"]
    if cases:
        reports.extend(src / name for name in ("omaha.cpp", "omaha_range.cpp", "omaha_symmetry.cpp"))
        if (src / "omaha_turn.cpp").exists():
            reports.append(src / "omaha_turn.cpp")

    build = [compiler, "-I", src.parent, "-std=c++23", "-O3", "-g", "-pg", "-no-pie", *files, "-o", binary]
    run = [binary, "2c4d6h8sTc", "all", "all", "100", "400", "standard",
           str(args.iterations), f"--algorithm={args.algorithm}", "--summary"]

    if cases:
        run = [binary, *arguments(args.case, args.iterations)]
        run[-2] = f"--algorithm={args.algorithm}"
        if args.isomorphism:
            run.append("--isomorphism")
        if args.fp32:
            run.append("--fp32")

    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    metadata = [platform.platform(), version, shlex.join(map(str, build)),
                shlex.join(map(str, run))]
    (directory / "commands.txt").write_text("\n".join(metadata) + "\n")
    for file in reports:
        shutil.copyfile(file, directory / file.name)

    subprocess.run(build, check=True)
    summary = subprocess.check_output(run, cwd=directory, text=True)
    (directory / "solve.txt").write_text(summary)
    print(summary, end="")

    data = directory / "gmon.out"
    with (directory / "functions.txt").open("w") as out:
        subprocess.run(["gprof", "-b", "-p", binary, data], check=True, stdout=out)

    sources = {file.name: (directory / file.name).read_text().splitlines() for file in reports}
    lines = source_report(binary, data.read_bytes(), sources)
    (directory / "lines.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:17]))


if __name__ == "__main__":
    main()
