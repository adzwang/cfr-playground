#!/usr/bin/env python3
"""Writes compile_commands.json for clangd. Run with: bazel run //:compile_commands"""

import json
import os
from pathlib import Path
import re
import subprocess

# bazel run starts elsewhere; this is the real project folder.
root = Path(os.environ["BUILD_WORKSPACE_DIRECTORY"])


def bazel(*args):
    return subprocess.check_output(["bazel", *args], cwd=root, text=True)


def compile_actions(targets, *flags):
    query = f'mnemonic("CppCompile", {targets})'
    return json.loads(bazel("aquery", *flags, "--output=jsonproto", query))["actions"]


def kernel_commands():
    # NVRTC compiles these files joined together, so each one sees those before it.
    rule = json.loads(bazel("query", "--output=streamed_jsonproto", "//poker:terminal_source"))
    sources = next(attr["stringListValue"] for attr in rule["rule"]["attribute"]
                   if attr["name"] == "srcs")
    compiler = ["clang++", "-xcuda", "--cuda-device-only", "-nocudainc", "-nocudalib"]
    shim = "tools/clangd_cuda.hpp"
    yield shim, [*compiler, "-c", shim]
    compiler += ["-include", shim]

    for label in sources:
        source = label.removeprefix("//").replace(":", "/")
        if source.endswith(".cu"):
            yield source, [*compiler, "-c", source]
        compiler += ["-include", source]


external = bazel("info", "output_base").strip() + "/external/"
commands = {}

try:
    # The CUDA build compiles everything the CPU build does. Bazel leaves manual tests out of //...
    actions = compile_actions("//... + //poker:gpu_test", "--config=cuda")
    bazel("build", "--config=cuda", "//poker:terminal_source")
except subprocess.CalledProcessError:
    print("The CUDA build is unavailable. Leaving out the GPU host code.")
    actions = compile_actions("//...")

for action in actions:
    # Bazel links external/ into its own build folder, but not into the project.
    args = [re.sub(r"^(-I|-isystem)?external/", lambda match: (match[1] or "") + external, arg)
            for arg in action["arguments"]]
    source = args[args.index("-c") + 1]
    commands[source] = args

commands.update(kernel_commands())
entries = [{"directory": str(root), "file": source, "arguments": args}
           for source, args in commands.items()]

output = root / "compile_commands.json"
output.write_text(json.dumps(entries, indent=2) + "\n")
print(f"Wrote {len(entries)} entries to {output}")
