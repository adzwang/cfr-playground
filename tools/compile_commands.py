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


external = bazel("info", "output_base").strip() + "/external/"
actions = json.loads(bazel("aquery", "--output=jsonproto", 'mnemonic("CppCompile", //...)'))
commands = {}

for action in actions["actions"]:
    # Bazel links external/ into its own build folder, but not into the project.
    args = [re.sub(r"^(-I|-isystem)?external/", lambda match: (match[1] or "") + external, arg)
            for arg in action["arguments"]]
    source = args[args.index("-c") + 1]
    commands[source] = {"directory": str(root), "file": source, "arguments": args}

output = root / "compile_commands.json"
output.write_text(json.dumps(list(commands.values()), indent=2) + "\n")
print(f"Wrote {len(commands)} entries to {output}")
