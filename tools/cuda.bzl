def _cuda_impl(ctx):
    roots = [ctx.os.environ.get("CUDA_HOME", "/usr/local/cuda"), "/usr"]
    python = ctx.which("python3")
    if python:
        result = ctx.execute([python, "-c", "import sys; print(chr(10).join(sys.path))"])
        for directory in result.stdout.splitlines():
            if directory.startswith("/"):
                roots.extend([directory + "/nvidia/" + lib for lib in ["cuda_runtime", "cuda_nvrtc"]])

    for header in ["cuda.h", "nvrtc.h"]:
        matches = [root + "/include/" + header for root in roots if ctx.path(root + "/include/" + header).exists]
        if not matches:
            fail("Missing %s. Set CUDA_HOME or install CUDA runtime and NVRTC Python wheels." % header)
        ctx.symlink(matches[0], header)

    dirs = [root + "/" + lib for root in roots for lib in ["lib64", "lib", "lib/x86_64-linux-gnu"]]
    for directory in dirs:
        for name in ["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"]:
            if ctx.path(directory + "/" + name).exists:
                ctx.file("BUILD.bazel", """
load("@rules_cc//cc:defs.bzl", "cc_library")
cc_library(
    name = "cuda",
    hdrs = ["cuda.h"],
    includes = ["."],
    linkopts = ["-L/usr/lib/wsl/lib", "-l:libcuda.so.1"],
    visibility = ["//visibility:public"],
)
cc_library(
    name = "nvrtc",
    hdrs = ["nvrtc.h"],
    includes = ["."],
    linkopts = ["-L%s", "-Wl,-rpath,%s", "-l:%s"],
    visibility = ["//visibility:public"],
)
""" % (directory, directory, name))
                return
    fail("Unable to find libnvrtc.so for the CUDA build. Set CUDA_HOME.")

cuda_repository = repository_rule(
    implementation = _cuda_impl,
    local = True,
    environ = ["CUDA_HOME", "PATH", "PYTHONPATH"],
)
