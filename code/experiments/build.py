"""Build the two native libraries used by the local experiments."""

import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def compile_libraries():
    BUILD.mkdir(exist_ok=True)
    training = ["-Iinclude", "src/trainer.cpp", "src/model/linear_model.cpp"]
    if os.name == "nt":
        if shutil.which("zig"):
            zig = ["zig"]
        elif find_spec("ziglang"):
            zig = [sys.executable, "-m", "ziglang"]
        else:
            raise SystemExit(
                "Install Zig 0.15.2 or run 'python -m pip install ziglang==0.15.2'."
            )
        base = [
            *zig,
            "build-lib",
            "-dynamic",
            "-target",
            "x86_64-windows-gnu",
            "-mcpu=baseline",
            "-O",
            "ReleaseFast",
            "-j2",
        ]
        jobs = [
            [
                *base,
                *training,
                "-lc++",
                "--name",
                "reftrainer",
                "-femit-bin=build/reftrainer.dll",
            ],
            [
                *base,
                "src/proofblock.c",
                "-lc",
                "--name",
                "proofblock",
                "-femit-bin=build/proofblock.dll",
            ],
        ]
    else:
        shared = ["-O3", "-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        jobs = [
            [
                os.getenv("CXX", "c++"),
                *shared,
                "-std=c++17",
                *training,
                "-o",
                "build/reftrainer.so",
            ],
            [os.getenv("CC", "cc"), *shared, "src/proofblock.c", "-o", "build/proofblock.so"],
        ]
    for cmd in jobs:
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"Built both libraries in {BUILD}")


if __name__ == "__main__":
    compile_libraries()
