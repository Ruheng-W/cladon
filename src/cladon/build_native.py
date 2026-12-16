"""Portable C++20/OpenMP native library builder for CLADON."""
from __future__ import annotations
import os
import platform
import shutil
import subprocess
import sys

def build_native(portable: bool = False, verbose: bool = True) -> str:
    native_dir = os.path.join(os.path.dirname(__file__), "_native")
    src = os.path.join(native_dir, "cladon_native.cpp")
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    out = os.path.join(native_dir, f"libcladon_native{ext}")

    cxx = os.environ.get("CXX")
    if not cxx:
        for cand in ["x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"]:
            p = shutil.which(cand)
            if p:
                cxx = p
                break
    if not cxx:
        raise RuntimeError("No C++20 compiler found (set CXX or install g++/clang++).")

    flags = ["-O3", "-std=c++20", "-shared", "-fPIC", f"-I{native_dir}"]
    if not portable and platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-march=native")
    if platform.system() != "Darwin":
        flags.append("-fopenmp")
    cmd = [cxx, *flags, src, "-o", out]
    if verbose:
        print("Building CLADON native C++20 library:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Native C++20 build failed:\n{r.stderr}")
    if verbose:
        print(f"Built {out} ({os.path.getsize(out) / 1024:.1f} KiB)")
    return out

if __name__ == "__main__":
    build_native()
