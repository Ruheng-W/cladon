"""Build script bundling precompiled multi-core C++20 libcladon_native into platform wheels."""
from __future__ import annotations
import os
import platform
import shutil
import subprocess
from pathlib import Path
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDistribution(Distribution):
    """Ensure wheels carrying the compiled native C++20 library carry a platform tag (never py3-none-any)."""
    def has_ext_modules(self) -> bool:
        return True


class Py3NonePlatformWheel(_bdist_wheel):
    """libcladon_native is a pure C-ABI ctypes library (no Python C-API symbols): tag as py3-none-<plat>."""
    def get_tag(self) -> tuple[str, str, str]:
        _, _, plat = super().get_tag()
        return ("py3", "none", plat)


def _find_cxx() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    for cand in ("x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError("No C++20 compiler found (tried $CXX, g++, clang++, c++).")


def _macos_omp_flags() -> list[str]:
    """Locate Homebrew libomp headers/library on macOS for multi-core OpenMP wheels."""
    for prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
        inc = Path(prefix) / "include"
        lib = Path(prefix) / "lib"
        if (inc / "omp.h").exists() and lib.exists():
            return ["-Xpreprocessor", "-fopenmp", f"-I{inc}", f"-L{lib}", "-lomp"]
    brew = shutil.which("brew")
    if brew:
        r = subprocess.run([brew, "--prefix", "libomp"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            prefix = Path(r.stdout.strip())
            if (prefix / "include" / "omp.h").exists():
                return ["-Xpreprocessor", "-fopenmp", f"-I{prefix / 'include'}", f"-L{prefix / 'lib'}", "-lomp"]
    return []


def _compile_native(native_dir: Path, out_lib: Path) -> None:
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    cxx = _find_cxx()
    src = native_dir / "cladon_native.cpp"
    base_flags = ["-O3", "-std=c++20", "-shared", "-fPIC", f"-I{native_dir}"]
    if os.environ.get("CLADON_NATIVE", "0") == "1" and platform.machine().lower() in ("x86_64", "amd64"):
        base_flags.append("-march=native")

    system = platform.system()
    if system == "Darwin":
        omp_flags = _macos_omp_flags()
        if omp_flags:
            cmd_omp = [cxx, *base_flags, *omp_flags, str(src), "-o", str(out_lib)]
            p = subprocess.run(cmd_omp, capture_output=True, text=True)
            if p.returncode == 0:
                return
        cmd_plain = [cxx, *base_flags, str(src), "-o", str(out_lib)]
        p2 = subprocess.run(cmd_plain, capture_output=True, text=True)
        if p2.returncode != 0:
            raise RuntimeError(f"Failed to compile libcladon_native:\n{p2.stderr}")
    else:
        cmd_omp = [cxx, *base_flags, "-fopenmp", str(src), "-o", str(out_lib)]
        p = subprocess.run(cmd_omp, capture_output=True, text=True)
        if p.returncode != 0:
            cmd_plain = [cxx, *base_flags, str(src), "-o", str(out_lib)]
            p2 = subprocess.run(cmd_plain, capture_output=True, text=True)
            if p2.returncode != 0:
                raise RuntimeError(f"Failed to compile libcladon_native:\n{p.stderr}\n{p2.stderr}")


class BuildPyWithNative(_build_py):
    def run(self) -> None:
        super().run()
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        native_dir = Path(__file__).resolve().parent / "src" / "cladon" / "_native"
        build_out = Path(self.build_lib) / "cladon" / "_native" / f"libcladon_native{ext}"
        _compile_native(native_dir, build_out)
        if getattr(self, "editable_mode", False):
            shutil.copy2(build_out, native_dir / f"libcladon_native{ext}")


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": BuildPyWithNative, "bdist_wheel": Py3NonePlatformWheel},
)
