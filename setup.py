"""Build script for Isocline's precompiled C++17+OpenMP native extension (with graceful pure-Python fallback)."""
from __future__ import annotations
import os
import platform
import sys
import subprocess
import tempfile
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Compile isocline._native with C++17 + optional OpenMP; allow pure-Python wheel only if ISOCLINE_PURE_PYTHON=1."""

    def _supports_flag(self, compiler, flag: str) -> bool:
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as tf:
                tf.write("int main() { return 0; }\n")
                fname = tf.name
            try:
                cmd = [*compiler.compiler_cxx, flag, "-c", fname, "-o", fname + ".o"]
                subprocess.run(cmd, check=True, capture_output=True)
                return True
            finally:
                for p in (fname, fname + ".o"):
                    if os.path.exists(p):
                        os.remove(p)
        except Exception:
            return False

    def get_export_symbols(self, ext):
        # Pure C ABI library loaded via ctypes (no PyInit_* symbol; functions carry __declspec(dllexport) on Windows)
        return []

    def build_extensions(self):
        if os.environ.get("ISOCLINE_PURE_PYTHON") == "1":
            self.extensions = []
            return
        for ext in self.extensions:
            if self.compiler.compiler_type == "msvc":
                ext.extra_compile_args = ["/O2", "/std:c++17", "/fp:precise", "/openmp"]
                ext.extra_link_args = []
            else:
                args = ["-O3", "-std=c++17", "-fPIC"]
                for flag in ("-fno-math-errno", "-fno-trapping-math", "-ffp-contract=off", "-Wno-psabi"):  # none changes a value; the first two let loops with a bound vectorise
                    if self._supports_flag(self.compiler, flag):
                        args.append(flag)
                links = []
                if sys.platform != "darwin" and self._supports_flag(self.compiler, "-fopenmp"):
                    args.append("-fopenmp")
                    links.append("-fopenmp")
                elif self._supports_flag(self.compiler, "-pthread"):
                    args.append("-pthread")
                    links.append("-pthread")
                if sys.platform == "linux" and self._supports_flag(self.compiler, "-g0"):
                    args.append("-g0")
                    links.append("-s")  # no symbols for debuggers: a third of the size
                ext.extra_compile_args = args + (["-DISOCLINE_HALVES"] if ext.name.endswith("_avx2") else [])
                ext.extra_link_args = links
        super().build_extensions()

    def build_extension(self, ext):
        # Both libraries come from one source file: each needs a folder of its own for its object file
        temp, self.build_temp = self.build_temp, os.path.join(self.build_temp, ext.name)
        try:
            super().build_extension(ext)
        finally:
            self.build_temp = temp


ext_modules = []
if os.environ.get("ISOCLINE_PURE_PYTHON") != "1":
    names = ["isocline._native"]
    if sys.platform == "linux" and platform.machine() == "x86_64" and sys.maxsize > 2**32:
        names.append("isocline._native_avx2")  # for processors without AVX-512; isocline._backends picks one when it loads
    ext_modules += [Extension(name, sources=["src/isocline/_core_cpp.cpp"], language="c++") for name in names]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
