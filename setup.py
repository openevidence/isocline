"""Build script for Isocline's precompiled C++17+OpenMP native extension (with graceful pure-Python fallback)."""
from __future__ import annotations
import os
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
                for fl in ("-fno-math-errno", "-ffp-contract=off"):
                    if self._supports_flag(self.compiler, fl):
                        args.append(fl)
                links = []
                if sys.platform != "darwin" and self._supports_flag(self.compiler, "-fopenmp"):
                    args.append("-fopenmp")
                    links.append("-fopenmp")
                ext.extra_compile_args = args
                ext.extra_link_args = links
        super().build_extensions()


ext_modules = []
if os.environ.get("ISOCLINE_PURE_PYTHON") != "1":
    ext_modules.append(
        Extension(
            "isocline._native",
            sources=["src/isocline/_core_cpp.cpp"],
            language="c++",
        )
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
