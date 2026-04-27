"""
setup.py — build the linreg CPython extension with OpenMP support.

Usage:
    python3 setup.py build_ext --inplace

After building, a shared library linreg*.so appears in this directory
and can be imported directly:
    import linreg
"""

from setuptools import setup, Extension
import sys
import os

# OpenMP flag differs between GCC (Linux) and Clang (macOS)
if sys.platform == "darwin":
    # Homebrew llvm: brew install libomp
    omp_compile = ["-Xpreprocessor", "-fopenmp"]
    omp_link    = ["-lomp"]
else:
    omp_compile = ["-fopenmp"]
    omp_link    = ["-fopenmp"]

linreg_ext = Extension(
    name="linreg",
    sources=["linreg_module.c"],
    include_dirs=[".."],   # finds common.h and linalg.h
    extra_compile_args=[
        "-O2",
        "-std=c11",
        "-Wall",
        "-DNDEBUG",
    ] + omp_compile,
    extra_link_args=omp_link + ["-lm"],
)

setup(
    name="linreg",
    version="1.0.0",
    description="Linear Regression Normal Equation — serial & OpenMP parallel (NYC Taxi T9)",
    ext_modules=[linreg_ext],
)
