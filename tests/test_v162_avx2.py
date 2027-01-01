"""Processors with AVX2 and without AVX-512 get a library of their own (`isocline._backends._halves`), which gives the same numbers as the other one to the last bit."""
import glob
import io
import os
import platform
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline
from isocline import _backends as bk
from isocline import evidence as ev

LINUX = sys.platform == "linux" and platform.machine() == "x86_64"
GENOA = "fpu sse2 avx avx2 fma avx512f avx512dq avx512bw"
MILAN = "fpu sse2 avx avx2 fma"


@pytest.mark.parametrize("flags,without,halves", ((GENOA, "", False), (MILAN, "", True), ("fpu sse2 avx", "", False), (GENOA, "1", True), (MILAN, "1", True), ("fpu sse2 avx", "1", False), (None, "1", False)))
def test_v162_the_library_follows_the_processor(monkeypatch, flags, without, halves):
    def cpuinfo(path):
        assert path == "/proc/cpuinfo"
        if flags is None:
            raise FileNotFoundError(path)  # as on macOS and Windows
        return io.StringIO(f"processor\t: 0\nflags\t\t: {flags}\nbugs\t\t:\n")

    monkeypatch.setattr(bk, "open", cpuinfo, raising=False)
    monkeypatch.setenv("ISOCLINE_NO_AVX512", without)
    assert bk._halves() is halves


def _library(monkeypatch, without):
    monkeypatch.setenv("ISOCLINE_NO_AVX512", without)
    monkeypatch.setattr(bk, "_CPP_TRIED", False)
    monkeypatch.setattr(bk, "_CPP_LIB", None)
    return bk._load_cpp_lib()


@pytest.fixture
def libraries(monkeypatch):
    """The library for this processor, and the one for processors without AVX-512. Where they are the same, or there is none, nothing is left to compare."""
    monkeypatch.setenv("ISOCLINE_NO_AVX512", "1")
    if not LINUX or not bk._halves():
        pytest.skip("no AVX2")
    both = _library(monkeypatch, "0"), _library(monkeypatch, "1")
    if None in both:
        pytest.skip("no native library")
    if both[0]._name == both[1]._name or "_avx2" not in os.path.basename(both[1]._name):
        pytest.skip("no AVX-512, or one library only")
    return both


@pytest.mark.skipif(not LINUX or not glob.glob(os.path.join(os.path.dirname(bk.__file__), "_native.*so")), reason="not built for Linux on x86")
def test_v162_both_libraries_are_built():
    assert glob.glob(os.path.join(os.path.dirname(bk.__file__), "_native_avx2.*so"))


def _cells(seed, n=2400, G=160, D=12, covariate=False):
    rg = np.random.default_rng(seed)
    donor, kind = rg.integers(0, D, n), rg.integers(0, 4, n)
    rate = np.exp(rg.normal(0.0, 1.4, G) + rg.normal(0.0, 1.0, (4, G))[kind] * (rg.random(G) < 0.5) + rg.normal(0.0, 0.3, (D, G))[donor])
    rate[:, :12] *= np.where(donor < D // 2, 1.0, 2.5)[:, None]
    obs = pd.DataFrame({"donor": [f"d{i}" for i in donor], "cond": pd.Categorical(np.where(donor < D // 2, "a", "b"), ["a", "b"]), "age": rg.normal(size=D)[donor], "kind": [f"k{i}" for i in kind]}, index=[f"c{i}" for i in range(n)])
    return ad.AnnData(X=sp.csr_matrix(rg.poisson(rate).astype(np.float32)), obs=obs)


@pytest.mark.parametrize("how", ("auto", "strata", "covariate", "binary", "double", "fractions"))
def test_v162_results_do_not_depend_on_the_processor(libraries, monkeypatch, how):
    a = _cells(3)
    if how == "binary":
        a.X = (a.X > 0).astype(np.float32)
    if how == "fractions":
        a.X.data *= np.random.default_rng(0).uniform(0.3, 1.7, a.X.nnz).astype(np.float32)
    if how == "double":
        a.X = sp.csr_matrix(a.X, dtype=np.float64)
    more = {"strata_key": "kind"} if how == "strata" else {"basis": "auto"}
    out = []
    for lib in libraries:
        monkeypatch.setattr(bk, "_CPP_LIB", lib)
        assert ev._lib("cpp") is lib
        out.append(isocline.de(a, "donor", "~ cond + age" if how == "covariate" else "~ cond", "cond[T.b]", backend="cpp", **more))
    pd.testing.assert_frame_equal(out[0].table, out[1].table, check_exact=True)
    np.testing.assert_array_equal(out[0].stratum_pval, out[1].stratum_pval)


@pytest.mark.parametrize("seed", range(3))
def test_v162_kernels_do_not_depend_on_the_processor(libraries, seed):
    """Passes, covariance and turn of cells, with row counts that do and do not fill a vector."""
    rg = np.random.default_rng(seed)
    n, p, k = 611 + seed, 203, 48
    X = sp.random(n, p, 0.1, format="csr", random_state=seed, data_rvs=lambda m: rg.integers(1, 9, m)).astype(np.float32)
    ptr, index, weight = X.indptr.astype(np.int64), X.indices.astype(np.int32), rg.random(n)
    M, Z, rows, A = rg.normal(size=(p, 8)), rg.normal(size=(n, 37)), np.arange(n, dtype=np.int64), rg.normal(size=(37, 30))
    out = []
    for lib in libraries:
        gram, mean, cov = np.empty((p, 8)), np.empty(37), np.empty((37, 37))
        lib.law_gram8_c(n, p, ev._ptr(ptr), index.ctypes.data, 4, X.data.ctypes.data, 4, ev._ptr(weight), ev._ptr(M), ev._ptr(gram), None)
        lib.law_cloud_c(n, 37, ev._ptr(Z), ev._ptr(rows), ev._ptr(mean), ev._ptr(cov))
        from isocline.state_geometry import _turn
        out.append((gram, mean, cov, _turn(Z, rows, mean, A, lib)))
    for ours, theirs in zip(*out):
        np.testing.assert_array_equal(ours, theirs)
    np.testing.assert_allclose(out[0][0], (X.multiply((weight ** 2)[:, None]).T @ (X @ M)), rtol=1e-12)


@pytest.mark.parametrize("p", (1, 7, 8, 9, 23, 64))
def test_v162_positions_along_directions_do_not_depend_on_the_processor(libraries, p):
    """A last bit can tip a cut between states that are close to even: 1.6.1 found 56 states of a lung cohort on one processor and 55 on another."""
    from isocline.state_geometry import _nearby, _pursue
    rg = np.random.default_rng(p)
    n, D = 3000, 20
    Z, donor = rg.normal(size=(n, p)) * np.exp(rg.normal(size=p)) + 3.0 * (rg.random(n) < 0.4)[:, None], rg.integers(0, D, n).astype(np.int32)
    start = rg.normal(size=(12, p))
    out = [(_nearby(Z, np.arange(40), 50, lib), *_pursue(Z, donor, D, start, 8, lib)) for lib in libraries]
    for ours, theirs in zip(*out):
        np.testing.assert_array_equal(ours, theirs)
