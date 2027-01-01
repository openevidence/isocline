"""Regression tests for ISOCLINE v1.2.0: compact uint16/int32 RowWindows streaming & native std::thread shim."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from isocline import _backends as bk, _windows as win_mod, evidence as ev, math_core as mc
import pytest

@pytest.fixture(autouse=True)
def _from_disk(monkeypatch):
    """Matrices on disk stay there, as where memory is short: these tests are about pages."""
    monkeypatch.setattr("isocline.api.in_memory", lambda *a: None)


class _FakeDs:
    def __init__(self, a):
        self._a = a
        self.shape = a.shape
        self.dtype = a.dtype
        self.chunks = None
        self.ndim = a.ndim
        self.compression = None

    def __len__(self):
        return len(self._a)

    def __getitem__(self, sl):
        return self._a[sl]


class _FakeSrc:
    def __init__(self, X):
        self._X = X
        self.shape = X.shape
        self.dtype = X.dtype
        self.format = "csr"
        self.group = {
            "indptr": _FakeDs(X.indptr),
            "indices": _FakeDs(X.indices),
            "data": _FakeDs(X.data),
        }

    def __getitem__(self, sl):
        return self._X[sl]


def test_v120_rowwindows_uint16_hi500_single_pass_and_pgf_parity():
    """Counts > 255 (uint16 pages) plus empty rows must stay on the single-pass C++ RowWindows path with 0.0 parity."""
    lib = bk._load_cpp_lib()
    assert lib is not None
    rg = np.random.default_rng(1202)
    N, G, D, K = 400, 80, 8, 2
    Y = rg.poisson(1.5, (N, G)).astype(np.float32)
    Y[0, 0] = 500.0
    Y[15, 7] = 420.0
    Y[5, :] = 0.0
    Y_csr = sp.csr_matrix(Y)
    d = np.repeat(np.arange(D, dtype=np.int32), N // D)
    s = np.tile([0, 1], N // 2).astype(np.int32)

    rw = win_mod.RowWindows(_FakeSrc(Y_csr), 128, lib, Y_csr.indptr.astype(np.int64))
    for _ in mc.iter_row_chunks(rw, 128):
        pass
    assert any(dt == np.dtype(np.uint16) for _, _, dt, _ in rw._pages)
    st_rw = rw.moments_for_test(d, s, K, D, 128)
    assert st_rw is not None, "uint16 pages must use single-pass iso_group_triples_add_typed"
    st_mm = mc.compute_strata_sufficient_stats(Y_csr, d, s, K, D, backend="cpp")
    assert np.allclose(st_rw["C"], st_mm["C"], atol=0.0, rtol=0.0)
    for k in range(K):
        q_rw, t_rw = st_rw["squares"](k)
        q_mm, t_mm = st_mm["squares"](k)
        assert np.allclose(q_rw, q_mm, atol=1e-11, rtol=1e-12)
        assert np.allclose(t_rw, t_mm, atol=1e-11, rtol=1e-12)
        c_rw = ev.copies_per_molecule(st_rw, k, lib)
        c_mm = ev.copies_per_molecule(st_mm, k, lib)
        assert np.allclose(c_rw, c_mm, atol=1e-12, rtol=1e-12)


def test_v120_workers_and_deterministic_fit_node():
    """Native library reports >= 1 worker (OpenMP or std::thread) and yields finite deterministic p_own."""
    lib = bk._load_cpp_lib()
    assert lib is not None
    assert int(lib.pql_workers_c()) >= 1
    rg = np.random.default_rng(1203)
    D, G = 20, 300
    C = rg.poisson(80.0 * np.exp(rg.normal(0.0, 0.3, (D, G)))).astype(np.float64)
    LL = np.log(C.sum(1))
    X, q, _ = ev.orthogonal_design(np.ones((D, 1)), (np.arange(D) >= 10).astype(float)[:, None])
    nd1 = ev.fit_node(C, LL, X, q, backend="cpp")
    nd2 = ev.fit_node(C, LL, X, q, backend="cpp")
    assert np.array_equal(nd1["p_own"], nd2["p_own"])


def test_v120_rowwindow_view_uint16_empty_row_single_pass_parity():
    """Dropping empty rows produces a _RowWindowView that MUST still take the single-pass typed C++ path."""
    lib = bk._load_cpp_lib()
    assert lib is not None
    rg = np.random.default_rng(1204)
    N, G, D, K = 400, 80, 8, 2
    Y = rg.poisson(1.5, (N, G)).astype(np.float32)
    Y[1, 0] = 500.0
    Y[0, :] = 0.0
    Y_csr = sp.csr_matrix(Y)
    rw = win_mod.RowWindows(_FakeSrc(Y_csr), 128, lib, Y_csr.indptr.astype(np.int64))
    for _ in mc.iter_row_chunks(rw, 128):
        pass
    keep = np.flatnonzero(rw.lengths > 0.0)
    view = rw.subset_rows(keep)
    d = np.repeat(np.arange(D, dtype=np.int32), N // D)[keep]
    s = np.tile([0, 1], N // 2).astype(np.int32)[keep]
    st_v = view.moments_for_test(d, s, K, D, 128)
    assert st_v is not None
    st_m = mc.compute_strata_sufficient_stats(Y_csr[keep], d, s, K, D, backend="cpp")
    assert np.allclose(st_v["C"], st_m["C"], atol=0.0, rtol=0.0)
    for k in range(K):
        assert np.allclose(ev.copies_per_molecule(st_v, k, lib), ev.copies_per_molecule(st_m, k, lib), atol=1e-12)
