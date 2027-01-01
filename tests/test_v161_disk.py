"""A matrix on disk is decoded once, whatever its layout and scale, and gives what the same matrix gives in memory."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline
from isocline import _backends as bk
from isocline import _windows as win
from isocline.math_core import canonicalize_sparse_checked

pytestmark = pytest.mark.skipif(bk._load_cpp_lib() is None, reason="no compiler")


@pytest.fixture(scope="module")
def cohort():
    rg = np.random.default_rng(161)
    n, G, D = 1600, 150, 8
    donor, kind = np.arange(n) % D, rg.integers(0, 2, n)
    mean = np.exp(rg.normal(-0.7, 0.8, G)) * np.exp(rg.normal(0, 0.15, (D, G)))[donor] * np.exp(rg.normal(0, 0.3, (n, 1)))
    mean[:, :25] *= np.where(kind, 6.0, 0.4)[:, None]
    mean[:, 25:50] *= np.where(kind, 0.4, 6.0)[:, None]
    mean[:, 60:75] *= np.where(donor >= 4, 2.5, 1.0)[:, None]
    X = sp.csr_matrix(rg.poisson(mean).astype(np.float32))
    obs = pd.DataFrame({"donor": [f"d{i}" for i in donor], "arm": pd.Categorical(np.where(donor >= 4, "case", "ctrl"), ["ctrl", "case"])}, index=np.arange(n).astype(str))
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(G)]))


def _as(a, layout):
    """The cohort in a layout, and the options that read it."""
    a = a.copy()
    if layout.startswith("log"):
        total = np.asarray(a.X.sum(axis=1)).ravel()
        a.X = sp.csr_matrix(a.X.multiply(1e4 / total[:, None]).log1p().astype(np.float32))
    if layout.endswith("by columns"):
        a.X = a.X.tocsc()
    if layout == "whole numbers":
        a.X = a.X.astype(np.int32)
    if layout == "dense":
        a.X = a.X.toarray()
    if layout == "some genes of raw":
        a.raw = a.copy()
        return a[:, np.arange(a.n_vars) % 10 != 3].copy(), {"layer": "raw"}
    return a, {}


def _fit(a, **more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return isocline.de(a, "donor", "~ arm", "arm[T.case]", backend="cpp", **more)


@pytest.mark.parametrize("where", ["memory", "pages", "file only"])
@pytest.mark.parametrize("layout", ["by rows", "by columns", "whole numbers", "log", "log by columns", "some genes of raw", "dense"])
def test_v161_disk_gives_what_memory_gives_and_is_read_once(tmp_path, monkeypatch, cohort, layout, where):
    a, more = _as(cohort, layout)
    expected = _fit(a, **more).table
    a.write_h5ad(tmp_path / "a.h5ad", compression="gzip")
    if where != "memory":
        monkeypatch.setattr(win, "_available", lambda: 0)
    if where == "file only":
        monkeypatch.setattr(win, "_has_disk_headroom", lambda *args, **how: False)
    read, rows = [], win.RowWindows.__getitem__

    def count(f):
        def get(self, key):
            block = f(self, key)
            read.append(block.shape[0])
            return block
        return get

    disk = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    source = type(disk.raw.X if more else disk.X)
    try:
        if layout != "dense":
            monkeypatch.setattr(win.RowWindows, "__getitem__", count(rows))
            monkeypatch.setattr(source, "__getitem__", count(source.__getitem__))
        got = _fit(disk, **more).table
    finally:
        disk.file.close()
    if where != "file only":
        assert sum(read) <= 8 * a.n_obs  # not in every pass of the analysis
    np.testing.assert_allclose(got["pval"], expected["pval"], rtol=1e-6)
    np.testing.assert_allclose(got["log2fc"], expected["log2fc"], rtol=1e-6, atol=1e-9)


def test_v161_a_matrix_is_read_whole_only_if_there_is_room(tmp_path, monkeypatch, cohort):
    cohort.write_h5ad(tmp_path / "a.h5ad")
    disk = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    try:
        size = 8 * cohort.X.nnz
        monkeypatch.setattr(win, "_available", lambda: win.ROOM * size - 1)
        assert win.in_memory(disk.X, 500) is None
        monkeypatch.setattr(win, "_available", lambda: win.ROOM * size)
        whole = win.in_memory(disk.X, 500)
    finally:
        disk.file.close()
    assert whole.has_canonical_format and (whole != cohort.X).nnz == 0


def test_v161_entries_stored_twice_add_up_when_a_matrix_is_read(tmp_path):
    """Counts in one byte, a gene stored twice for a cell: the sum needs two."""
    X = sp.csr_matrix((np.array([200, 100, 7], dtype=np.uint8), np.array([1, 1, 0]), np.array([0, 2, 3])), shape=(2, 3))
    ad.AnnData(X=X).write_h5ad(tmp_path / "a.h5ad")
    disk = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    try:
        whole = canonicalize_sparse_checked(win.in_memory(disk.X, 500))
    finally:
        disk.file.close()
    np.testing.assert_array_equal(whole.toarray(), [[0, 300, 0], [7, 0, 0]])


@pytest.mark.parametrize("kind", (np.float32, np.float64, np.int32, np.int64))
@pytest.mark.parametrize("gzip", (True, False))
def test_v161_vectors_are_read_whole(tmp_path, kind, gzip):
    """Chunks that do and do not divide the vector, deflated or not."""
    import h5py

    for n, chunk in ((1, 1), (7, 7), (1000, 7), (1001, 250)):
        x = np.random.default_rng(n).integers(0, 1000, n).astype(kind)
        with h5py.File(tmp_path / "a.h5", "w") as f:
            f.create_dataset("x", data=x, chunks=(chunk,), compression="gzip" if gzip else None)
        with h5py.File(tmp_path / "a.h5", "r") as f:
            np.testing.assert_array_equal(win._whole(f["x"], n, np.dtype(kind)), x)


def test_v161_a_damaged_matrix_is_refused(tmp_path):
    import h5py

    ad.AnnData(X=sp.csr_matrix(np.eye(4, dtype=np.float32))).write_h5ad(tmp_path / "a.h5ad")
    with h5py.File(tmp_path / "a.h5ad", "r+") as f:
        f["X/indices"][3] = 9
    disk = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    try:
        with pytest.raises(ValueError, match="inconsistent"):
            win.in_memory(disk.X, 500)
    finally:
        disk.file.close()
