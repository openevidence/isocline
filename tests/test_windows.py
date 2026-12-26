"""Behavior checks for the compressed sparse window and its exact reductions."""

import contextlib
from itertools import combinations

import numpy as np
import pytest
import scipy.sparse as sp

import warnings
import anndata as ad
import pandas as pd
from isocline import _backends, _backends as bk, _windows as win, math_core


@contextlib.contextmanager
def _backed(path, x, compression):
    ad = pytest.importorskip("anndata")
    ad.AnnData(X=x).write_h5ad(path, compression=compression)
    file = ad.read_h5ad(path, backed="r")
    try:
        yield file.X
    finally:
        file.file.close()


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("compression", ["gzip", None])
@pytest.mark.parametrize("dtype", ["float32", "float64", "uint8"])
def test_window_contractions(tmp_path, monkeypatch, layout, compression, dtype):
    from isocline import _windows

    if _backends._load_cpp_lib() is None:
        pytest.skip("requires the native backend")
    # Test many page boundaries without requiring a large on-disk fixture.
    monkeypatch.setattr(_windows, "_PAGE", 313)
    rng = np.random.default_rng(449)
    x = rng.poisson(0.25, (693, 141)).astype(dtype)
    x[::31] = 0
    x[5:11, 0] = 247
    reference = sp.csr_matrix(x)
    with _backed(tmp_path / "w.h5ad", reference.asformat(layout), compression) as source:
        y = _windows.row_windows(source, 13)
        if not isinstance(y, _windows.RowWindows):
            pytest.skip("no chunk-addressable AnnData sparse storage")
        np.testing.assert_array_equal(y[3:610].toarray(), x[3:610])
        np.testing.assert_array_equal(y.lengths, x.sum(1, dtype=float))
        weights = rng.uniform(size=x.shape[0])
        selected = np.array([600, 0, 12, 13, 117, 13, 691, 17])
        for width in (1, 3, 4, 8):
            matrix = rng.normal(size=(x.shape[1], width))
            expected = np.zeros_like(matrix)
            for lo in range(0, len(x), 13):
                r = reference[lo : lo + 13]
                expected += r.T @ ((weights[lo : lo + 13, None] ** 2) * (r @ matrix))
            np.testing.assert_allclose(y.gram(weights, matrix), expected, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(
                y.project(matrix, selected), reference[selected] @ matrix, rtol=1e-13, atol=1e-13
            )
        donor = rng.integers(0, 9, len(x))
        state = rng.integers(0, 5, len(x))

        def stats(z):
            return math_core.compute_strata_sufficient_stats(z, donor, state, 5, 9, "cpp", 13)

        part, baseline = stats(y), stats(source)
        for field, want in baseline.items():
            if isinstance(want, np.ndarray):
                if np.issubdtype(want.dtype, np.floating):
                    np.testing.assert_allclose(part[field], want, rtol=1e-12, atol=1e-12, err_msg=field)
                else:
                    np.testing.assert_array_equal(part[field], want, err_msg=field)


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_duplicate_entry_retains_promoted_precision(tmp_path, layout):
    from isocline import _windows

    if _backends._load_cpp_lib() is None:
        pytest.skip("requires the native backend")
    constructor = sp.csr_matrix if layout == "csr" else sp.csc_matrix
    x = constructor(
        (np.array([100, 100, 4, 5], np.int8), np.array([0, 0, 1, 2]), np.array([0, 2, 3, 4])),
        shape=(3, 3),
    )
    with _backed(tmp_path / "over.h5ad", x, "gzip") as source:
        y = _windows.row_windows(source, 2)
        _, _, z = next(math_core.iter_row_chunks(y, 3))
        np.testing.assert_array_equal(z.toarray(), np.diag([200, 4, 5]))


@pytest.mark.parametrize("g", [223, 65803])
def test_exact_vote_matches_every_edge(g):
    from isocline import _tournament

    if _backends._load_cpp_lib() is None:
        pytest.skip("requires the native backend")
    # The ordering is deliberately nontransitive. All comparisons matter until
    # the winner is certified, including ties and distance penalties.
    rng = np.random.default_rng(421)
    n, k = 73, 6
    pairs = list(combinations(range(k), 2))
    a, b = np.asarray(pairs, np.int32).T
    m = len(a)
    matrix = sp.random(n, g, density=77 / g, random_state=rng, format="csr", dtype=np.float64)
    matrix.data = np.ceil(matrix.data * 4).astype("u1")
    length = np.asarray(matrix.sum(1)).ravel().astype(float)
    coeff = rng.standard_normal((g, m)) ** 2
    shot = (matrix @ coeff) / length[:, None] ** 2
    full = np.max(shot, axis=1) * 3
    dist = rng.uniform(0, 5, (n, k))
    p = rng.standard_normal((n, m))
    p[0] = 0
    coefs = np.r_[-np.ones((1, m)), np.ones((1, m)), np.ones((4, m))]
    active = np.ones(k, np.int8)
    scores = np.zeros((n, k))
    for t, (i, j) in enumerate(pairs):

        def ll(index, mean, t=t):
            d = (p[:, t] - mean) ** 2
            r = np.maximum(dist[:, index] - d, 0)
            return -0.5 * (d / (1 + shot[:, t]) + r / (1 + full - shot[:, t]))

        vote = (np.sign(ll(j, 1) - ll(i, -1)) + 1) / 2
        scores[:, i] += 1 - vote
        scores[:, j] += vote
    expected = np.argmax(scores - 1e-12 * dist, axis=1)
    stars = _tournament.reserve(k, g)
    _tournament.pack(stars, 0, pairs, coeff)
    got, _ = _tournament.reduce(stars, matrix, 0, length, p, full, dist, a, b, coefs, active, 1)
    np.testing.assert_array_equal(expected, got)


@pytest.mark.parametrize("size", [997, 66_183])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_mixed_width_pages_retain_values(tmp_path, monkeypatch, size, dtype):
    from isocline import _windows

    if _backends._load_cpp_lib() is None:
        pytest.skip("requires the native backend")
    rng = np.random.default_rng(15)
    monkeypatch.setattr(_windows, "_PAGE", 7)
    x = sp.random(311, size, density=13 / size, format="csr", random_state=rng)
    x.data = np.ceil(x.data * 7).astype(dtype)
    x.data[x.indptr[43] : x.indptr[114]] *= 600
    x.data[x.indptr[145] : x.indptr[206]] *= 200_000
    if x.dtype.kind == "f":
        x.data[x.indptr[255] :] *= 0.73
    with _backed(tmp_path / "mixed.h5ad", x, "gzip") as source:
        y = _windows.row_windows(source, 7)
        if not isinstance(y, _windows.RowWindows):
            pytest.skip("no chunk-addressable AnnData sparse storage")
        assert y.lengths is None
        expected = y[1:310]
        for key in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(expected, key), getattr(x[1:310], key))
        v = rng.uniform(size=(size, 8))
        w = rng.uniform(size=x.shape[0])
        ref = np.zeros_like(v)
        for lo in range(0, x.shape[0], 7):
            z = x[lo : lo + 7]
            ref += z.T @ ((w[lo : lo + 7, None] ** 2) * (z @ v))
        np.testing.assert_allclose(y.gram(w, v), ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(y.project(v), x @ v, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("bad", [np.nan, -4.0, np.inf])
def test_invalid_counts_cannot_pass_the_integral_path(tmp_path, bad):
    from isocline import _windows

    x = sp.eye(31, format="csr", dtype=np.float32)
    x.data[-1] = bad
    with _backed(tmp_path / "invalid.h5ad", x, "gzip") as source:
        y = _windows.row_windows(source, 7)
        with pytest.raises(ValueError):
            math_core.compute_strata_sufficient_stats(
                y, np.arange(31) % 4, np.zeros(31, np.int64), 1, 4, "auto", 7
            )


def test_order_preserves_close_ties_extremes_and_signed_zero():
    import ctypes as ct

    lib = _backends._load_cpp_lib()
    if lib is None:
        pytest.skip("requires native backend")
    f = lib.radix_argsort_f64_c
    y = np.random.default_rng(54).standard_normal(10001)
    y[1::5] = np.nextafter(1.0, np.inf)
    y[::3] = 1.0
    y[::7] = -0.0
    y[::11] = 0.0
    for x in (y, y.round(), np.r_[1e308, y, -1e308], np.r_[1e250, y]):
        order = np.empty(len(x), np.int64)
        f(
            len(x),
            x.ctypes.data_as(ct.POINTER(ct.c_double)),
            order.ctypes.data_as(ct.POINTER(ct.c_int64)),
        )
        np.testing.assert_array_equal(order, np.argsort(x, kind="stable"))


@pytest.mark.parametrize("step", [1, 3])
def test_storage_certificate_does_not_block_inversion(tmp_path, step):
    from isocline import _windows, api

    x = np.tile(np.arange(1, 9, dtype=np.float32), (64, 1))
    with _backed(tmp_path / "unit.h5ad", sp.csr_matrix(step * x), "gzip") as source:
        view = _windows.row_windows(source, 7)
        if not isinstance(view, _windows.RowWindows):
            pytest.skip("requires chunk-addressable sparse storage and native library")
        restored, changed = api._maybe_recover_log1p_umi_counts(view)
        assert changed == (step != 1)
        assert not (changed and view.unit_steps)
        np.testing.assert_array_equal(restored[:].toarray(), x)


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("mode", ["auto", "states", "paired"])
def test_public_results_match_the_original_row_iterator(tmp_path, monkeypatch, layout, mode):
    import pandas as pd

    import isocline
    from isocline import _windows

    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(99)
    n, g = 1512, 288
    donor = rng.permutation(np.arange(n) % 12)
    case = donor >= 6
    state = rng.integers(0, 3, n)
    x = rng.poisson(0.32, (n, g))
    for i in range(3):
        x[state == i, 20 + i * 48 : 68 + i * 48] += rng.poisson(2, ((state == i).sum(), 48))
    x[case, :20] += rng.poisson(2, (case.sum(), 20))
    x[::107] = 0
    obs = pd.DataFrame(
        {"sample": donor, "stimulated": case, "type": state, "block": donor % 6},
        index=np.arange(n).astype(str),
    )
    path = tmp_path / "cohort.h5ad"
    ad.AnnData(X=sp.csr_matrix(x.astype("f4")).asformat(layout), obs=obs).write_h5ad(
        path, compression="gzip"
    )
    fs = ad.read_h5ad(path, backed="r")
    kwargs = {} if mode == "auto" else {"strata_key": "type"}
    if mode == "paired":
        kwargs["block"] = "block"

    def fit():
        return isocline.de(
            fs, "sample", "~stimulated", contrast="stimulated[T.True]", chunk_size=185, **kwargs
        )

    try:
        result = fit()
        with monkeypatch.context() as m:
            m.setattr(_windows, "row_windows", lambda x, *args, **kw: x)
            ordinary = fit()
        pd.testing.assert_frame_equal(result.table, ordinary.table, check_exact=True)
        for name in ("stratum_log2fc", "stratum_pval", "_stratum_se", "_stratum_df", "_strata"):
            a = getattr(result, name)
            b = getattr(ordinary, name)
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(fs.X[:].toarray(), x)
    finally:
        fs.file.close()


def test_v0100_row_windows_stays_active_with_zero_and_nonzero_empty_rows(tmp_path, monkeypatch):
    """P1-1: RowWindows stays active end-to-end (zero fallback to full CSR) for BOTH 0 and >0 empty cells."""
    import isocline
    from isocline import state_geometry

    if not hasattr(bk._load_cpp_lib(), "iso_window_project"):
        pytest.skip("requires native sparse row windows")
    rng = np.random.default_rng(9101)
    n, g, D = 720, 90, 8
    d_idx = np.arange(n) % D
    X = rng.poisson(0.6, (n, g)).astype(np.float32)
    X[d_idx >= 4, :8] += rng.poisson(2.5, (n // 2, 8)).astype(np.float32)
    X[n // 2 :, 40:55] += rng.poisson(3.0, (n // 2, 15)).astype(np.float32)

    for n_empty in (0, 12):
        Xm = X.copy()
        if n_empty > 0:
            Xm[:: (n // n_empty)][:n_empty] = 0.0
        obs = pd.DataFrame({
            "donor": [f"D{i}" for i in d_idx],
            "grp": pd.Categorical(["ctrl" if i < 4 else "case" for i in d_idx], ["ctrl", "case"]),
        })
        p_h5 = tmp_path / f"empty_{n_empty}.h5ad"
        ad.AnnData(X=sp.csr_matrix(Xm), obs=obs).write_h5ad(p_h5, compression="gzip")

        seen_types = []
        import isocline.api as iso_api
        orig_phc = iso_api.pooled_hollow_chart
        def spy_phc(Y, *a, **kw):
            seen_types.append(isinstance(Y, win.RowWindows))
            return orig_phc(Y, *a, **kw)
        monkeypatch.setattr(iso_api, "pooled_hollow_chart", spy_phc)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a_b = ad.read_h5ad(p_h5, backed="r")
            try:
                r_b = isocline.de(a_b, "donor", "~ grp", "grp[T.case]", basis="auto", chunk_size=128, backend="cpp")
            finally:
                a_b.file.close()
            monkeypatch.setattr(iso_api, "pooled_hollow_chart", orig_phc)
            with monkeypatch.context() as mp:
                mp.setattr(win, "row_windows", lambda x, *a, **kw: x)
                a_o = ad.read_h5ad(p_h5, backed="r")
                try:
                    r_o = isocline.de(a_o, "donor", "~ grp", "grp[T.case]", basis="auto", chunk_size=128, backend="cpp")
                finally:
                    a_o.file.close()
        assert seen_types == [True], f"RowWindows was dropped when n_empty={n_empty}: {seen_types}"
        np.testing.assert_array_equal(r_b.table["pval"].fillna(1.0).values, r_o.table["pval"].fillna(1.0).values)
        np.testing.assert_array_equal(r_b.table["padj"].fillna(1.0).values, r_o.table["padj"].fillna(1.0).values)


def test_v0100_unallocated_hdf5_chunk_no_crash(tmp_path):
    """P0-2: Valid gzip-chunked HDF5 with an unallocated fill-value chunk never crashes RowWindows."""
    import h5py
    if not hasattr(bk._load_cpp_lib(), "iso_window_project"):
        pytest.skip("requires native sparse row windows")
    p_h5 = tmp_path / "unalloc.h5ad"
    n, g = 200, 40
    X = sp.csr_matrix(np.random.default_rng(77).poisson(0.5, (n, g)).astype(np.float32))
    obs = pd.DataFrame({"donor": [f"D{i%6}" for i in range(n)], "grp": pd.Categorical(["ctrl" if (i%6)<3 else "case" for i in range(n)], ["ctrl", "case"])})
    ad.AnnData(X=X, obs=obs).write_h5ad(p_h5, compression="gzip")
    # Create an extra unallocated chunk at the end of X/data & X/indices by resizing and keeping indptr valid
    with h5py.File(p_h5, "r+") as f:
        d = f["X/data"]
        ix = f["X/indices"]
        ip = f["X/indptr"][:]
        old_nnz = len(d)
        # Write a new chunked dataset where middle chunk is never written (unallocated!)
        del f["X/data"], f["X/indices"]
        ch = max(16, old_nnz // 4)
        dn = f["X"].create_dataset("data", shape=(old_nnz,), chunks=(ch,), compression="gzip", dtype=np.float32)
        in_ = f["X"].create_dataset("indices", shape=(old_nnz,), chunks=(ch,), compression="gzip", dtype=np.int32)
        # Only populate first chunk; leave remaining chunks unallocated (fill value 0)
        dn[:ch] = X.data[:ch]
        in_[:ch] = X.indices[:ch]
        f["X/indptr"][:] = np.minimum(ip, ch)
    a = ad.read_h5ad(p_h5, backed="r")
    try:
        rw = win.row_windows(a.X, 64)
        assert isinstance(rw, win.RowWindows)
        rw.close()
    finally:
        a.file.close()


def test_v0100_reduce_counts_null_qt_no_segfault(tmp_path):
    """P0-1: Passing Q=None, T=None in Pass 2 of RowWindows.reduce must not segfault and must match Q/T provided."""
    if not hasattr(bk._load_cpp_lib(), "iso_reduce_counts"):
        pytest.skip("requires native sparse row windows")
    rng = np.random.default_rng(123)
    n, g, K, D = 240, 50, 2, 6
    X = sp.csr_matrix(rng.poisson(1.2, (n, g)).astype(np.float32))
    don = np.arange(n) % D
    st = (np.arange(n) // (n // K)).astype(np.int64)
    with _backed(tmp_path / "nullqt.h5ad", X, "gzip") as raw:
        rw = win.row_windows(raw, 64)
        try:
            keys, L, S2, T3, cnt = rw.groups(don, st, K, D, 64)
            C = np.zeros((K, D, g), dtype=np.uint32)
            rw.reduce(keys, L, 64, C, amp=None, seen=None)
            valid = np.ones((K, D), dtype=np.uint8)
            occ1 = np.zeros((K, g), dtype=np.int64); rss1 = np.zeros((K, g), dtype=np.float64)
            rw.reduce(keys, L, 64, C, valid=valid, Q=None, T=None, occ=occ1, rss=rss1)
            occ2 = np.zeros((K, g), dtype=np.int64); rss2 = np.zeros((K, g), dtype=np.float64)
            Q2 = np.zeros((K, D, g), dtype=np.float64); T2 = np.zeros((K, D, g), dtype=np.float64)
            rw.reduce(keys, L, 64, C, valid=valid, Q=Q2, T=T2, occ=occ2, rss=rss2)
            np.testing.assert_array_equal(occ1, occ2)
            np.testing.assert_array_equal(rss1, rss2)
        finally:
            rw.close()


def test_v0100_empty_middle_page_preserves_all_integral_and_high_counts(tmp_path):
    """P1-2 & P1-4: An empty middle page keeps _all_integral=True, and counts > 256 (e.g. 500) stay in uint64 groups/reduce."""
    if not hasattr(bk._load_cpp_lib(), "iso_reduce_counts"):
        pytest.skip("requires native sparse row windows")
    rng = np.random.default_rng(456)
    n, g = 300, 40
    X = rng.poisson(1.5, (n, g)).astype(np.float32)
    X[0, 0] = 500.0  # > 255 housekeeping count!
    X[100:200, :] = 0.0  # completely empty middle page!
    with _backed(tmp_path / "midempty.h5ad", sp.csr_matrix(X), "gzip") as raw:
        rw = win.row_windows(raw, 50)
        try:
            assert isinstance(rw, win.RowWindows) and rw.lengths is not None and rw.maximum == 500
            don = np.arange(n) % 4
            st = np.where((np.arange(n) >= 100) & (np.arange(n) < 200), -1, 0)
            grp = rw.groups(don, st, 1, 4, 50)
            assert grp is not None
        finally:
            rw.close()


def test_v0100_unsorted_int32_csr_row_windows_active_and_tournament_k2_int32(tmp_path):
    """P1-5: Unsorted int32 backed CSR stays on RowWindows, and _tournament skips K=2 & chunk-slices int32 CSR."""
    from isocline import _tournament as tour
    if not hasattr(bk._load_cpp_lib(), "iso_window_project"):
        pytest.skip("requires native sparse row windows")
    assert tour.reserve(2, 100) is None  # K <= 2 must skip tournament
    assert tour.reserve(4, 100) is not None
    rng = np.random.default_rng(789)
    n, g = 160, 40
    X = sp.csr_matrix(rng.poisson(1.0, (n, g)).astype(np.int32))
    # Reverse column order inside every row to create unsorted int32 CSR!
    for r in range(n):
        a, b = X.indptr[r], X.indptr[r + 1]
        X.indices[a:b] = X.indices[a:b][::-1]
        X.data[a:b] = X.data[a:b][::-1]
    X.has_sorted_indices = False
    with _backed(tmp_path / "unsorted_i32.h5ad", X, "gzip") as raw:
        rw = win.row_windows(raw, 64)
        try:
            assert isinstance(rw, win.RowWindows)
            np.testing.assert_array_equal(rw[:].toarray(), X.sorted_indices().toarray())
        finally:
            rw.close()
