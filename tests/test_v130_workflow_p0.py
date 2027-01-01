"""Permanent P0 workflow contract tests (ISO-01..ISO-07):
Every test here FAILS on live isocline v1.2.0 (696438bb) and PASSES on v1.3.0+.
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline


def _make_sc_adata(seed: int = 1301, D: int = 8, cells_per_d: int = 30, G: int = 80, *, log1p_norm: bool = False):
    rg = np.random.default_rng(seed)
    N = D * cells_per_d
    don = np.repeat(np.arange(D), cells_per_d)
    arm = np.where(don >= D // 2, "case", "ctrl")
    ct = np.where(np.arange(N) % 2 == 0, "T_cell", "Mono")
    base_mu = np.exp(rg.normal(0.4, 0.6, G))[None, :]
    mu = np.broadcast_to(base_mu, (N, G)).copy()
    mu[don >= D // 2, :10] *= 3.5
    X = sp.csr_matrix(rg.poisson(mu).astype(np.float32))
    if log1p_norm:
        lib = np.asarray(X.sum(axis=1)).ravel()
        scale = 1e4 / np.maximum(lib, 1.0)
        X = sp.diags(scale.astype(np.float32)) @ X
        X = X.tocsr()
        X.data = np.log1p(X.data).astype(np.float32)
        X.sort_indices()
        X.sum_duplicates()
    obs = pd.DataFrame(
        {
            "donor": [f"D{i}" for i in don],
            "arm": pd.Categorical(arm, ["ctrl", "case"]),
            "cell_type": pd.Categorical(ct, ["T_cell", "Mono"]),
        },
        index=[f"cell_{i}" for i in range(N)],
    )
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"G{j}" for j in range(G)]))


# ---------------------------------------------------------------------------
# ISO-01 (P0): Never mutate caller-owned adata.X.indices to read-only!
# ---------------------------------------------------------------------------
def test_iso01_caller_adata_indices_stay_writeable():
    adata = _make_sc_adata(seed=101, log1p_norm=True)
    assert adata.X.indices.flags.writeable is True
    _ = isocline.de(adata, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", backend="cpp")
    assert adata.X.indices.flags.writeable is True, "isocline.de mutated caller adata.X.indices.flags.writeable to False!"
    # Subsequent SciPy/Scanpy in-place structural ops must succeed without ValueError: read-only
    adata.X.sort_indices()
    adata.X.sum_duplicates()
    from isocline import _scale
    Y_lin = _scale.linear_scale(adata.X, native=True, single_cells=True)
    assert Y_lin.indices.flags.writeable is True and adata.X.indices.flags.writeable is True


# ---------------------------------------------------------------------------
# ISO-02 (P0): meta_de([res1, res2]), auto symbol match when links=None,
#              and signed directional meta-analysis (opposite-sign != replicated!)
# ---------------------------------------------------------------------------
def test_iso02_meta_de_results_list_automatch_and_signed_direction():
    rg = np.random.default_rng(202)
    D, G = 12, 80
    base = np.exp(rg.normal(4.5, 0.5, G))

    def make_bulk_ad(seed, prefix, flip_second_block=False):
        r = np.random.default_rng(seed)
        arm = np.array(["ctrl"] * (D // 2) + ["case"] * (D // 2))
        rates = base[None, :] * np.exp(r.normal(0.0, 0.12, (D, G)))
        # Genes 0..7: concordant upregulation (+3x in both studies)
        rates[D // 2 :, :8] *= 3.5
        # Genes 8..15: OPPOSITE sign (+3.5x in study 1, /3.5 in study 2!)
        if flip_second_block:
            rates[D // 2 :, 8:16] /= 3.5
        else:
            rates[D // 2 :, 8:16] *= 3.5
        X = sp.csr_matrix(r.poisson(rates).astype(np.float64))
        obs = pd.DataFrame(
            {"donor": [f"{prefix}_D{i}" for i in range(D)], "arm": pd.Categorical(arm, ["ctrl", "case"])},
            index=[f"{prefix}_S{i}" for i in range(D)],
        )
        return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"GENE_{j}" for j in range(G)]))

    s1 = make_bulk_ad(2021, "S1", flip_second_block=False)
    s2 = make_bulk_ad(2022, "S2", flip_second_block=True)

    # (a) README Quickstart contract: meta_de([res1, res2]) must work directly!
    r1 = isocline.de(s1, "donor", "~ arm", ("arm", "case", "ctrl"), basis=None, backend="cpp")
    r2 = isocline.de(s2, "donor", "~ arm", ("arm", "case", "ctrl"), basis=None, backend="cpp")
    m_list = isocline.meta_de([r1, r2])
    tl = m_list.table.set_index("gene")
    assert int(tl["n_studies"].max()) == 2
    assert set(f"GENE_{j}" for j in range(G)).issubset(set(tl.index))

    # (b) dict[str, AnnData] with links=None must auto-match identical gene symbols!
    m_dict = isocline.meta_de({"s1": s1, "s2": s2}, "donor", "~ arm", ("arm", "case", "ctrl"), backend="cpp")
    td = m_dict.table.set_index("gene")
    assert int(td["measured"].max()) == 2
    assert int((td["measured"] == 2).sum()) == G

    # (c) Signed directional meta-analysis:
    #     - Concordant genes (0..7) MUST replicate (`padj < 0.05`, `concordant == True`)
    #     - Opposite-sign genes (8..15) MUST NOT pass directional replication (`pval > 0.05`, `concordant == False`, high `I2`!)
    for tab in (tl, td):
        for col in ("log2fc", "se", "pval", "padj", "I2", "Q", "concordant", "n_studies"):
            assert col in tab.columns, f"Missing meta_de column {col!r}"
        conc_genes = [f"GENE_{j}" for j in range(8)]
        opp_genes = [f"GENE_{j}" for j in range(8, 16)]
        assert int((tab.loc[conc_genes, "padj"] < 0.05).sum()) >= 7
        assert bool(tab.loc[conc_genes, "concordant"].all())
        assert int((tab.loc[opp_genes, "padj"] < 0.05).sum()) == 0, "Opposite-sign genes falsely passed directional meta-analysis!"
        assert int((tab.loc[opp_genes, "padj_two_studies"] < 0.05).sum()) == 0, "Opposite-sign genes falsely passed two-study replication!"
        assert not bool(tab.loc[opp_genes, "concordant"].any())
        assert float(tab.loc[opp_genes, "I2"].median()) > 0.85


# ---------------------------------------------------------------------------
# ISO-03 (P0): Unclamped GSEA stat at p < 1e-300 + baseMean/AveExpr/pct_expressed/
#              n_donors_detected + stratum_padj/stratum_se/to_long_df/to_anndata
# ---------------------------------------------------------------------------
def test_iso03_unclamped_gsea_stat_abundance_and_stratum_exports():
    from isocline.api import _stat_from_log_pval

    # (a) 5 extreme genes with log10(p) = -350, -400, -500, -800, -1200 must have strictly distinct, finite, monotone signed stats!
    log10_ps = np.array([-350.0, -400.0, -500.0, -800.0, -1200.0])
    log_ps = log10_ps * np.log(10.0)
    z_pos = _stat_from_log_pval(log_ps, np.ones(5), q=1)
    z_neg = _stat_from_log_pval(log_ps, -np.ones(5), q=1)
    assert np.all(np.isfinite(z_pos)) and np.all(np.isfinite(z_neg))
    assert len(set(np.round(z_pos, 6))) == 5, f"Extreme stats tied/saturated: {z_pos}"
    assert np.all(np.diff(z_pos) > 1.0), f"Extreme stats not strictly increasing: {z_pos}"
    np.testing.assert_allclose(z_neg, -z_pos, rtol=0.0, atol=1e-12)
    assert float(z_pos[0]) > 39.0  # strictly above the old 37.0658 clamp!

    # End-to-end bulk test with 5 extreme DE genes whose p-values underflow float64 (< 1e-300)
    rg = np.random.default_rng(303)
    D, G = 40, 100
    C = rg.poisson(100.0, size=(D, G)).astype(np.float64)
    for k, mult in enumerate((8.0, 14.0, 24.0, 40.0, 70.0)):
        C[D // 2 :, k] = rg.poisson(100.0 * mult, size=D // 2).astype(np.float64)
    meta = pd.DataFrame({"arm": pd.Categorical(["ctrl"] * (D // 2) + ["case"] * (D // 2), ["ctrl", "case"])})
    rb = isocline.bulk(pd.DataFrame(C, columns=[f"G{j}" for j in range(G)]), meta, "~ arm", "arm[T.case]", backend="cpp")
    tb = rb.table.set_index("gene")
    for col in ("baseMean", "AveExpr", "pct_expressed", "n_donors_detected"):
        assert col in tb.columns, f"bulk table missing {col!r}"
    top5_stats = tb.loc[[f"G{k}" for k in range(5)], "stat"].to_numpy()
    assert np.all(np.isfinite(top5_stats)) and len(set(np.round(top5_stats, 6))) == 5

    # (b) Single-cell de(): abundance cols + stratum_padj + stratum_se + to_long_df() + to_anndata()
    adata = _make_sc_adata(seed=304)
    rs = isocline.de(adata, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", backend="cpp")
    for col in ("baseMean", "AveExpr", "pct_expressed", "n_donors_detected"):
        assert col in rs.table.columns, f"de table missing {col!r}"
    assert (rs.table["pct_expressed"] >= 0.0).all() and (rs.table["pct_expressed"] <= 1.0).all()
    assert rs.stratum_padj is not None and rs.stratum_se is not None
    assert rs.stratum_padj.shape == rs.stratum_pval.shape
    assert rs.stratum_se.shape == rs.stratum_log2fc.shape
    ldf = rs.to_long_df()
    for col in ("stratum", "gene", "log2fc", "se", "stat", "pval", "padj"):
        assert col in ldf.columns
    assert set(ldf["stratum"].unique()) == {"T_cell", "Mono"}
    rs.to_anndata(adata, key_added="isocline")
    assert "isocline" in adata.uns and "isocline_padj" in adata.var.columns


# ---------------------------------------------------------------------------
# ISO-04 (P0): n_threads= parameter (scoped!), Linux sched_getaffinity/cgroup
#              respect (taskset -c 0-3 -> pql_workers_c() <= 4), persistent law_mt
# ---------------------------------------------------------------------------
def test_iso04_n_threads_and_linux_affinity_quota():
    import isocline._backends as bk

    adata = _make_sc_adata(seed=404, D=6, cells_per_d=20, G=40)
    lib = bk._load_cpp_lib()
    w_before = lib.pql_workers_c()
    res1 = isocline.de(adata, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", n_threads=1, backend="cpp")
    res2 = isocline.de(adata, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", n_threads=2, backend="cpp")
    assert lib.pql_workers_c() == w_before, "n_threads leaked outside call scope!"
    np.testing.assert_allclose(res1.table["pval"].values, res2.table["pval"].values, rtol=0.0, atol=1e-12)

    # Also verify bulk(n_threads=...)
    C = np.asarray(adata.X[:12, :20].toarray(), dtype=float)
    meta = pd.DataFrame({"arm": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, ["ctrl", "case"])})
    rb = isocline.bulk(C, meta, "~ arm", "arm[T.case]", n_threads=2, backend="cpp")
    assert len(rb.table) == 20 and lib.pql_workers_c() == w_before

    # Subprocess with sched_setaffinity({0, 1, 2, 3}) and NO OMP_NUM_THREADS must report pql_workers_c() <= 4!
    if hasattr(os, "sched_setaffinity") and len(os.sched_getaffinity(0)) > 4:
        env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
        code = (
            "import os; cpus = sorted(os.sched_getaffinity(0))[:4]; os.sched_setaffinity(0, set(cpus)); "
            "from isocline import _backends as bk; print(bk._load_cpp_lib().pql_workers_c())"
        )
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
        assert int(out.splitlines()[-1]) <= 4, f"pql_workers_c() ignored CPU affinity mask of 4 CPUs: got {out}"


# ---------------------------------------------------------------------------
# ISO-05 (P0): temp_dir= AND zero-spill streaming fallback under read-only/tiny TMPDIR
# ---------------------------------------------------------------------------
def test_iso05_temp_dir_and_readonly_tmpdir_zero_spill_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("isocline.api.in_memory", lambda *a: None)  # memory is short
    adata = _make_sc_adata(seed=505, D=8, cells_per_d=40, G=120)
    h5 = tmp_path / "backed_iso05.h5ad"
    adata.write_h5ad(h5)

    # Reference run with normal temp_dir
    custom_tmp = tmp_path / "custom_spill"
    custom_tmp.mkdir()
    b_ref = ad.read_h5ad(h5, backed="r")
    try:
        r_ref = isocline.de(b_ref, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", temp_dir=custom_tmp, backend="cpp")
    finally:
        b_ref.file.close()

    # Now point TMPDIR to a strictly READ-ONLY directory AND force _has_disk_headroom -> False:
    # must stream cleanly with 0 bytes written to ro_tmp and exact 0.0 parity vs reference!
    import shutil as _sh
    from isocline import _windows as _win
    ro_tmp = tmp_path / "ro_tmp"
    ro_tmp.mkdir()
    os.chmod(ro_tmp, stat.S_IRUSR | stat.S_IXUSR)
    try:
        monkeypatch.setenv("TMPDIR", str(ro_tmp))
        # Simulate a tiny/full 0-byte-free /tmp quota (works identically under root Docker & non-root HPC!)
        monkeypatch.setattr(_win.shutil, "disk_usage", lambda _p: _sh._ntuple_diskusage(64 << 20, 64 << 20, 0))
        b_ro = ad.read_h5ad(h5, backed="r")
        try:
            r_ro = isocline.de(b_ro, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", temp_dir=ro_tmp, backend="cpp")
        finally:
            b_ro.file.close()
        assert list(ro_tmp.iterdir()) == [], "Wrote files into zero-headroom/read-only temp_dir!"
        np.testing.assert_allclose(r_ro.table["pval"].values, r_ref.table["pval"].values, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(r_ro.table["log2fc"].values, r_ref.table["log2fc"].values, rtol=0.0, atol=1e-12)
    finally:
        os.chmod(ro_tmp, 0o700)


# ---------------------------------------------------------------------------
# ISO-06 (P1): layer="raw" (adata.raw.X) in de(), layer= in meta_de(),
#              and actionable hint when scaled negative adata.X has raw counts!
# ---------------------------------------------------------------------------
def test_iso06_layer_raw_and_meta_de_layer_and_negative_x_hint():
    adata = _make_sc_adata(seed=606)
    r_direct = isocline.de(adata, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", backend="cpp")

    # Store raw counts in adata.raw and adata.layers["counts"], replace adata.X with z-scored negative matrix!
    adata_scaled = adata.copy()
    adata_scaled.raw = adata.copy()
    adata_scaled.layers["counts"] = adata.X.copy()
    X_dense = adata.X.toarray().astype(np.float32)
    adata_scaled.X = (X_dense - X_dense.mean(axis=0)) / np.maximum(X_dense.std(axis=0), 1.0)

    r_raw = isocline.de(adata_scaled, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", layer="raw", backend="cpp")
    np.testing.assert_allclose(r_raw.table["pval"].values, r_direct.table["pval"].values, rtol=0.0, atol=1e-12)

    with pytest.raises(ValueError, match="layer='counts'|layer='raw'"):
        isocline.de(adata_scaled, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", backend="cpp")

    # meta_de with layer="counts" on log1p-X AnnDatas
    s1 = _make_sc_adata(seed=607, D=8, cells_per_d=1, G=40)
    s2 = _make_sc_adata(seed=608, D=8, cells_per_d=1, G=40)
    s1.obs["donor"] = [f"S1_D{i}" for i in range(8)]
    s2.obs["donor"] = [f"S2_D{i}" for i in range(8)]
    for s in (s1, s2):
        s.layers["counts"] = s.X.copy()
        s.X = np.log1p(s.X.toarray())
    m = isocline.meta_de({"s1": s1, "s2": s2}, "donor", "~ arm", ("arm", "case", "ctrl"), layer="counts", backend="cpp")
    assert len(m.table) == 40 and int(m.table["measured"].max()) == 2


# ---------------------------------------------------------------------------
# ISO-07 (P1): AST Patsy covariate extraction (no false crash on obs['ctrl'])
#              + bulk() genes x samples transpose hint!
# ---------------------------------------------------------------------------
def test_iso07_ast_patsy_covariate_extraction_and_bulk_transpose_hint():
    adata = _make_sc_adata(seed=707)
    # Add an unrelated CELL-LEVEL obs column named 'ctrl' (matches Treatment(reference='ctrl') literal!)
    adata.obs["ctrl"] = np.arange(adata.n_obs) % 5
    res = isocline.de(
        adata,
        "donor",
        "~ C(arm, Treatment(reference='ctrl'))",
        ("arm", "case", "ctrl"),
        strata_key="cell_type",
        backend="cpp",
    )
    assert len(res.table) == adata.n_vars and np.isfinite(res.table["pval"]).all()

    # bulk() passed genes x samples (G=50, D=8) must emit actionable transpose hint!
    rg = np.random.default_rng(708)
    genes_by_samples = pd.DataFrame(
        rg.poisson(50.0, size=(50, 8)),
        index=[f"G{j}" for j in range(50)],
        columns=[f"S{i}" for i in range(8)],
    )
    meta = pd.DataFrame({"arm": pd.Categorical(["ctrl"] * 4 + ["case"] * 4, ["ctrl", "case"])}, index=[f"S{i}" for i in range(8)])
    with pytest.raises(ValueError, match="genes x samples|counts\\.T"):
        isocline.bulk(genes_by_samples, meta, "~ arm", "arm[T.case]", backend="cpp")


def test_td405_to_anndata_write_h5ad_roundtrip(tmp_path):
    """TD-405: res.to_anndata(adata) followed by adata.write_h5ad() and ad.read_h5ad() succeeds with zero IORegistryError."""
    rg = np.random.default_rng(405)
    N, G = 192, 35
    X = sp.csr_matrix(rg.poisson(3.0, (N, G)).astype(np.float32))
    obs = pd.DataFrame({"donor": [f"D{i//24}" for i in range(N)], "arm": pd.Categorical(["ctrl" if i < 96 else "case" for i in range(N)], ["ctrl", "case"]), "cell_type": ["T" if i % 2 == 0 else "B" for i in range(N)]})
    adata = ad.AnnData(X=X, obs=obs)
    res = isocline.de(adata, "donor", "~ arm", "arm[T.case]", strata_key="cell_type", backend="cpp")
    res.to_anndata(adata, key_added="isocline")
    h5 = tmp_path / "roundtrip_isocline.h5ad"
    adata.write_h5ad(h5)
    loaded = ad.read_h5ad(h5)
    assert "isocline" in loaded.uns
    assert "table" in loaded.uns["isocline"]
    assert "isocline_padj" in loaded.var.columns
    np.testing.assert_allclose(loaded.var["isocline_padj"].to_numpy(), res.table["padj"].to_numpy(), rtol=0.0, atol=1e-12)


def test_r2_b1_pct_expressed_ignores_explicit_zeros_and_duplicate_csr_indices():
    """Sparse abundance: pct_expressed on CSR with explicit zeros & duplicate indices matches dense ndarray to 0.0."""
    rg = np.random.default_rng(13011)
    N, G = 160, 40
    dense = rg.poisson(0.6, size=(N, G)).astype(np.float32)
    rows_e, cols_e, vals_e = [], [], []
    for i in range(N):
        for j in range(G):
            v = float(dense[i, j])
            if v > 0.0:
                if i % 2 == 0 and v >= 2.0:
                    rows_e.extend([i, i]); cols_e.extend([j, j]); vals_e.extend([1.0, v - 1.0])
                else:
                    rows_e.append(i); cols_e.append(j); vals_e.append(v)
            elif (i + j) % 3 == 0:
                rows_e.append(i); cols_e.append(j); vals_e.append(0.0)
    X_bad = sp.coo_matrix((np.array(vals_e, dtype=np.float32), (np.array(rows_e, dtype=np.int32), np.array(cols_e, dtype=np.int32))), shape=(N, G)).tocsr()
    X_cz = sp.coo_matrix((np.where(dense.ravel() > 0, dense.ravel(), 0.0).astype(np.float32),
                          (np.repeat(np.arange(N, dtype=np.int32), G), np.tile(np.arange(G, dtype=np.int32), N))), shape=(N, G)).tocsr()
    X_cz.sum_duplicates()
    assert X_cz.has_canonical_format and int(np.sum(X_cz.data == 0.0)) > 0

    obs = pd.DataFrame({
        "donor": [f"D{i // 20}" for i in range(N)],
        "arm": pd.Categorical(["ctrl" if i < N // 2 else "case" for i in range(N)], ["ctrl", "case"]),
        "ct": "T",
    })
    r_dense = isocline.de(ad.AnnData(X=dense.copy(), obs=obs.copy()), "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")
    r_cz    = isocline.de(ad.AnnData(X=X_cz, obs=obs.copy()), "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")
    r_dup   = isocline.de(ad.AnnData(X=X_bad, obs=obs.copy()), "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")
    assert np.max(np.abs(r_cz.table["pct_expressed"].to_numpy() - r_dense.table["pct_expressed"].to_numpy())) == 0.0
    assert np.max(np.abs(r_dup.table["pct_expressed"].to_numpy() - r_dense.table["pct_expressed"].to_numpy())) == 0.0
    assert X_cz.indices.flags.writeable and X_bad.indices.flags.writeable


def test_r2_b2_meta_de_rejects_within_study_many_to_one_links_and_multi_df_q_gt_1():
    """Meta-analysis guard: meta_de([res1, res2]) must NOT double-count within-study paralogs (n_studies <= len(studies)) and must raise clear ValueError on q > 1."""
    rg = np.random.default_rng(13012)
    D, G = 12, 24
    Y = rg.poisson(20.0, size=(D, G)).astype(np.float64)
    md2 = pd.DataFrame({"arm": pd.Categorical(["a"] * 6 + ["b"] * 6, ["a", "b"])}, index=[f"s{i}" for i in range(D)])
    r1 = isocline.bulk(Y, md2, "~ arm", "arm[T.b]", gene_names=[f"g{j}" for j in range(G)], backend="cpp")
    r2 = isocline.bulk(Y, md2, "~ arm", "arm[T.b]", gene_names=[f"g{j}" for j in range(G)], backend="cpp")
    with pytest.raises(ValueError, match="Within-study many-to-one"):
        isocline.meta_de({"s1": r1, "s2": r2}, links={("s1", "g0"): "L1", ("s1", "g1"): "L1", ("s2", "g0"): "L1"})

    md3 = pd.DataFrame({"arm": pd.Categorical(["a"] * 4 + ["b"] * 4 + ["c"] * 4, ["a", "b", "c"])}, index=[f"s{i}" for i in range(D)])
    rq1 = isocline.bulk(Y, md3, "~ arm", ["arm[T.b]", "arm[T.c]"], gene_names=[f"g{j}" for j in range(G)], backend="cpp")
    rq2 = isocline.bulk(Y, md3, "~ arm", ["arm[T.b]", "arm[T.c]"], gene_names=[f"g{j}" for j in range(G)], backend="cpp")
    with pytest.raises(ValueError, match="scalar \\(q == 1\\)"):
        isocline.meta_de([rq1, rq2])


def test_r2_b3_backed_h5ad_layer_raw_superset_and_reordered_parity(tmp_path):
    """Backed raw layer: de(adata_backed, layer='raw') works cleanly when adata.raw holds a superset/reordered var_names, matching in-memory to 0.0."""
    rg = np.random.default_rng(13013)
    N, G_raw = 160, 60
    X_raw = sp.csr_matrix(rg.poisson(1.5, size=(N, G_raw)).astype(np.float32))
    obs = pd.DataFrame({
        "donor": [f"D{i // 20}" for i in range(N)],
        "arm": pd.Categorical(["ctrl" if i < N // 2 else "case" for i in range(N)], ["ctrl", "case"]),
        "ct": "T",
    }, index=[f"c{i}" for i in range(N)])
    full = ad.AnnData(X=X_raw, obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(G_raw)]))
    sub_genes = [f"g{j}" for j in range(35, 5, -1)]
    sub = full[:, sub_genes].copy()
    sub.X = sp.csr_matrix(np.log1p(sub.X.toarray()).astype(np.float32))
    sub.raw = full
    h5 = tmp_path / "backed_raw_superset.h5ad"
    sub.write_h5ad(h5)

    r_mem = isocline.de(sub, "donor", "~ arm", "arm[T.case]", strata_key="ct", layer="raw", backend="cpp")
    b = ad.read_h5ad(h5, backed="r")
    try:
        r_bak = isocline.de(b, "donor", "~ arm", "arm[T.case]", strata_key="ct", layer="raw", backend="cpp")
    finally:
        b.file.close()
    assert list(r_bak.table["gene"]) == sub_genes
    assert np.max(np.abs(r_bak.table["pval"].to_numpy() - r_mem.table["pval"].to_numpy())) <= 1e-12
    assert np.max(np.abs(r_bak.table["pct_expressed"].to_numpy() - r_mem.table["pct_expressed"].to_numpy())) == 0.0


def test_r2_p2_stat_z_floor_strictly_continuous_across_1e_290():
    """Tail continuity: _stat_from_pval_and_wald is strictly continuous across p = 1e-290 when evidence=None."""
    from scipy import stats as _st
    from isocline.api import _stat_from_pval_and_wald
    p_hi = np.array([1.000001e-290])
    p_lo = np.array([1.0e-290])
    s_hi = float(_stat_from_pval_and_wald(p_hi, np.array([2.0]), np.array([1.0]), evidence=None)[0])
    s_lo = float(_stat_from_pval_and_wald(p_lo, np.array([2.0]), np.array([1.0]), evidence=None)[0])
    assert s_lo >= s_hi - 1e-6 and abs(s_lo - float(_st.norm.isf(0.5e-290))) < 1e-2


def test_r2_block4_persistent_pool_worker_reentrancy_no_deadlock(tmp_path):
    """PersistentPool re-entrancy: nested law_mt::run_chunks from PersistentPool worker tid>=1 must not deadlock, and exception unwind on tid==0 must leave the pool healthy."""
    import shutil as _sh, subprocess as _sp
    from pathlib import Path as _P
    gxx = _sh.which("g++")
    cpp_src = _P(__file__).resolve().parents[1] / "src/isocline/_core_cpp.cpp"
    if not gxx or not cpp_src.exists():
        return
    probe = tmp_path / "reent_probe.cpp"
    exe = tmp_path / "reent_probe"
    probe.write_text(
        f'#include <atomic>\n#include <cstdio>\n#include <cstdlib>\n#include <stdexcept>\n#include "{cpp_src}"\n'
        'int main() {\n'
        '    law_set_threads_c(4);\n'
        '    std::atomic<int> total{0};\n'
        '    law_mt::global_pool().run(4, [&](int tid) {\n'
        '        int s = 0;\n'
        '        law_mt::run_chunks(16, 2, [&](int64_t a, int64_t b) { s += (int)(b - a); });\n'
        '        if (s != 16) std::abort();\n'
        '        total.fetch_add(tid + 1);\n'
        '    });\n'
        '    if (total.load() != 10) std::abort();\n'
        '    bool caught = false;\n'
        '    try { law_mt::global_pool().run(4, [&](int tid) { if (tid == 0) throw std::runtime_error("e"); }); }\n'
        '    catch (const std::runtime_error&) { caught = true; }\n'
        '    if (!caught) std::abort();\n'
        '    std::atomic<int> ok{0};\n'
        '    law_mt::global_pool().run(4, [&](int) { ok.fetch_add(1); });\n'
        '    if (ok.load() != 4) std::abort();\n'
        '    std::printf("OK\\n");\n'
        '    return 0;\n'
        '}\n'
    )
    _sp.run([gxx, "-O2", "-std=c++17", "-pthread", "-Wno-unknown-pragmas", "-Wno-psabi", str(probe), "-o", str(exe)], check=True)
    rr = _sp.run([str(exe)], capture_output=True, text=True, timeout=10, check=True)
    assert "OK" in rr.stdout
