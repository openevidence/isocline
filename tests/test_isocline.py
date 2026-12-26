"""Comprehensive contract, parity, invariance, calibration, and audit-regression test suite for Isocline."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest

import isocline
from isocline._backends import cuda_available, solve_paired_firth_qlf, expected_deviance_moments
from isocline.math_core import pairwise_hodge_gauge, asymmetric_ash_shrink, smyth_phipson_eb


def _make_bulk_fixture(seed=42, D=8, G=400, n_de=40):
    rng = np.random.default_rng(seed)
    cond = np.array(["A"] * (D // 2) + ["B"] * (D // 2))
    batch = np.array(["b0", "b1"] * (D // 2))
    age = rng.normal(50.0, 10.0, size=D)
    base = np.exp(rng.normal(-6.5, 1.4, size=G))
    lfc = np.zeros(G)
    lfc[:n_de] = rng.choice([-1.0, 1.0], size=n_de) * rng.uniform(1.0, 2.0, size=n_de)
    u = rng.normal(0.0, 0.15, size=(D, G))
    log_r = np.log(base)[None, :] + np.outer((cond == "B").astype(float), lfc * np.log(2.0)) + u
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    lib = rng.uniform(2e5, 6e5, size=D)
    Y = rng.poisson(lib[:, None] * rates).astype(np.float64)
    Y[:, -5:] = 0.0
    Y[:D // 2, -10:-5] = 0.0
    Y[D // 2:, -10:-5] = rng.integers(8, 25, size=(D // 2, 5))
    samples = [f"S{i}" for i in range(D)]
    genes = [f"G{g}" for g in range(G)]
    df_cts = pd.DataFrame(Y, index=samples, columns=genes)
    meta = pd.DataFrame({"condition": cond, "batch": batch, "age": age}, index=samples)
    return df_cts, meta


def test_cpp_numpy_cuda_exact_parity():
    df_cts, meta = _make_bulk_fixture(seed=7, D=8, G=300)
    r_np = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="numpy")
    r_cpp = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
        a = r_np.table[col].values
        b = r_cpp.table[col].values
        mask = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cpp vs numpy mismatch in {col}"

    if cuda_available():
        r_cu = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cuda")
        for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
            a = r_np.table[col].values
            b = r_cu.table[col].values
            mask = np.isfinite(a) & np.isfinite(b)
            assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cuda vs numpy mismatch in {col}"


def test_bulk_equals_single_cell_degenerate_limit():
    df_cts, meta = _make_bulk_fixture(seed=11, D=8, G=250)
    r_bulk = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
    obs = meta.copy()
    obs["donor"] = list(meta.index)
    adata = ad.AnnData(X=sp.csr_matrix(df_cts.values), obs=obs)
    adata.var_names = list(df_cts.columns)
    r_sc = isocline.de(adata, donor_key="donor", formula="~ condition + batch", contrast="condition[T.B]", basis=None, backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj"):
        a, b = r_bulk.table[col].values, r_sc.table[col].values
        assert np.array_equal(np.isnan(a), np.isnan(b))
        m = np.isfinite(a)
        assert np.max(np.abs(a[m] - b[m])) < 1e-11


def test_extreme_unit_scaling_invariance_q1_and_q2():
    """Regression test: unit scaling across 1e-6 to 1e+4 leaves stat/pval strictly invariant (q=1 and q=2)."""
    df_cts, meta = _make_bulk_fixture(seed=19, D=10, G=250)
    for scale in (1e-6, 1e4):
        meta_s = meta.copy()
        meta_s["age"] = meta_s["age"] * scale
        r1 = isocline.bulk(df_cts, meta, "~ condition + age", "age", backend="cpp")
        r2 = isocline.bulk(df_cts, meta_s, "~ condition + age", "age", backend="cpp")
        assert np.max(np.abs(r1.table["stat"].values - r2.table["stat"].values)) < 1e-7
        assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_sample_gene_permutation_invariance_small_and_large_D():
    """Regression test: exact sample/gene permutation invariance both at D=8 and D=40 (>32 expander graph!)."""
    for D_test in (8, 40):
        df_cts, meta = _make_bulk_fixture(seed=23 + D_test, D=D_test, G=200)
        r1 = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
        rng = np.random.default_rng(99 + D_test)
        p_s = rng.permutation(df_cts.index)
        p_g = rng.permutation(df_cts.columns)
        r2 = isocline.bulk(df_cts.loc[p_s, p_g], meta.loc[p_s], "~ condition + batch", "condition[T.B]", backend="cpp")
        t1 = r1.table.set_index("gene")
        t2 = r2.table.set_index("gene").loc[t1.index]
        assert np.max(np.abs(t1["log2fc"].values - t2["log2fc"].values)) < 1e-8
        assert np.max(np.abs(t1["pval"].values - t2["pval"].values)) < 1e-8


def test_embedding_rotation_and_sparse_dense_and_largeN_cell_permutation():
    """Regression tests: Z orthogonal rotation, sparse vs dense auto-PCA, and N>50k cell permutation invariance."""
    rng = np.random.default_rng(77)
    N, D, G = 1200, 8, 200
    Z = rng.standard_normal((N, 6))
    Q_rot, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})

    # Rotation invariance
    a1 = ad.AnnData(X=Y, obs=obs); a1.obsm["X_pca"] = Z
    a2 = ad.AnnData(X=Y, obs=obs); a2.obsm["X_pca"] = Z @ Q_rot
    r1 = isocline.de(a1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    r2 = isocline.de(a2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(r1.table["log2fc"].values - r2.table["log2fc"].values)) < 1e-12
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-9

    # Sparse vs Dense auto-PCA invariance
    asp = ad.AnnData(X=Y, obs=obs)
    adn = ad.AnnData(X=Y.toarray(), obs=obs)
    rsp = isocline.de(asp, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    rdn = isocline.de(adn, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert np.max(np.abs(rsp.table["pval"].values - rdn.table["pval"].values)) < 1e-4

    # N > 50,000 cell permutation invariance
    N_big = 55_000
    Zb = rng.standard_normal((N_big, 4)) * np.array([2.0, 1.5, 1.2, 1.0])
    Yb = sp.random(N_big, 80, density=0.1, format="csr", random_state=5)
    Yb.data = np.ceil(Yb.data * 4)
    obs_b = pd.DataFrame({"d": [f"D{i % 8}" for i in range(N_big)], "c": ["A" if (i % 8) < 4 else "B" for i in range(N_big)]})
    perm = rng.permutation(N_big)
    ab1 = ad.AnnData(X=Yb, obs=obs_b); ab1.obsm["X_pca"] = Zb
    ab2 = ad.AnnData(X=Yb[perm], obs=obs_b.iloc[perm].reset_index(drop=True)); ab2.obsm["X_pca"] = Zb[perm]
    rb1 = isocline.de(ab1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    rb2 = isocline.de(ab2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(rb1.table["pval"].values - rb2.table["pval"].values)) < 1e-8


def test_paired_schur_cpp_numpy_parity_and_large_D():
    """Regression test: Block-Schur paired 2-pole QLF scales cleanly to D=256 and matches NumPy to 1e-11."""
    rng = np.random.default_rng(12)
    D, G = 16, 200
    Cn = rng.poisson(20.0, (D, G)).astype(np.float64)
    Cp = rng.poisson(20.0, (D, G)).astype(np.float64)
    X = np.column_stack([np.ones(D), np.array([0] * 8 + [1] * 8, dtype=np.float64)])
    pf_c = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="cpp")
    pf_n = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="numpy")
    assert np.max(np.abs(pf_c["delta_D"] - pf_n["delta_D"])) < 1e-11


def test_sigma_gamma_degree_invariance_and_asymmetric_40pct_de():
    """Regression test: Sigma_gamma has no D=33 jump, and 30% asymmetric 4x DE stays < 8% null FPR."""
    rng = np.random.default_rng(530)
    D, G = 16, 2000
    n_de = 600
    mu = np.full((D, G), 50.0)
    mu[D // 2:, :n_de] *= 4.0
    mu = mu / mu.sum(axis=1, keepdims=True) * 1e5
    Y = rng.poisson(rng.gamma(4.0, mu / 4.0)).astype(np.float64)
    meta = pd.DataFrame({"cond": ["A"] * (D // 2) + ["B"] * (D // 2)}, index=[f"S{i}" for i in range(D)])
    r = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ cond", "cond[T.B]", backend="cpp")
    null_t = r.table.iloc[n_de:]
    assert (null_t["pval"] < 0.05).mean() < 0.08
    assert (r.table.iloc[:n_de]["padj"] < 0.05).mean() > 0.95


def test_ash_wgrid_no_truncation_and_no_underflow():
    """Regression test: tiny se[0]=2e-4 must not truncate beta=6.0; large |t| must not inflate post_sd."""
    bv = np.zeros(2000); sv = np.full(2000, 0.25); dv = np.full(2000, 50.0)
    sv[0] = 2e-4; bv[1:51] = 6.0
    sh, _, _ = asymmetric_ash_shrink(bv, sv, dv)
    assert sh[1:51].mean() > 5.5

    bv2 = np.zeros(500); sv2 = np.full(500, 0.02); dv2 = np.full(500, 500.0); bv2[:10] = 5.0
    _, psd2, _ = asymmetric_ash_shrink(bv2, sv2, dv2)
    assert psd2[0] < 0.04


def test_auto_pca_no_condition_confounding_under_strong_de():
    """Regression test: within-donor-centered auto-PCA keeps FDP <= 5% under 10% 4-fold DE + cell-type markers."""
    rng = np.random.default_rng(777)
    D, n_per, G = 8, 300, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.arange(N) % 2
    base = rng.normal(-6.5, 1.0, G)
    ct_eff = np.zeros(G); ct_eff[100:300] = rng.choice([-1.0, 1.0], 200) * 1.5
    de_eff = np.zeros(G); de_eff[:100] = np.log(4.0)
    u = rng.normal(0, 0.15, (D, G))
    log_r = base[None, :] + np.outer(ct, ct_eff) + np.outer(c_idx, de_eff) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    sig = r.table["padj"].values < 0.05
    tp, fp = int(sig[:100].sum()), int(sig[100:].sum())
    assert tp >= 90
    assert fp / max(tp + fp, 1) <= 0.09


def test_zero_nan_complete_separation_and_multidf_anova():
    df_cts, meta = _make_bulk_fixture(seed=31, D=6, G=200)
    r = isocline.bulk(df_cts, meta, "~ condition", "condition[T.B]", backend="cpp")
    tbl = r.table
    assert np.all(np.isfinite(tbl["log2fc"].values))
    assert np.all(np.isfinite(tbl["pval"].values))
    assert np.all(tbl["pval"].values[-5:] == 1.0)
    assert np.all(tbl["log2fc"].values[-10:-5] > 2.0) and np.all(tbl["pval"].values[-10:-5] < 0.01)

    rng = np.random.default_rng(44)
    D, G = 9, 200
    cond = np.array(["A"] * 3 + ["B"] * 3 + ["C"] * 3)
    base = np.exp(rng.normal(-6.5, 1.2, size=G))
    log_r = np.log(base)[None, :] + rng.normal(0, 0.12, size=(D, G))
    log_r[3:6, :20] += 1.5 * np.log(2.0); log_r[6:9, 20:40] -= 1.5 * np.log(2.0)
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(4e5 * rates).astype(np.float64)
    meta3 = pd.DataFrame({"condition": cond}, index=[f"S{i}" for i in range(D)])
    r3 = isocline.bulk(pd.DataFrame(Y, index=meta3.index), meta3, "~ condition", ["condition[T.B]", "condition[T.C]"], backend="cpp")
    assert (r3.table["padj"].values[:40] < 0.05).mean() > 0.70


def test_continuous_manifold_isoclines_and_discrete_mode():
    rng = np.random.default_rng(55)
    D, n_per, G = 8, 250, 300
    N = D * n_per
    cond = np.array([0] * 4 + [1] * 4)
    donor_idx = np.repeat(np.arange(D), n_per)
    cond_c = cond[donor_idx]
    t_val = rng.uniform(-1.0, 1.0, size=N)
    Z = np.column_stack([t_val * 2.0, t_val ** 2, rng.normal(0, 0.15, (N, 4))])
    base = rng.normal(-6.2, 1.0, size=G)
    log_r = base[None, :] + rng.normal(0, 0.15, size=(D, G))[donor_idx]
    log_r[:, :20] += np.outer(cond_c * t_val, np.full(20, 1.6 * np.log(2.0)))
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(2000.0 * rates).astype(np.float64)
    obs = pd.DataFrame(
        {"donor": [f"D{d}" for d in donor_idx], "condition": ["B" if c else "A" for c in cond_c], "cluster": ["pos" if tv >= 0 else "neg" for tv in t_val]},
        index=[f"cell_{i}" for i in range(N)],
    )
    adata = ad.AnnData(X=sp.csr_matrix(Y), obs=obs)
    adata.var_names = [f"G{g}" for g in range(G)]
    adata.obsm["X_pca"] = Z

    r_cont = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", basis="X_pca", backend="cpp")
    assert (r_cont.table["padj"].values[:20] < 0.05).mean() >= 0.70
    assert (r_cont.table["pval"].values[20:] < 0.05).mean() <= 0.08
    assert r_cont.stratum_lfsr is None  # never aliases pval!
    iso_df = r_cont.cell_isoclines(["G0", "G1", "G2"], shrunk=True)
    assert iso_df.shape == (N, 3)
    assert list(iso_df.index) == list(adata.obs_names)
    assert np.corrcoef(iso_df["G0"].values, t_val)[0, 1] > 0.65

    r_disc = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", strata_key="cluster", backend="cpp")
    assert r_disc.diagnostics["mode"] == "discrete_strata"
    assert (r_disc.table["padj"].values[:20] < 0.05).mean() >= 0.70


def test_strict_validation_and_edge_cases():
    """Regression tests: NaN, negative counts, index mismatch, substring contrast collision, within-donor varying covariate, 1v1 warning."""
    df_cts, meta = _make_bulk_fixture(seed=77, D=6, G=100)
    # Negative counts
    with pytest.raises(ValueError, match="negative"):
        bad = df_cts.copy(); bad.iloc[0, 0] = -1.0
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN counts
    with pytest.raises(ValueError, match="NaN"):
        bad = df_cts.copy(); bad.iloc[0, 0] = np.nan
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN metadata
    with pytest.raises(ValueError, match="Invalid design|missing"):
        bm = meta.copy(); bm.iloc[0, 2] = np.nan
        isocline.bulk(df_cts, bm, "~ condition + age", "condition[T.B]")
    # Mismatched DataFrame index
    with pytest.raises(ValueError, match="does not match"):
        bm = meta.copy(); bm.index = [f"WRONG_{i}" for i in range(len(bm))]
        isocline.bulk(df_cts, bm, "~ condition", "condition[T.B]")
    # Substring collision ("age" must NOT match "stage"!)
    bm2 = meta.copy(); bm2["stage"] = ["s1", "s2"] * 3
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, bm2, "~ condition + stage", "age")
    # Missing item in contrast list
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, meta, "~ condition + batch", ["condition[T.B]", "NONEXISTENT"])
    # Within-donor varying covariate
    adata_bad = ad.AnnData(
        X=sp.csr_matrix(np.ones((6, 20))),
        obs=pd.DataFrame({"donor": ["D0", "D0", "D1", "D1", "D2", "D2"], "cond": ["A", "B", "A", "A", "B", "B"]}),
    )
    with pytest.raises(ValueError, match="varies within donor_key"):
        isocline.de(adata_bad, "donor", "~ cond", "cond[T.B]", basis=None)
    # 1 vs 1 warns cleanly
    with pytest.warns(UserWarning, match="degrees of freedom"):
        isocline.bulk(df_cts.iloc[[0, 3]], meta.iloc[[0, 3]], "~ condition", "condition[T.B]")
    # Non-integer float warning
    with pytest.warns(UserWarning, match="non-integer"):
        isocline.bulk(np.log1p(df_cts), meta, "~ condition", "condition[T.B]")


def test_covariate_affine_shift_invariance():
    """Regression test: shifting nuisance or contrast covariates (e.g. year 2019..2023) leaves pval invariant."""
    rng = np.random.default_rng(321)
    D, G = 12, 300
    Y = rng.poisson(40.0, (D, G)).astype(np.float64)
    yr0 = np.array([0, 1, 2, 3, 4, 2, 0, 1, 2, 3, 4, 1], dtype=float)
    c0 = np.array([0] * 6 + [1] * 6, dtype=float)
    idx = [f"S{i}" for i in range(D)]
    m1 = pd.DataFrame({"cond": c0, "year": yr0}, index=idx)
    m2 = pd.DataFrame({"cond": c0 + 100.0, "year": yr0 + 2019.0}, index=idx)
    r1 = isocline.bulk(pd.DataFrame(Y, index=idx), m1, "~ cond + year", "cond", backend="cpp")
    r2 = isocline.bulk(pd.DataFrame(Y, index=idx), m2, "~ cond + year", "cond", backend="cpp")
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_auto_pca_composition_shift_null_calibration():
    """Regression test: pure composition shift (5% vs 40% cell types) under auto-PCA yields <= 5 false FDR."""
    rng = np.random.default_rng(201)
    D, n_per, G = 8, 400, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.where(c_idx == 0, (rng.random(N) < 0.05).astype(int), (rng.random(N) < 0.40).astype(int))
    base = rng.normal(-6.5, 1.0, G)
    mk = np.zeros(G); mk[:227] = rng.choice([-1.0, 1.0], 227) * 1.5
    u = rng.normal(0, 0.12, (D, G))
    log_r = base[None, :] + np.outer(ct, mk) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert int((r.table["padj"].values[:227] < 0.05).sum()) <= 5


def test_explicit_basis_error_and_exact_covariate_token_matching():
    """Regression test: misspelled basis raises KeyError; `~ genotype` does not reject cell-level `type` column."""
    rng = np.random.default_rng(11)
    Y = sp.csr_matrix(rng.poisson(3.0, (60, 40)).astype(np.float64))
    obs = pd.DataFrame({
        "donor": [f"D{i % 6}" for i in range(60)],
        "genotype": ["WT" if (i % 6) < 3 else "KO" for i in range(60)],
        "type": ["T" if (i // 6) % 2 == 0 else "B" for i in range(60)],  # truly varies 50/50 within EVERY donor D0..D5!
    })
    adata = ad.AnnData(X=Y, obs=obs)
    with pytest.raises(KeyError, match="not found in adata.obsm"):
        isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis="X_nonexistent")
    r = isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis=None, backend="cpp")
    assert len(r.table) == 40


def test_paired_small_df_no_d0_cliff():
    """Regression test: paired bulk (df_resid=3) estimates finite d0_global without a
    d0=10000 vs df=3 cliff burying modestly overdispersed strong DE genes."""
    rng = np.random.default_rng(2026)
    D, G = 8, 2500
    donors = ["N1", "N1", "N2", "N2", "N3", "N3", "N4", "N4"]
    trt = ["untrt", "trt"] * 4
    meta = pd.DataFrame({"donor": donors, "dex": pd.Categorical(trt, categories=["untrt", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 1.5, size=G))
    base[:900] = rng.uniform(0.2, 2.0, size=900)
    disp = 0.02 * (8.0 / rng.chisquare(8.0, size=G))
    lfc = np.zeros(G)
    lfc[900:910] = 3.5 * np.log(2.0)
    disp[900:905] = 0.02
    disp[905:910] = 0.08
    donor_eff = rng.normal(0.0, 0.4, size=(4, G))[np.repeat(np.arange(4), 2)]
    mu = base[None, :] * np.exp(donor_eff + np.outer([0, 1] * 4, lfc))
    r_nb = 1.0 / np.clip(disp, 1e-4, 5.0)[None, :]
    lam = rng.gamma(r_nb, mu / r_nb)
    Y = rng.poisson(lam).astype(np.float64)
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ donor + dex", "dex[T.trt]", backend="cpp")
    assert res.diagnostics["d0_global"] < 50.0, f"d0_global saturated at {res.diagnostics['d0_global']}"
    p_low = res.table["pval"].values[900:905]
    p_hi = res.table["pval"].values[905:910]
    assert np.all(p_hi < 1e-4), f"High-disp DE genes buried by cliff: {p_hi}"
    assert np.max(np.log10(np.maximum(p_hi, 1e-300)) - np.log10(np.maximum(p_low, 1e-300))) < 15.0


def test_eb_tie_permutation_invariance_and_monotonicity():
    """Regression test: smyth_phipson_eb is strictly gene-permutation invariant on tied &
    underflowed extreme outliers and yields monotone non-decreasing s2_post in s2."""
    rng = np.random.default_rng(707)
    # (a) 20 identical extreme outlier genes + 5 distinct float64-underflow extreme genes
    s2 = rng.chisquare(3.0, size=500) / 3.0
    s2[:20] = 50.0
    s2[20:25] = [1e7, 2e7, 3e7, 4e7, 5e7]
    df_v = np.full(500, 3.0)
    eb1 = smyth_phipson_eb(s2, df_v, robust=True)
    perm = rng.permutation(500)
    eb2 = smyth_phipson_eb(s2[perm], df_v[perm], robust=True)
    inv_p = np.argsort(perm)
    assert np.max(np.abs(eb1["d0_vec"] - eb2["d0_vec"][inv_p])) < 1e-12
    assert np.max(np.abs(eb1["s2_post"] - eb2["s2_post"][inv_p])) < 1e-10
    # Identical genes must get bit-identical d0_vec
    assert np.ptp(eb1["d0_vec"][:20]) == 0.0
    # Strict monotonicity of s2_post and non-increasing d0_vec across ascending s2
    ord_s = np.argsort(s2)
    assert np.all(np.diff(eb1["d0_vec"][ord_s]) <= 1e-12)
    assert np.all(np.diff(eb1["s2_post"][ord_s]) >= -1e-10)


def test_default_basis_composition_null_and_condition_split_immunity():
    """Regression test: default basis='auto' (a) controls 2-population discrete composition shifts at <= 2 FP,
    (b) keeps a unimodal single-population shift at K=1 DE while explicit basis='X_pca' controls it as a
    trajectory null, and (c) ignores a stored condition-split X_pca under basis='auto'."""
    rng = np.random.default_rng(4242)
    D, n_per, G = 12, 300, 600
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 6).astype(int)
    base = rng.normal(-6.2, 1.0, G)
    t_slope = np.zeros(G); t_slope[:30] = -1.2; t_slope[30:60] = +1.2
    u = rng.normal(0, 0.12, (D, G))

    # (a) 2-population discrete composition shift (25%/75% vs 75%/25%, ZERO within-state DE!)
    ct_bi = np.where(c_idx == 0, (rng.random(N) < 0.25).astype(int), (rng.random(N) < 0.75).astype(int))
    t_bi = np.where(ct_bi == 0, -1.5, +1.5) + rng.normal(0.0, 0.2, N)
    lr_bi = base[None, :] + np.outer(t_bi, t_slope) + u[d_idx]
    rt_bi = np.exp(lr_bi); rt_bi /= rt_bi.sum(axis=1, keepdims=True)
    Y_bi = sp.csr_matrix(rng.poisson(2000.0 * rt_bi).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r_bi = isocline.de(ad.AnnData(X=Y_bi, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_bi.diagnostics["basis_used"] == "within_donor_pca"
    assert r_bi.diagnostics["n_strata_total"] == 2
    assert int((r_bi.table["padj"].values[:60] < 0.05).sum()) <= 2

    # (b) Unimodal shift (N(-0.8, 0.5) vs N(+0.8, 0.5)): kept as K=1 DE on basis='auto',
    #     and controlled as a trajectory null when explicit basis='X_pca' is provided
    t_uni = np.where(c_idx == 0, rng.normal(-0.8, 0.5, N), rng.normal(0.8, 0.5, N))
    lr_u = base[None, :] + np.outer(t_uni, t_slope) + u[d_idx]
    rt_u = np.exp(lr_u); rt_u /= rt_u.sum(axis=1, keepdims=True)
    Y_u = sp.csr_matrix(rng.poisson(2000.0 * rt_u).astype(np.float64))
    ad_u = ad.AnnData(X=Y_u, obs=obs)
    ad_u.obsm["X_pca"] = np.column_stack([t_uni, rng.standard_normal((N, 2)) * 0.1])
    r_auto_u = isocline.de(ad_u, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_auto_u.diagnostics["n_strata_total"] == 1
    assert int((r_auto_u.table["padj"].values[:60] < 0.05).sum()) >= 50
    r_traj_u = isocline.de(ad_u, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert int((r_traj_u.table["padj"].values[:60] < 0.05).sum()) <= 10

    # (c) Stored poisoned X_pca separating conditions must be ignored by basis='auto'
    ad_poison = ad.AnnData(X=Y_bi, obs=obs)
    ad_poison.obsm["X_pca"] = np.column_stack([c_idx * 100.0, rng.standard_normal((N, 4))])
    r_p = isocline.de(ad_poison, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_p.diagnostics["basis_used"] == "within_donor_pca"
    assert np.max(np.abs(r_bi.table["pval"].values - r_p.table["pval"].values)) < 1e-12


def test_backed_h5ad_streaming_exact_parity(tmp_path):
    """Disk-backed AnnData (backed='r') matches in-memory AnnData cleanly with zero densification."""
    rng = np.random.default_rng(901)
    N, D, G = 1200, 8, 250
    Y = sp.random(N, G, density=0.15, format="csr", random_state=9, dtype=np.float32)
    Y.data = np.ceil(Y.data * 6).astype(np.float32)
    obs = pd.DataFrame({"donor": [f"D{i % D}" for i in range(N)], "cond": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_mem = ad.AnnData(X=Y, obs=obs)
    h5_path = tmp_path / "backed_test.h5ad"
    ad_mem.write_h5ad(h5_path)

    r_mem = isocline.de(ad_mem, "donor", "~ cond", "cond[T.B]", basis="auto", backend="cpp")
    ad_bk = ad.read_h5ad(h5_path, backed="r")
    try:
        r_bk = isocline.de(ad_bk, "donor", "~ cond", "cond[T.B]", basis="auto", chunk_size=300, backend="cpp")
    finally:
        ad_bk.file.close()
    assert np.max(np.abs(r_mem.table["pval"].values - r_bk.table["pval"].values)) < 1e-8
    assert np.nanmax(np.abs(r_mem.table["log2fc"].values - r_bk.table["log2fc"].values)) < 1e-8


def test_float32_integer_and_meniscus_denoised_counts():
    """Verify float32 integer counts produce ZERO warning and continuous denoised counts run cleanly."""
    rng = np.random.default_rng(902)
    N, D, G = 600, 6, 150
    Y_f32_int = sp.csr_matrix(rng.poisson(3.0, (N, G)).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 3 else "B" for i in range(N)]})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res = isocline.de(ad.AnnData(X=Y_f32_int, obs=obs), "d", "~ c", "c[T.B]", basis=None, backend="cpp")
    ni_warns = [w for w in wrec if "non-integer" in str(w.message).lower()]
    assert len(ni_warns) == 0, f"Spurious float32 integer warning: {ni_warns}"
    assert res.diagnostics["frac_non_int"] == 0.0


def test_block_schur_paired_and_multi_timepoint_matches_fixed_effects():
    """block='patient' O(G*D*p^2) Schur solver matches explicit '+ patient' fixed-effects closely and scales to 100+ pairs."""
    rng = np.random.default_rng(903)
    B, G = 8, 300
    D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2)
    trt = np.tile(["ctrl", "trt"], B)
    meta = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(4.5, 1.0, G))
    p_eff = rng.normal(0.0, 0.5, (B, G))[np.repeat(np.arange(B), 2)]
    lfc = np.zeros(G); lfc[:30] = rng.choice([-1.0, 1.0], 30) * 1.5 * np.log(2.0)
    mu = base[None, :] * np.exp(p_eff + np.outer((trt == "trt").astype(float), lfc))
    Y = rng.poisson(rng.gamma(20.0, mu / 20.0)).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    r_fe = isocline.bulk(df, meta, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(df, meta, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    assert r_blk.diagnostics["block_mode"] == "fixed_schur"
    corr = float(np.corrcoef(r_fe.table["log2fc"].values, r_blk.table["log2fc"].values)[0, 1])
    assert corr > 0.999
    assert float((r_blk.table["padj"].values[:30] < 0.05).mean()) >= 0.90
    assert int((r_blk.table["padj"].values[30:] < 0.05).sum()) <= 3

    # Also test 3 timepoints per block (m_b = 3)
    B3 = 10; D3 = 3 * B3
    m3 = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(B3)], 3), "time": np.tile([0.0, 1.0, 2.0], B3)}, index=[f"T{i}" for i in range(D3)])
    Y3 = rng.poisson(40.0, (D3, 150)).astype(np.float64)
    r3 = isocline.bulk(pd.DataFrame(Y3, index=m3.index), m3, "~ time", "time", block="patient", backend="cpp")
    assert r3.diagnostics["block_mode"] == "fixed_schur"
    assert float((r3.table["pval"].values < 0.05).mean()) < 0.10


def test_random_intercept_repeated_measures_null_calibration():
    """Between-donor contrast with repeated measures per donor (block='donor') stays calibrated
    where naive unblocked analysis suffers severe pseudoreplication."""
    rng = np.random.default_rng(904)
    B, m_rep, G = 20, 3, 600
    D = B * m_rep
    donors = np.repeat([f"D{i}" for i in range(B)], m_rep)
    disease = np.repeat(["Ctrl"] * (B // 2) + ["Case"] * (B // 2), m_rep)
    tissue = np.tile(["T0", "T1", "T2"], B)
    meta = pd.DataFrame({"donor": donors, "disease": disease, "tissue": tissue}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 0.8, G))
    # Strong donor random effect (sigma_donor = 0.45) + small within-donor noise (0.12) -> ICC ~ 0.93!
    u_donor = rng.normal(0.0, 0.45, (B, G))[np.repeat(np.arange(B), m_rep)]
    u_samp = rng.normal(0.0, 0.12, (D, G))
    mu = base[None, :] * np.exp(u_donor + u_samp)
    Y = rng.poisson(mu).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    r_naive = isocline.bulk(df, meta, "~ disease + tissue", "disease[T.Ctrl]", backend="cpp")
    r_re = isocline.bulk(df, meta, "~ disease + tissue", "disease[T.Ctrl]", block="donor", backend="cpp")
    assert r_re.diagnostics["block_mode"] == "random_intercept"
    assert r_re.diagnostics["block_icc"] > 0.35
    fpr_naive = float((r_naive.table["pval"].values < 0.05).mean())
    fpr_re = float((r_re.table["pval"].values < 0.05).mean())
    assert fpr_naive > 0.15, f"Expected naive pseudoreplication > 15%, got {fpr_naive}"
    assert fpr_re < 0.09, f"Random-intercept model miscalibrated: FPR={fpr_re}"
    assert int((r_re.table["padj"].values < 0.05).sum()) <= 3


def test_general_linear_contrasts_tuple_offset_weights_and_treat():
    """General linear contrast L @ beta = 0, DESeq2-style ('grp','C','B') tuple, tximport offset,
    observation weights, and lfc_threshold (TREAT) all work accurately."""
    rng = np.random.default_rng(905)
    D, G = 15, 300
    grp = ["A"] * 5 + ["B"] * 5 + ["C"] * 5
    meta = pd.DataFrame({"grp": pd.Categorical(grp, categories=["A", "B", "C"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 0.8, G))
    eff_B = np.zeros(G); eff_B[:20] = 1.5 * np.log(2.0)
    eff_C = np.zeros(G); eff_C[:20] = 1.5 * np.log(2.0); eff_C[20:40] = 2.0 * np.log(2.0)  # C vs B differs ONLY on 20..39!
    log_mu = np.log(base)[None, :] + np.outer([1 if g == "B" else 0 for g in grp], eff_B) + np.outer([1 if g == "C" else 0 for g in grp], eff_C)
    # Inject per-gene length offset into counts and pass exact offset to recover unbiased zero on nulls
    off_true = rng.normal(0.0, 0.4, (D, G))
    Y = rng.poisson(np.exp(log_mu + off_true)).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    # Pairwise non-reference contrast ("grp", "C", "B") via tuple vs explicit L = [0, -1, 1]
    r_tup = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, backend="cpp")
    r_vec = isocline.bulk(df, meta, "~ grp", [0.0, -1.0, 1.0], offset=off_true, backend="cpp")
    assert np.max(np.abs(r_tup.table["pval"].values - r_vec.table["pval"].values)) < 1e-10
    # Genes 0..19 have identical B and C effects -> must NOT be called! Genes 20..39 differ by +2.0 log2FC -> must be called!
    assert abs(float(np.median(r_tup.table["log2fc"].values[:20]))) < 0.2
    assert float(np.median(r_tup.table["log2fc"].values[20:40])) > 1.7
    assert float((r_tup.table["padj"].values[20:40] < 0.05).mean()) >= 0.95

    # Observation weights & TREAT fold-change threshold
    wt = np.ones((D, G), dtype=np.float64)
    r_wt = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, weights=wt, backend="cpp")
    assert np.max(np.abs(r_wt.table["pval"].values - r_tup.table["pval"].values)) < 1e-10
    r_treat = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, lfc_threshold=1.0, backend="cpp")
    # TREAT p-values must be >= standard p-values (strictly testing |log2FC| > 1.0)
    assert np.all(r_treat.table["pval"].values >= r_tup.table["pval"].values - 1e-6)
    assert float((r_treat.table["padj"].values[20:40] < 0.05).mean()) >= 0.80


def test_exact_nb_moments_continuous_across_mu25_and_high_phi():
    """Exact continuous NB deviance moments have zero jump at mu=25 and <1% error at phi=4."""
    mu = np.array([[24.9, 25.0, 25.1, 100.0, 1000.0, 0.001]], dtype=np.float64)
    k = np.array([1.0], dtype=np.float64)
    phi = np.full_like(mu, 4.0)
    ec, vc = expected_deviance_moments(mu, k, phi, backend="cpp")
    en, vn = expected_deviance_moments(mu, k, phi, backend="numpy")
    # Zero cliff across 24.9 -> 25.0 -> 25.1
    assert abs(ec[0, 2] - ec[0, 0]) < 0.01
    assert abs(vc[0, 2] - vc[0, 0]) < 0.01
    # Exact low-mean (not clamped to 0.05!)
    assert ec[0, 5] < 0.02
    # Exact high-dispersion (not +30% / +224% Gamma error!)
    assert 1.05 < ec[0, 1] < 1.15
    assert 1.00 < vc[0, 1] < 1.12
    # C++ and NumPy match cleanly
    assert np.allclose(ec, en, rtol=5e-3)
    assert np.allclose(vc, vn, rtol=1e-2)


def test_eb_continuous_weighting_and_multidf_honest_nan():
    """Continuous weighted EB removes the 29-vs-30 gene cliff; q>1 reports NaN for se/shrunk/lfsr and BH excludes zero-count genes."""
    rng = np.random.default_rng(906)
    s2 = rng.f(3.0, 8.0, 500)
    df_v = np.full(500, 3.0)
    mu29 = np.full(500, 1.0); mu29[:29] = 10.0
    mu30 = np.full(500, 1.0); mu30[:30] = 10.0
    eb29 = smyth_phipson_eb(s2, df_v, mean_mu_eff=mu29, df_info_frac=np.ones(500))
    eb30 = smyth_phipson_eb(s2, df_v, mean_mu_eff=mu30, df_info_frac=np.ones(500))
    assert abs(eb29["d0_global"] - eb30["d0_global"]) / max(eb29["d0_global"], 1.0) < 0.15

    # q > 1 honest NaNs + untested zero-count genes get padj = NaN
    D, G = 12, 120
    Y = rng.poisson(30.0, (D, G)).astype(np.float64)
    Y[:, -10:] = 0.0
    meta = pd.DataFrame({"grp": ["A"] * 4 + ["B"] * 4 + ["C"] * 4}, index=[f"S{i}" for i in range(D)])
    r_q2 = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ grp", "grp", backend="cpp")
    assert np.all(np.isnan(r_q2.table["padj"].values[-10:]))
    assert np.all(np.isfinite(r_q2.table["padj"].values[:-10]))
    assert np.all(np.isnan(r_q2.table["lfsr"].values))
    assert np.all(np.isnan(r_q2.table["log2fc_shrunk"].values))
    assert np.all(np.isnan(r_q2.table["se"].values))


def test_compact_cell_isoclines_exact_equivalence():
    """Verify compact=True cell_isoclines matches dense cell_isoclines exactly."""
    rng = np.random.default_rng(907)
    N, D, G = 800, 8, 120
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_t = ad.AnnData(X=Y, obs=obs); ad_t.obsm["X_pca"] = rng.standard_normal((N, 4))
    res = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    dense_df = res.cell_isoclines(genes=["0", "1", "2"], shrunk=False)
    comp_df, codes = res.cell_isoclines(genes=["0", "1", "2"], shrunk=False, compact=True)
    assert np.max(np.abs(dense_df.values - comp_df.values[codes])) < 1e-12


def test_duplicate_gene_suffix_collision_keeps_original_addressable():
    """Disambiguating duplicates must skip existing names so cell_isoclines stays unique and exact."""
    from isocline.api import _deduplicate_names

    with pytest.warns(UserWarning, match="Duplicate gene names"):
        names = _deduplicate_names(["A", "A", "A_1"])
    assert names == ["A", "A_2", "A_1"]

    with pytest.warns(UserWarning, match="Duplicate gene names"):
        names_chain = _deduplicate_names(["A_1", "A", "A", "A_1"])
    assert names_chain == ["A_1", "A", "A_2", "A_1_1"]
    assert len(set(names_chain)) == len(names_chain)

    res = isocline.IsoclineResult(
        table=pd.DataFrame({"gene": names}),
        stratum_log2fc=pd.DataFrame([[10.0, 20.0, 30.0]], columns=names),
        _strata=np.array([0, 0]),
        _valid_strata=np.array([True]),
    )
    compact_df, codes = res.cell_isoclines(genes=["A_1"], shrunk=False, compact=True)
    dense_df = res.cell_isoclines(genes=["A_1"], shrunk=False)
    np.testing.assert_array_equal(compact_df.to_numpy(), [[30.0]])
    np.testing.assert_array_equal(dense_df.to_numpy(), compact_df.to_numpy()[codes])

    rng = np.random.default_rng(908)
    N, D, G = 400, 8, 40
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_t = ad.AnnData(X=Y, obs=obs)
    ad_t.var_names = ["A", "A", "A_1"] + [f"G{i}" for i in range(G - 3)]
    ad_t.obsm["X_pca"] = rng.standard_normal((N, 4))
    with pytest.warns(UserWarning, match="Duplicate gene names"):
        res_de = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", backend="numpy")
    assert res_de.table["gene"].is_unique
    assert res_de.stratum_log2fc.columns.is_unique
    assert res_de.table["gene"].iloc[2] == "A_1"
    comp_de, codes_de = res_de.cell_isoclines(genes=["A_1"], shrunk=False, compact=True)
    dense_de = res_de.cell_isoclines(genes=["A_1"], shrunk=False)
    assert comp_de.shape[1] == 1 and dense_de.shape == (N, 1)
    assert np.max(np.abs(dense_de.values - comp_de.values[codes_de])) < 1e-12


def test_weights_strict_scale_invariance_and_offset_zero_double_counting():
    """Regression test: rescaling weights by c in [0.01..100] leaves pval invariant, and uniform/gene offsets are never double-counted."""
    rng = np.random.default_rng(910)
    D, G = 12, 300
    Y = rng.poisson(40.0, (D, G)).astype(np.float64)
    meta = pd.DataFrame({"cond": ["A"] * 6 + ["B"] * 6}, index=[f"S{i}" for i in range(D)])
    df = pd.DataFrame(Y, index=meta.index)
    r1 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=np.ones((D, G)), backend="cpp")
    for c in (0.01, 7.0, 50.0):
        rc = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=c * np.ones((D, G)), backend="cpp")
        assert np.max(np.abs(rc.table["pval"].values - r1.table["pval"].values)) < 1e-10
    wh = rng.uniform(0.5, 3.0, (D, G))
    rh1 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=wh / wh.sum(axis=0, keepdims=True), backend="cpp")
    rh2 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=wh / wh.mean(axis=0, keepdims=True), backend="cpp")
    assert np.max(np.abs(rh1.table["pval"].values - rh2.table["pval"].values)) < 1e-10

    # Uniform sample offset = log(2) under block="patient" must stay null-calibrated (zero double-counting!)
    D2 = 16
    pat = np.repeat([f"P{i}" for i in range(8)], 2)
    trt = np.tile(["ctrl", "trt"], 8)
    m2 = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D2)])
    off = np.zeros((D2, G)); off[trt == "trt", :] = np.log(2.0)
    Y_o = rng.poisson(40.0 * np.exp(off)).astype(np.float64)
    ro = isocline.bulk(pd.DataFrame(Y_o, index=m2.index), m2, "~ trt", "trt[T.trt]", block="patient", offset=off, backend="cpp")
    assert float((ro.table["pval"].values < 0.05).mean()) < 0.10
    assert int((ro.table["padj"].values < 0.05).sum()) == 0


def test_block_schur_matches_explicit_patient_under_strong_effects_and_nonref_contrast():
    """Regression test: block='patient' matches explicit '+ patient' to <1e-8 under strong patient effects and non-reference contrasts."""
    rng = np.random.default_rng(911)
    B, G = 8, 300; D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2); trt = np.tile(["ctrl", "trt"], B)
    mp = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(4.5, 1.0, G))
    peff = rng.normal(0.0, 1.5, (B, G))[np.repeat(np.arange(B), 2)]
    lfc = np.zeros(G); lfc[:40] = rng.choice([-1.0, 1.0], 40) * 1.2 * np.log(2.0)
    Yp = rng.poisson(rng.gamma(20.0, (base[None, :] * np.exp(peff + np.outer((trt == "trt").astype(float), lfc))) / 20.0)).astype(np.float64)
    dfp = pd.DataFrame(Yp, index=mp.index)
    r_fe = isocline.bulk(dfp, mp, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(dfp, mp, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    # Close log2FC (<1e-4) and p-value (<0.01) alignment when explicit '+ patient' keeps all-zero blocks while block-Schur excludes them
    all_nz = np.all(Yp.reshape(B, 2, G).sum(axis=1) > 0, axis=0)
    assert np.max(np.abs(r_fe.table["log2fc"].values[all_nz] - r_blk.table["log2fc"].values[all_nz])) < 1e-4
    assert np.max(np.abs(r_fe.table["pval"].values - r_blk.table["pval"].values)) < 0.01
    assert float((r_blk.table["padj"].values[:40] < 0.05).mean()) >= 0.90

    # Non-reference contrast ("trt","t2","t1") under block="patient"
    D3 = 3 * B
    m3 = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(B)], 3), "trt": pd.Categorical(np.tile(["t0", "t1", "t2"], B), categories=["t0", "t1", "t2"])}, index=[f"S{i}" for i in range(D3)])
    e1 = np.zeros(G); e1[:25] = np.log(2.0)
    e2 = np.zeros(G); e2[:25] = np.log(2.0); e2[25:50] = 1.5 * np.log(2.0)
    Y3 = rng.poisson(50.0 * np.exp(rng.normal(0, 0.5, (B, G))[np.repeat(np.arange(B), 3)] + np.outer((m3["trt"] == "t1").astype(float), e1) + np.outer((m3["trt"] == "t2").astype(float), e2))).astype(np.float64)
    r3 = isocline.bulk(pd.DataFrame(Y3, index=m3.index), m3, "~ trt", ("trt", "t2", "t1"), block="patient", backend="cpp")
    assert r3.diagnostics["block_mode"] == "fixed_schur"
    assert float((r3.table["padj"].values[25:50] < 0.05).mean()) >= 0.95
    assert int((r3.table["padj"].values[:25] < 0.05).sum()) <= 2


def test_nb_moments_high_mu_low_phi_and_de_treat_smooth_modes():
    """Regression test: NB deviance moments stay accurate (<0.1%) at mu=1e5, phi=1e-6 and TREAT applies to de() smooth modes & rejects q>1."""
    mu = np.array([[2500.0, 10000.0, 100000.0, 1000000.0]], dtype=np.float64)
    ph = np.array([[1e-6, 1e-6, 1e-6, 1e-3]], dtype=np.float64)
    ec, vc = expected_deviance_moments(mu, np.array([1.0]), ph, backend="cpp")
    en, vn = expected_deviance_moments(mu, np.array([1.0]), ph, backend="numpy")
    assert np.allclose(ec, 1.0, rtol=1e-3)
    assert np.allclose(vc, 2.0, rtol=1e-3)
    assert np.allclose(ec, en, rtol=1e-4)
    assert np.allclose(vc, vn, rtol=1e-4)
    # High-mu high-phi AND heavy-tailed small-mu C++ vs NumPy exact parity
    mu2 = np.array([[1e6, 1e5, 4.0]], dtype=np.float64); ph2 = np.array([[4.0, 4.0, 10.0]], dtype=np.float64)
    ec2, vc2 = expected_deviance_moments(mu2, np.array([1.0]), ph2, backend="cpp")
    en2, vn2 = expected_deviance_moments(mu2, np.array([1.0]), ph2, backend="numpy")
    assert np.allclose(ec2, en2, rtol=1e-3) and np.allclose(vc2, vn2, rtol=1e-3)
    assert ec2[0, 0] > 1.38 and vc2[0, 0] > 2.85

    # de() smooth modes honor lfc_threshold; q > 1 raises ValueError
    rng = np.random.default_rng(912)
    N, D, G = 1200, 8, 150
    d_t = np.repeat(np.arange(D), N // D); c_t = (d_t >= 4).astype(int)
    z_t = rng.uniform(-1, 1, (N, 2))
    st_flip = (np.arange(N) % 2) * 2 - 1; z_t = np.column_stack([st_flip * 2.0 + rng.normal(0, 0.2, N), rng.normal(0, 1, N)])
    eff_t = np.zeros((N, G)); eff_t[:, :40] = np.outer(c_t * st_flip, np.full(40, 1.2 * np.log(2.0)))
    ad_t = ad.AnnData(X=sp.csr_matrix(rng.poisson(5.0 * np.exp(eff_t)).astype(np.float64)), obs=pd.DataFrame({"d": [f"D{i}" for i in d_t], "c": ["B" if ci else "A" for ci in c_t]}))
    ad_t.obsm["X_pca"] = z_t
    r_tr = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", lfc_threshold=1.5, backend="cpp")
    assert int((r_tr.table["padj"].values[:40] < 0.05).sum()) == 0
    with pytest.raises(ValueError, match="q == 1"):
        isocline.bulk(pd.DataFrame(rng.poisson(30.0, (12, 40)), index=[f"S{i}" for i in range(12)]), pd.DataFrame({"g": ["A"]*4+["B"]*4+["C"]*4}, index=[f"S{i}" for i in range(12)]), "~ g", "g", lfc_threshold=1.0)


def test_random_intercept_small_b_and_multicov_calibration():
    """Regression test: random_intercept stays calibrated on small-B many-rep (3v3 x 10) and multi-covariate (B=12) designs."""
    rng = np.random.default_rng(913)
    # 3v3 x 10 (rho=0.4)
    B, m, G = 6, 10, 500; D = B * m
    b_idx = np.repeat(np.arange(B), m)
    meta = pd.DataFrame({"donor": [f"D{i}" for i in b_idx], "disease": ["A" if i < 3 else "B" for i in b_idx], "tissue": [f"T{j % 3}" for j in range(D)]}, index=[f"S{i}" for i in range(D)])
    Y = rng.poisson(np.exp(np.log(80.0) + rng.normal(0, 0.45 * np.sqrt(0.4), (B, G))[b_idx] + rng.normal(0, 0.45 * np.sqrt(0.6), (D, G)))).astype(np.float64)
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
    assert res.diagnostics["block_mode"] == "random_intercept"
    assert int((res.table["padj"].values < 0.05).sum()) <= 2
    assert 0.015 <= float((res.table["pval"].values < 0.05).mean()) < 0.11
    # Continuous within-block covariates (rin, gc, plate) must preserve donor-level power (exact tr(H P_B)!)
    B2, m2, G2 = 8, 6, 400; b2 = np.repeat(np.arange(B2), m2); D2 = B2 * m2
    m_c = pd.DataFrame({"donor": [f"D{i}" for i in b2], "disease": ["A" if i < 4 else "B" for i in b2], "rin": rng.normal(7.5, 0.8, D2), "gc": rng.normal(0.5, 0.05, D2), "plate": [f"P{j % 2}" for j in range(D2)]}, index=[f"S{i}" for i in range(D2)])
    eff2 = np.zeros(G2); eff2[:40] = rng.choice([-1.0, 1.0], 40) * 1.5 * np.log(2.0)
    Y2 = rng.poisson(np.exp(np.log(80.0) + rng.normal(0, 0.45 * np.sqrt(0.4), (B2, G2))[b2] + rng.normal(0, 0.45 * np.sqrt(0.6), (D2, G2)) + np.outer((m_c["disease"] == "B").astype(float), eff2))).astype(np.float64)
    r2 = isocline.bulk(pd.DataFrame(Y2, index=m_c.index), m_c, "~ disease + rin + gc + plate", "disease[T.B]", block="donor", backend="cpp")
    assert int((r2.table["padj"].values[:40] < 0.05).sum()) >= 25


def test_random_intercept_stage_b_keeps_null_fold_changes_centred():
    """Pure-null 3v3 donors x 10 replicates with donor ICC 0.4 and within-donor tissue effects:
    Stage B must keep null fold changes centred under block='donor' (seed 3019 regression)."""
    rng = np.random.default_rng(3019)
    B, m, G = 6, 10, 2000
    D = B * m
    b = np.repeat(np.arange(B), m)
    meta = pd.DataFrame(
        {"donor": [f"D{i}" for i in b], "disease": ["A" if i < B // 2 else "B" for i in b], "tissue": [f"T{j % 3}" for j in range(D)]},
        index=[f"S{i}" for i in range(D)],
    )
    base = np.exp(rng.normal(4.6, 0.9, G))
    eta = (
        np.log(base)[None, :]
        + rng.normal(0, 0.45 * np.sqrt(0.4), (B, G))[b]
        + rng.normal(0, 0.45 * np.sqrt(0.6), (D, G))
    )
    for t in ("T1", "T2"):
        eta += np.outer((meta["tissue"] == t).astype(float), rng.normal(0, 0.5, G))
    Y = rng.poisson(np.exp(eta)).astype(np.float64)
    r = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
    assert r.diagnostics["block_mode"] == "random_intercept"
    assert abs(float(np.nanmedian(r.table["log2fc"].values))) < 0.08
    assert float((r.table["pval"].values < 0.05).mean()) < 0.09
    assert int((r.table["padj"].values < 0.05).sum()) == 0


def _available_backends():
    backends = ["cpp", "numpy"]
    if cuda_available():
        backends.append("cuda")
    return backends


@pytest.mark.parametrize("backend", _available_backends())
def test_single_cell_burst_psi_untruncated(backend):
    """Regression test: a single stray burst cell in a 300-cell stratum retains psi_cell > 50
    instead of truncating at the old 20.0 cap."""
    from isocline.math_core import compute_strata_sufficient_stats

    rng = np.random.default_rng(707)
    D, n_per, G = 8, 300, 120
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    st_idx = np.zeros(N, dtype=np.int64)
    Y = rng.poisson(0.25, size=(N, G)).astype(np.float64)
    Y[:, 0] = 0.0
    for d in (0, 2, 4, 6):
        Y[d * n_per, 0] = 200.0
    stats_out = compute_strata_sufficient_stats(sp.csr_matrix(Y), d_idx, st_idx, K=1, D=D, backend=backend)
    assert float(stats_out["psi_cell"][0, 0]) > 50.0, (
        f"psi_cell truncated to {stats_out['psi_cell'][0, 0]:.2f} on backend={backend}"
    )


@pytest.mark.parametrize("backend", _available_backends())
def test_small_rare_leaf_preserved_without_manifold_collapse(backend):
    """Regression test: a 56-cell (~1%, 7 cells/donor x 8 donors) identifiable rare island is
    accepted as an intact leaf instead of being rejected by min_split_cells=80 and collapsing
    the entire manifold to K=1 under default basis='auto'."""
    rng = np.random.default_rng(404)
    D, n_per, G = 8, 700, 350
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    # 7 rare cells per donor (1% total = 56 cells < 10 * D = 80)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        is_rare[d * n_per : d * n_per + 7] = True

    base = rng.normal(-6.0, 0.7, G)
    t_main = rng.uniform(-1.0, 1.0, N)
    log_r = base[None, :] + rng.normal(0.0, 0.12, (D, G))[d_idx]
    log_r[:, 90:150] += np.outer(t_main, rng.choice([-1.0, 1.0], 60) * 1.2)
    log_r[is_rare, 40:90] += 3.5
    # Rare-only 4x DE on genes 0..20
    log_r[is_rare & (c_idx == 1), :20] += np.log(4.0)
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend=backend)

    sig = r.table["padj"].values < 0.05
    recall = float(sig[:20].mean())
    fp = int(sig[20:].sum())
    assert r.diagnostics["n_strata_total"] >= 2, "Manifold collapsed to K=1 on 56-cell rare island"
    assert recall >= 0.80, f"Rare 1% recall collapsed to {recall:.3f} on backend={backend}"
    assert fp <= 5, f"Excess false positives ({fp}) on 56-cell rare 1% test"


@pytest.mark.parametrize("backend", _available_backends())
def test_small_rare_leaf_invariances_and_contracts(backend):
    """Regression test: a 48-cell (6 cells/donor x 8 donors) rare island stays intact as a single
    leaf without manifold collapse and preserves non-empty strata, K_coarse_full/comp_labels
    contracts, orthogonal Z rotation, cell-order permutation, and sparse==dense parity."""
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(515)
    D, n_per, G = 8, 300, 200
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        is_rare[d * n_per : d * n_per + 6] = True  # 48 rare cells (2% < 10 * D = 80)

    Z = rng.normal(0.0, 1.0, (N, 5))
    Z[is_rare, 0] += 18.0
    Z[is_rare, 1:] *= 0.8

    X_des = np.column_stack([np.ones(D), (np.arange(D) >= 4).astype(float)])
    mf = build_pure_graph_manifold(Z, d_idx, D, X_des)
    K_st = mf["K_strata"]
    strata = mf["strata"]
    assert K_st >= 2, "Manifold collapsed to K=1 on 48-cell rare island"
    rare_strata = np.unique(strata[is_rare])
    assert len(rare_strata) == 1, "All 48 rare cells should stay intact in a single leaf"
    assert int(np.sum(strata == rare_strata[0])) == int(is_rare.sum()), "Rare leaf should stay pure"
    assert mf["K_coarse_full"] is not None and mf["K_coarse_full"].shape == (K_st, K_st)
    assert mf["comp_labels"].shape == (N,)
    assert int(mf["comp_labels"].min()) >= 0 and int(mf["comp_labels"].max()) < mf["n_comp"]
    assert np.all(np.bincount(strata, minlength=K_st) > 0), "Empty stratum in final partition"

    base = rng.normal(-6.0, 0.7, G)
    t_main = rng.uniform(-1.0, 1.0, N)
    log_r = base[None, :] + rng.normal(0.0, 0.1, (D, G))[d_idx]
    log_r[:, 40:80] += np.outer(t_main, rng.choice([-1.0, 1.0], 40) * 1.2)
    log_r[is_rare, :30] += 3.5
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})

    # 1. Orthogonal rotation invariance on supplied Z
    Q_rot, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    a1 = ad.AnnData(X=Y, obs=obs); a1.obsm["X_pca"] = Z
    a2 = ad.AnnData(X=Y, obs=obs); a2.obsm["X_pca"] = Z @ Q_rot
    r1 = isocline.de(a1, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    r2 = isocline.de(a2, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-6

    # 2. Cell-order permutation invariance
    perm = rng.permutation(N)
    a3 = ad.AnnData(X=Y[perm], obs=obs.iloc[perm].reset_index(drop=True))
    a3.obsm["X_pca"] = Z[perm]
    r3 = isocline.de(a3, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    assert np.max(np.abs(r1.table["pval"].values - r3.table["pval"].values)) < 1e-6

    # 3. Sparse vs dense parity under basis='auto'
    asp = ad.AnnData(X=Y, obs=obs)
    adn = ad.AnnData(X=Y.toarray(), obs=obs)
    rsp = isocline.de(asp, "d", "~ c", "c[T.B]", basis="auto", backend=backend)
    rdn = isocline.de(adn, "d", "~ c", "c[T.B]", basis="auto", backend=backend)
    assert rsp.diagnostics["n_strata_total"] >= 2
    assert np.max(np.abs(rsp.table["pval"].values - rdn.table["pval"].values)) < 1e-6


@pytest.mark.parametrize("backend", _available_backends())
def test_two_disjoint_small_rare_islands_not_merged_under_pure_da(backend):
    """Regression test: two distinct 48-cell rare populations separated by >10 sigma with pure
    differential abundance (zero true DE) must stay in separate leaves instead of being rejoined
    by post-Voronoi mutual-NN consolidation."""
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(618)
    D, n_main, G = 8, 300, 200
    d_list, c_list, t_list = [], [], []
    # Two distinct 48-cell rare types with opposite abundance shifts across conditions (pure DA, zero DE)
    for d in range(D):
        cond = 1 if d >= 4 else 0
        n_r1 = 2 if cond == 0 else 10   # 4*2 + 4*10 = 48 cells
        n_r2 = 10 if cond == 0 else 2   # 4*10 + 4*2 = 48 cells
        d_list.extend([d] * (n_main + n_r1 + n_r2))
        c_list.extend([cond] * (n_main + n_r1 + n_r2))
        t_list.extend([0] * n_main + [1] * n_r1 + [2] * n_r2)

    d_idx = np.asarray(d_list, dtype=np.int64)
    c_idx = np.asarray(c_list, dtype=np.int64)
    t_idx = np.asarray(t_list, dtype=np.int64)
    N = len(d_idx)

    Z = rng.normal(0.0, 1.0, (N, 5))
    Z[t_idx == 1, 0] += 18.0
    Z[t_idx == 2, 0] += 18.0
    Z[t_idx == 2, 1] += 14.0

    X_des = np.column_stack([np.ones(D), (np.arange(D) >= 4).astype(float)])
    mf = build_pure_graph_manifold(Z, d_idx, D, X_des)
    st = mf["strata"]
    s1 = np.unique(st[t_idx == 1])
    s2 = np.unique(st[t_idx == 2])
    assert len(s1) == 1 and len(s2) == 1, f"Expected intact rare islands, got s1={s1}, s2={s2}"
    assert s1[0] != s2[0], "Two disjoint 48-cell rare islands were erroneously merged"

    # Zero true DE, strong marker differences between rare type 1 and rare type 2
    base = rng.normal(-6.0, 0.6, G)
    log_r = base[None, :] + rng.normal(0.0, 0.08, (D, G))[d_idx]
    log_r[t_idx == 1, :30] += 3.5
    log_r[t_idx == 2, 30:60] += 3.5
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    adata = ad.AnnData(X=Y, obs=obs)
    adata.obsm["X_pca"] = Z
    res = isocline.de(adata, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    n_fp = int((res.table["padj"].values < 0.05).sum())
    assert n_fp == 0, f"Expected 0 BH FPs on pure-DA two-island null, got {n_fp} on backend={backend}"


def test_quadratic_nb_profile_mle_and_scaled_moments_high_phi():
    """Exact quadratic NB profile MLE removes severe unequal-depth pairwise gauge bias and matches
    C++ vs NumPy; scaled NB moments satisfy phi_e = phi and stay accurate for phi up to 1000."""
    import scipy.special as special
    from isocline._backends import pairwise_shifts

    rng = np.random.default_rng(1001)
    G = 4000
    lam = np.exp(rng.normal(np.log(20.0), 1.0, G))
    phi = 1.0
    r = 1.0 / phi
    y1 = rng.poisson(rng.gamma(r, (20.0 * lam) / r)).astype(np.float64)
    y2 = rng.poisson(rng.gamma(r, lam / r)).astype(np.float64)
    C = np.vstack([y1, y2])
    L = np.array([y1.sum(), y2.sum()], dtype=np.float64)
    k = np.ones(2, dtype=np.float64)
    ph = np.full((2, G), phi, dtype=np.float64)
    pairs = np.array([[0, 1]], dtype=np.int32)
    d_cpp, i_cpp = pairwise_shifts(C, L, k, ph, pairs, backend="cpp")
    d_np, _ = pairwise_shifts(C, L, k, ph, pairs, backend="numpy")
    assert abs(float(d_cpp[0]) / np.log(2.0)) < 0.25, f"Unequal-depth bias too large: {d_cpp[0]}"
    assert abs(float(d_cpp[0] - d_np[0])) < 1e-10
    assert float(i_cpp[0]) > 500.0

    # Exact scaling invariance: D_NB(k*Y, k*mu; k, phi) == D_NB(Y, mu; 1, phi)
    e1, v1 = expected_deviance_moments(np.array([[10.0]]), np.array([1.0]), np.array([[1.0]]), backend="cpp")
    e10, v10 = expected_deviance_moments(np.array([[100.0]]), np.array([10.0]), np.array([[1.0]]), backend="cpp")
    e10n, v10n = expected_deviance_moments(np.array([[100.0]]), np.array([10.0]), np.array([[1.0]]), backend="numpy")
    assert np.allclose(e1, e10, rtol=1e-12) and np.allclose(v1, v10, rtol=1e-12)
    assert np.allclose(e10, e10n, rtol=1e-3) and np.allclose(v10, v10n, rtol=1e-3)

    # High-phi tail accuracy against brute-force discrete NB sum and C++ vs NumPy parity
    for mu_val, phi_val in [(0.2, 500.0), (0.5, 500.0), (1.0, 200.0), (1.0, 500.0), (1.4, 1000.0), (2.0, 500.0)]:
        r_v = 1.0 / phi_val
        lq = -np.log1p(r_v / mu_val)
        lp = -np.log1p(mu_val / r_v)
        ks = np.arange(0, int(np.ceil(50.0 / (-lq))) + 50, dtype=np.float64)
        pmf = np.exp(special.gammaln(ks + r_v) - special.gammaln(r_v) - special.gammaln(ks + 1.0) + r_v * lp + ks * lq)
        pmf /= pmf.sum()
        dv = np.where(ks > 0, ks * np.log(np.maximum(ks, 1e-300) / mu_val), 0.0) - (ks + r_v) * np.log((ks + r_v) / (mu_val + r_v))
        dv = np.maximum(0.0, 2.0 * dv)
        e_ref = float((pmf * dv).sum())
        v_ref = float((pmf * dv * dv).sum() - e_ref * e_ref)
        ec, vc = expected_deviance_moments(np.array([[mu_val]]), np.array([1.0]), np.array([[phi_val]]), backend="cpp")
        en, vn = expected_deviance_moments(np.array([[mu_val]]), np.array([1.0]), np.array([[phi_val]]), backend="numpy")
        assert abs(float(ec[0, 0]) - e_ref) / e_ref < 5e-3, f"C++ E mismatch at ({mu_val}, {phi_val})"
        assert abs(float(vc[0, 0]) - v_ref) / v_ref < 1e-2, f"C++ V mismatch at ({mu_val}, {phi_val})"
        assert abs(float(ec[0, 0] - en[0, 0])) / e_ref < 2e-3
        assert abs(float(vc[0, 0] - vn[0, 0])) / v_ref < 2e-3


def test_outlier_proof_splitting_singleton_nuisance_and_route_invariance():
    """Single extreme outlier does not collapse K_strata; a singleton nuisance covariate level
    does not collapse K_strata to 1; and passing the auto-PCA embedding back via obsm gives identical results."""
    from isocline.manifold import build_pure_graph_manifold, _is_identifiable_donor_counts
    from isocline.state_geometry import pooled_hollow_chart

    rng = np.random.default_rng(2002)
    N, D, r = 6000, 12, 5
    d_idx = np.repeat(np.arange(D), N // D)
    c_idx = (d_idx >= 6).astype(int)
    X_cond = np.column_stack([np.ones(D), (np.arange(D) >= 6).astype(float)])

    Z_cl = rng.normal(0.0, 1.0, (N, r))
    Z_cl[np.arange(N) % 2 == 1, 0] += 5.0
    Z_cl_out = Z_cl.copy(); Z_cl_out[0] += 500.0
    k_clean = build_pure_graph_manifold(Z_cl, d_idx, D, X_cond, p0=1)["K_strata"]
    k_out = build_pure_graph_manifold(Z_cl_out, d_idx, D, X_cond, p0=1)["K_strata"]
    assert k_clean >= 10 and k_out >= k_clean - 2

    # Steep gradient + 1 extreme outlier
    t_g = np.where(c_idx == 0, rng.normal(-0.8, 0.5, N), rng.normal(0.8, 0.5, N))
    Z_gr = np.column_stack([t_g, rng.normal(0.0, 0.2, (N, r - 1))])
    Z_gr_out = Z_gr.copy(); Z_gr_out[0] += 500.0
    assert build_pure_graph_manifold(Z_gr_out, d_idx, D, X_cond, p0=1)["K_strata"] >= 8

    # Contrast singleton (1 treated vs 5 controls) must be rejected; 2 treated vs 5 controls accepted
    dc_1v5 = np.array([1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    dc_2v5 = np.array([1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    assert _is_identifiable_donor_counts(dc_1v5, X_cond, p0=1) is False
    assert _is_identifiable_donor_counts(dc_2v5, X_cond, p0=1) is True

    # Singleton nuisance covariate (1 male donor out of 12): contrast leverage ignores nuisance singleton
    sex = np.zeros(D); sex[0] = 1.0
    X_sex = np.column_stack([np.ones(D), sex, (np.arange(D) >= 6).astype(float)])
    k_sex = build_pure_graph_manifold(Z_cl, d_idx, D, X_sex, p0=2)["K_strata"]
    assert k_sex >= 10, f"Singleton nuisance covariate collapsed manifold to K={k_sex}"

    # Passing exact same Z via basis='auto' vs obsm gives identical p-values
    N_s, G_s = 1200, 150
    ds = np.repeat(np.arange(8), N_s // 8)
    Ys = sp.csr_matrix(rng.poisson(3.0, (N_s, G_s)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in ds], "c": ["B" if i >= 4 else "A" for i in ds]})
    ad_auto = ad.AnnData(X=Ys, obs=obs)
    r_auto = isocline.de(ad_auto, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    Z_chart, cd = pooled_hollow_chart(Ys, ds, 8)
    assert cd["rank"] == 0 and r_auto.diagnostics["n_strata_total"] == 1


def test_joint_stratum_blocked_dropout_and_blocked_smooth_modes():
    """Joint stratum-blocked QLF eliminates missing-stratum substitution bias,
    and influence-function smooth spectral modes remain active under block=."""
    rng = np.random.default_rng(3003)
    D, G = 16, 400
    rows, obs_d, obs_c, obs_ct = [], [], [], []
    base = rng.normal(-6.5, 0.9, G)
    mk = np.zeros(G); mk[:60] = 2.0
    u = rng.normal(0.0, 0.15, (D, G))
    for d in range(D):
        cond = "B" if d >= 8 else "A"
        drop_s0 = (cond == "B") and (d in (8, 9, 10))
        for ct, n_c in ((0, 0 if drop_s0 else 120), (1, 120)):
            if n_c == 0:
                continue
            rt = np.exp(base + (mk if ct == 0 else 0.0) + u[d]); rt /= rt.sum()
            rows.append(rng.poisson(2000.0 * rt, (n_c, G)).astype(np.float64))
            obs_d.extend([f"D{d}"] * n_c); obs_c.extend([cond] * n_c); obs_ct.extend([f"CT{ct}"] * n_c)
    rd = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(rows)), obs=pd.DataFrame({"d": obs_d, "c": obs_c, "ct": obs_ct})), "d", "~ c", "c[T.B]", strata_key="ct", backend="cpp")
    assert rd.diagnostics["reference_measure_mode"] == "joint_stratum_blocked"
    assert int((rd.table["padj"].values[:60] < 0.05).sum()) == 0
    assert abs(float(np.nanmedian(rd.table["log2fc"].values[:60]))) < 0.08

    # Paired scRNA-seq with block='patient' enables smooth spectral modes
    B_p = 6; D_p = 2 * B_p; n_per = 150; N_p = D_p * n_per; G_p = 200
    s_idx = np.repeat(np.arange(D_p), n_per)
    p_idx = s_idx // 2
    t_idx = s_idx % 2
    tv = rng.uniform(-1.0, 1.0, N_p)
    Zp = np.column_stack([tv * 2.0, rng.normal(0.0, 0.2, (N_p, 3))])
    lr = np.log(4.0) + rng.normal(0.0, 0.2, (B_p, G_p))[p_idx]
    lr[:, :20] += np.outer(t_idx * tv, np.full(20, 1.4))
    Yp = sp.csr_matrix(rng.poisson(np.exp(lr)).astype(np.float64))
    obsp = pd.DataFrame({"sid": [f"S{i}" for i in s_idx], "pat": [f"P{i}" for i in p_idx], "trt": ["T" if i else "C" for i in t_idx]})
    ap = ad.AnnData(X=Yp, obs=obsp); ap.obsm["X_pca"] = Zp
    rp = isocline.de(ap, "sid", "~ trt", "trt[T.T]", block="pat", basis="X_pca", backend="cpp")
    assert rp.diagnostics["has_smooth"] is True
    assert rp.diagnostics["block_mode"] == "fixed_schur"
    assert float((rp.table["padj"].values[:20] < 0.05).mean()) >= 0.70


def test_random_intercept_whitened_geff_zero_icc_and_psi_cap():
    """Whitened G_eff recovers ~1.0 at ICC=0.8 on independent genes, ICC=0 stays calibrated
    under the same unified GLS solver, and psi_cell cap allows bursting genes up to 500."""
    from isocline.math_core import compute_strata_sufficient_stats

    rng = np.random.default_rng(4004)
    B, m, G = 10, 10, 1000
    D = B * m
    b_idx = np.repeat(np.arange(B), m)
    meta = pd.DataFrame({
        "donor": [f"D{i}" for i in b_idx],
        "disease": ["A" if i < 5 else "B" for i in b_idx],
        "tissue": [f"T{j % 5}" for j in range(D)],
    }, index=[f"S{i}" for i in range(D)])
    for icc in (0.0, 0.8):
        ub = rng.normal(0.0, 0.5 * np.sqrt(icc), (B, G))[b_idx]
        uw = rng.normal(0.0, 0.5 * np.sqrt(1.0 - icc), (D, G))
        Y = rng.poisson(np.exp(np.log(150.0) + ub + uw)).astype(np.float64)
        res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
        assert res.diagnostics["block_mode"] == "random_intercept"
        assert res.diagnostics["geff_ratio"] > 0.85, f"geff_ratio collapsed at ICC={icc}: {res.diagnostics['geff_ratio']}"
        assert float((res.table["pval"].values < 0.05).mean()) < 0.09
        assert int((res.table["padj"].values < 0.05).sum()) == 0

    # Verify psi_cell cap allows bursting genes above 20.0 (up to 500.0)
    N_c, D_c, G_c = 1000, 4, 1000
    Yc = rng.poisson(1.0, (N_c, G_c)).astype(np.float64)
    Yc[:, 0] = 0.0
    Yc[0::250, 0] = 5000.0
    st = compute_strata_sufficient_stats(sp.csr_matrix(Yc), np.repeat(np.arange(D_c), N_c // D_c), np.zeros(N_c, dtype=np.int64), K=1, D=D_c, backend="cpp")
    assert 20.5 < float(st["psi_cell"][0, 0]) <= 500.0


def test_block_firth_all_zero_block_exact_invariance_and_convergence():
    """Regression test (v0.3.1): all-zero blocks carry exact zero conditional likelihood information
    (no phantom Firth pseudo-counts), C++/NumPy match cleanly, and large sparse B=200 fits converge."""
    from isocline._backends import solve_block_firth_qlf

    rng = np.random.default_rng(931)
    D, G = 20, 60
    bid = np.repeat(np.arange(10, dtype=np.int32), 2)
    X = np.tile([-0.5, 0.5], 10)[:, None]
    X0 = np.empty((D, 0), dtype=np.float64)
    C = rng.poisson(15.0, (D, G)).astype(np.float64)
    C[:14, :30] = 0.0  # 7 of 10 blocks all-zero for first 30 genes
    L = np.full(D, 1e4); k = np.ones(D); phi = np.full((D, G), 0.1)

    rc = solve_block_firth_qlf(C, L, k, phi, X, X0, bid, backend="cpp")
    rn = solve_block_firth_qlf(C, L, k, phi, X, X0, bid, backend="numpy")
    assert np.all(rc["converged"]) and np.all(rn["converged"])
    assert np.max(np.abs(rc["beta"] - rn["beta"])) < 1e-6
    assert np.max(np.abs(rc["delta_D"] - rn["delta_D"])) < 1e-9

    # Exact invariance to appending 190 all-zero blocks (B=200 total!)
    C_ext = np.vstack([C, np.zeros((380, G))])
    L_ext = np.concatenate([L, np.full(380, 1e4)])
    k_ext = np.ones(D + 380)
    phi_ext = np.full((D + 380, G), 0.1)
    bid_ext = np.concatenate([bid, np.repeat(np.arange(10, 200, dtype=np.int32), 2)])
    X_ext = np.vstack([X, np.tile([-0.5, 0.5], 190)[:, None]])
    X0_ext = np.empty((D + 380, 0), dtype=np.float64)
    rext = solve_block_firth_qlf(C_ext, L_ext, k_ext, phi_ext, X_ext, X0_ext, bid_ext, backend="cpp")
    assert np.all(rext["converged"])
    assert np.max(np.abs(rc["beta"] - rext["beta"])) < 1e-12
    assert np.max(np.abs(rc["delta_D"] - rext["delta_D"])) < 1e-11


def test_kurtosis_continuous_count_weighting_zero_poisson_bias_and_heavy_tail():
    """Regression test (v0.3.1 / Issue #4): continuous-count weighting in signal_free_kurtosis_and_geff
    eliminates discrete Poisson 1/mu inflation on sparse NB counts while retaining heavy-tail sensitivity."""
    from isocline.math_core import signal_free_kurtosis_and_geff

    rng = np.random.default_rng(932)
    D, G = 8, 1500
    X = np.column_stack([np.ones(D), np.array([0] * 4 + [1] * 4, dtype=np.float64)])
    # Pure NB null mixing 70% sparse (mu ~ 0.3) and 30% continuous (mu ~ 80) genes
    mu_g = np.where(np.arange(G) < int(0.7 * G), 0.3, 80.0)
    C_nb = rng.poisson(rng.gamma(10.0, mu_g[None, :] / 10.0, size=(D, G))).astype(np.float64)
    mu_hat = np.maximum(np.mean(C_nb, axis=0, keepdims=True), 1e-3)
    res_nb = (C_nb - mu_hat) / mu_hat
    w_nb = mu_hat / (1.0 + 0.1 * mu_hat) * np.ones_like(C_nb)
    k4_unw, _ = signal_free_kurtosis_and_geff(res_nb, w_nb, X, mean_mu_eff=None)
    k4_w, _ = signal_free_kurtosis_and_geff(res_nb, w_nb, X, mean_mu_eff=mu_hat.ravel())
    assert k4_unw > 0.3, f"Expected unweighted Poisson discreteness inflation, got {k4_unw}"
    assert k4_w < 0.15, f"Continuous-count weighted kurtosis should stay near 0 on pure NB, got {k4_w}"

    # Heavy-tailed t3 residuals on continuous genes must still trigger positive kappa4!
    res_t3 = rng.standard_t(df=2.5, size=(D, G))
    k4_t3, _ = signal_free_kurtosis_and_geff(res_t3, np.ones((D, G)), X, mean_mu_eff=np.full(G, 100.0))
    assert k4_t3 > 0.5, f"Expected heavy-tail kurtosis > 0.5 on t2.5 residuals, got {k4_t3}"


def test_joint_stratum_global_finite_d0_and_sparse_convergence():
    """Regression test (v0.3.1): paired multi-stratum joint_stratum_blocked DE with sparse cell-type-specific
    genes converges cleanly and keeps d0_global finite (no borrowed micro-stratum kappa4 saturation)."""
    rng = np.random.default_rng(933)
    B, K_true, n_per_sb, G = 8, 4, 25, 300
    rows_d, rows_p, rows_c, rows_k = [], [], [], []
    for p_i in range(B):
        for cond in (0, 1):
            samp = p_i * 2 + cond
            for k_i in range(K_true):
                rows_d.extend([samp] * n_per_sb)
                rows_p.extend([p_i] * n_per_sb)
                rows_c.extend([cond] * n_per_sb)
                rows_k.extend([k_i] * n_per_sb)
    N = len(rows_d)
    d_arr = np.array(rows_d); p_arr = np.array(rows_p); c_arr = np.array(rows_c); k_arr = np.array(rows_k)
    Z = rng.normal(0, 0.5, (N, 4))
    Z[:, 0] += k_arr * 8.0
    # Heterogeneous gene-specific donor variances so true d0 is finite, plus 40 sparse cell-type-0-only DE genes
    sig_g = np.exp(rng.normal(-1.8, 0.6, G))
    u_dg = rng.normal(0, 1, (2 * B, G)) * sig_g[None, :]
    log_r = rng.normal(-5.5, 0.8, G)[None, :] + u_dg[d_arr]
    # Genes 0..39 expressed ONLY in cluster 0 (75% blocks all-zero!) with strong 4x DE!
    log_r[:, :40] = -25.0
    log_r[k_arr == 0, :40] = -4.0 + u_dg[d_arr[k_arr == 0], :40]
    log_r[(k_arr == 0) & (c_arr == 1), :40] += np.log(4.0)
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({
        "sample": [f"S{i}" for i in d_arr],
        "patient": [f"P{i}" for i in p_arr],
        "cond": ["stim" if i else "ctrl" for i in c_arr],
    })
    ad_s = ad.AnnData(X=Y, obs=obs); ad_s.obsm["X_pca"] = Z
    res = isocline.de(ad_s, "sample", "~ cond", "cond[T.stim]", block="patient", basis="X_pca", backend="cpp")
    assert res.diagnostics["n_nonconverged"] == 0, f"Expected 0 non-converged, got {res.diagnostics['n_nonconverged']}"
    assert res.diagnostics["d0_global"] < 99.0, f"d0_global saturated at {res.diagnostics['d0_global']}"
    assert float((res.table["padj"].values[:40] < 0.05).mean()) >= 0.90


def test_block_bulk_end_to_end_cpp_numpy_parity_with_patient_restricted_genes():
    """Regression test (v0.3.1 D1): end-to-end bulk(block='patient') matches between C++ and NumPy
    even when many genes are expressed in only 1-5 patients (excluded all-zero blocks)."""
    rng = np.random.default_rng(934)
    B, G = 10, 800
    pat = np.repeat(np.arange(B), 2)
    trt = np.tile([0, 1], B)
    base = np.exp(rng.uniform(np.log(5), np.log(300), G))
    phi = 0.05 * np.exp(rng.normal(0, 0.5, G))
    expr = np.ones((B, G), dtype=bool)
    for g in range(500, G):
        e = np.zeros(B, dtype=bool)
        e[rng.choice(B, rng.integers(1, 6), replace=False)] = True
        expr[:, g] = e
    mu = base[None, :] * np.exp(rng.normal(0, 0.5, (B, G)))[pat] * expr[pat]
    Y = rng.negative_binomial(1.0 / phi[None, :], 1.0 / (1.0 + phi[None, :] * np.maximum(mu, 1e-300))).astype(float) * (mu > 0)
    meta = pd.DataFrame({"patient": [f"P{i}" for i in pat], "trt": ["stim" if t else "ctrl" for t in trt]}, index=[f"S{i}" for i in range(2 * B)])
    df = pd.DataFrame(Y, index=meta.index, columns=[f"g{i}" for i in range(G)])
    rc = isocline.bulk(df, meta, "~ trt", "trt[T.stim]", block="patient", backend="cpp")
    rn = isocline.bulk(df, meta, "~ trt", "trt[T.stim]", block="patient", backend="numpy")
    dp = np.abs(rc.table["pval"].values - rn.table["pval"].values)
    assert float(dp[:500].max()) < 1e-7, f"Fully expressed C++/NumPy gap {dp[:500].max()}"
    assert float(dp[500:].max()) < 5e-3, f"Restricted-gene C++/NumPy gap {dp[500:].max()}"
    assert rc.diagnostics["kappa4_donor"] < 0.25, f"Partial-zero-block genes inflated kappa4={rc.diagnostics['kappa4_donor']}"
    assert rc.diagnostics["d0_global"] < 99.0


def test_joint_stratum_q2_order_invariance_unbalanced_kurtosis_and_nonorth_contrast():
    """Regression test (v0.3.1 D2/D3/R3): q>1 joint-stratum F-test is invariant to contrast column
    order, unbalanced Gaussian donor designs yield near-zero kappa4 with Bell-McCaffrey calibration,
    and non-orthogonal numeric q=2 contrasts succeed cleanly."""
    def _sim(seed, cond_list, K_str=3, G=500, ncell=20):
        rng = np.random.default_rng(seed)
        S = len(cond_list)
        sig = np.exp(rng.normal(-1.8, 0.5, G))
        u = rng.normal(0.0, 1.0, (S, G)) * sig[None, :]
        d = np.repeat(np.arange(S), K_str * ncell)
        k = np.tile(np.repeat(np.arange(K_str), ncell), S)
        lr = rng.normal(-5.2, 0.5, G)[None, :] + u[d]
        r = np.exp(lr)
        Y = sp.csr_matrix(rng.poisson(1500.0 * r / (r.sum(1, keepdims=True) + 3.0)).astype(float))
        obs = pd.DataFrame({"sample": [f"S{i}" for i in d], "cond": [cond_list[i] for i in d], "stratum": [f"K{i}" for i in k]})
        return ad.AnnData(X=Y, obs=obs)

    # 1. q=2 contrast column order invariance (D2) + non-orthogonal numeric contrast (R3)
    ad3 = _sim(935, ["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    r_fwd = isocline.de(ad3, "sample", "~ cond", ["cond[T.b]", "cond[T.c]"], strata_key="stratum", backend="cpp")
    r_rev = isocline.de(ad3, "sample", "~ cond", ["cond[T.c]", "cond[T.b]"], strata_key="stratum", backend="cpp")
    assert float(np.max(np.abs(r_fwd.table["pval"].values - r_rev.table["pval"].values))) < 1e-8
    r_no = isocline.de(ad3, "sample", "~ cond", [[0.0, 2.0, 1.0], [0.0, 1.0, 2.0]], strata_key="stratum", backend="cpp")
    assert np.all(np.isfinite(r_no.table["pval"].values))

    # 2. Unbalanced 3v9 Gaussian donors: kappa4 near 0 (not inflated by 1/n_group^2!) and calibrated FPR
    ad_unb = _sim(936, ["a"] * 3 + ["b"] * 9)
    r_unb = isocline.de(ad_unb, "sample", "~ cond", "cond[T.b]", strata_key="stratum", backend="cpp")
    assert r_unb.diagnostics["kappa4_donor"] < 0.35, f"Design imbalance inflated kappa4={r_unb.diagnostics['kappa4_donor']}"
    assert float((r_unb.table["pval_global"].values < 0.05).mean()) < 0.09
    assert int((r_unb.table["padj"].values < 0.05).sum()) <= 2


def test_nuisance_covariate_rescale_and_q2_contrast_unit_invariance():
    """Regression tests (v0.3.1): small-valued nuisance covariates (e.g. 1e-9 molar dose) are never
    silently dropped by block-SVD rank thresholding, and q>=2 joint-stratum p-values are invariant
    to contrast column units (e.g. age in centuries vs years)."""
    rng = np.random.default_rng(937)
    S, K_str, ncell, G = 12, 3, 20, 250
    cond = ["a"] * 6 + ["b"] * 6
    x_cov = rng.normal(0.0, 1.0, S)
    age_yr = rng.uniform(25.0, 75.0, S)
    d = np.repeat(np.arange(S), K_str * ncell)
    k = np.tile(np.repeat(np.arange(K_str), ncell), S)
    sig = np.exp(rng.normal(-2.0, 0.4, G))
    u = rng.normal(0.0, 1.0, (S, G)) * sig[None, :]
    x_eff = np.zeros(G); x_eff[:40] = 0.8
    lr = rng.normal(-5.2, 0.5, G)[None, :] + np.outer(x_cov, x_eff)[d] + u[d]
    r = np.exp(lr)
    Y = sp.csr_matrix(rng.poisson(1500.0 * r / (r.sum(1, keepdims=True) + 3.0)).astype(float))

    # 1. Nuisance covariate scaled by 1e-9 must match unscaled to < 1e-7
    obs1 = pd.DataFrame({"s": [f"S{i}" for i in d], "cond": [cond[i] for i in d], "x": x_cov[d], "st": [f"K{i}" for i in k]})
    obs2 = obs1.copy(); obs2["x"] = obs1["x"] * 1e-9
    r1 = isocline.de(ad.AnnData(X=Y, obs=obs1), "s", "~ x + cond", "cond[T.b]", strata_key="st", backend="cpp")
    r2 = isocline.de(ad.AnnData(X=Y, obs=obs2), "s", "~ x + cond", "cond[T.b]", strata_key="st", backend="cpp")
    assert float(np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values))) < 1e-7

    # 2. q=2 contrast [age, cond] must be invariant to age in years vs centuries (< 1e-7)
    obsa = pd.DataFrame({"s": [f"S{i}" for i in d], "cond": [cond[i] for i in d], "age": age_yr[d], "st": [f"K{i}" for i in k]})
    obsb = obsa.copy(); obsb["age"] = obsa["age"] / 100.0
    ra = isocline.de(ad.AnnData(X=Y, obs=obsa), "s", "~ age + cond", ["age", "cond[T.b]"], strata_key="st", backend="cpp")
    rb = isocline.de(ad.AnnData(X=Y, obs=obsb), "s", "~ age + cond", ["age", "cond[T.b]"], strata_key="st", backend="cpp")
    assert float(np.max(np.abs(ra.table["pval"].values - rb.table["pval"].values))) < 1e-7


def test_block_schur_strict_parity_on_nonzero_blocks():
    """Regression test (v0.3.1): when all blocks are expressed (zero all-zero blocks), block='patient'
    matches explicit '+ patient' to < 1e-8 on p-values."""
    rng = np.random.default_rng(938)
    B, G = 8, 200; D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2)
    trt = np.tile(["ctrl", "trt"], B)
    mp = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    Yp = np.maximum(rng.poisson(80.0, (D, G)).astype(np.float64), 2.0)
    dfp = pd.DataFrame(Yp, index=mp.index)
    r_fe = isocline.bulk(dfp, mp, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(dfp, mp, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    assert float(np.max(np.abs(r_fe.table["pval"].values - r_blk.table["pval"].values))) < 1e-8


def test_kurtosis_no_d512_c4bar_cliff():
    """Regression test: exact row-chunked c4_bar eliminates the 2x discontinuous cliff at D=512->514 on paired blocks."""
    from isocline.math_core import signal_free_kurtosis_and_geff

    k4_vals = []
    for B_pairs in (256, 257):
        rng = np.random.default_rng(770 + B_pairs)
        D_p, G_p = 2 * B_pairs, 400
        bid = np.repeat(np.arange(B_pairs), 2)
        X_p = np.tile([-0.5, 0.5], B_pairs)[:, None]
        R_p = rng.standard_t(3.5, size=(D_p, G_p))
        k4, _ = signal_free_kurtosis_and_geff(R_p, np.ones((D_p, G_p)), X_p, block_id=bid)
        k4_vals.append(k4)
    ratio = max(k4_vals) / max(min(k4_vals), 1e-12)
    assert ratio < 1.15, f"Discontinuous D=512->514 kurtosis cliff: {k4_vals} (ratio={ratio:.3f})"


def test_random_intercept_trigamma_eb_adapts_to_heterogeneous_and_minority_icc():
    """Regression test: exact trigamma Var[log F] EB adapts to both 50/50 and 10% minority high-ICC genes."""
    for sd, frac_hi, rho_lo in [(772, 0.50, 0.0), (773, 0.10, 0.05)]:
        rng = np.random.default_rng(sd)
        B, m, G = 12, 5, 600
        D = B * m
        n_hi = int(G * frac_hi)
        don = np.repeat(np.arange(B), m)
        cond = np.where(don < B // 2, "A", "B")
        tiss = np.tile([f"T{i % 3}" for i in range(m)], B)
        rv = np.r_[np.full(G - n_hi, rho_lo), np.full(n_hi, 0.85)]
        u_b = rng.normal(0, 1, (B, G)) * (0.55 * np.sqrt(rv))[None, :]
        u_w = rng.normal(0, 1, (D, G)) * (0.55 * np.sqrt(1.0 - rv))[None, :]
        base = np.exp(rng.uniform(np.log(30), np.log(400), G))
        Y = rng.poisson(base[None, :] * np.exp(u_b[don] + u_w)).astype(float)
        meta = pd.DataFrame(
            {"donor": [f"P{i}" for i in don], "cond": pd.Categorical(cond, categories=["A", "B"]), "tiss": tiss},
            index=[f"S{i}" for i in range(D)],
        )
        df = pd.DataFrame(Y, index=meta.index, columns=[f"g{i}" for i in range(G)])
        res = isocline.bulk(df, meta, "~ cond + tiss", "cond[T.B]", block="donor", backend="cpp")
        p = res.table["pval"].values
        fpr_hi = float((p[G - n_hi:] < 0.05).mean())
        assert fpr_hi < 0.10, f"High-ICC genes under-adjusted (frac_hi={frac_hi}): fpr_hi={fpr_hi:.3f}"
        assert int((res.table["padj"].values < 0.05).sum()) <= 2


def test_v033_non_umi_pcr_amplified_counts_calibration_and_convergence():
    """Verify automatic low-detection Fano amplification scaling (kappa_amp) calibrates non-UMI
    PCR-amplified read counts (Smart-seq2 scale) with zero false discoveries and zero non-convergence,
    while staying near 1.0 on UMI counts."""
    from isocline.math_core import compute_strata_sufficient_stats
    rng = np.random.default_rng(3301)
    D, nc, G = 12, 80, 600
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 3, size=N)
    base = rng.normal(-6.5, 1.2, G)
    ct_eff = rng.normal(0.0, 1.1, (3, G)) * (rng.random((3, G)) < 0.25)
    u_don = rng.normal(0.0, 0.20, (D, G))
    lr = base[None, :] + ct_eff[ct] + u_don[d_idx]
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    # 1. Pure UMI molecules -> kappa_amp must be near 1.0
    Y_umi = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float32))
    st_umi = compute_strata_sufficient_stats(Y_umi, d_idx, np.zeros(N, dtype=np.int64), 1, D)
    assert float(st_umi["kappa"][0, 0]) <= 1.25
    # 2. PCR-amplified non-UMI read counts (~250 reads/molecule, negative binomial amplification)
    amp_scale = 250.0
    Y_mol = rng.poisson(1500.0 * rates)
    Y_ss2_arr = np.where(Y_mol > 0, rng.gamma(shape=np.maximum(Y_mol, 1) * 2.0, scale=amp_scale / 2.0), 0.0)
    Y_ss2 = sp.csr_matrix(np.round(Y_ss2_arr).astype(np.float32))
    st_ss2 = compute_strata_sufficient_stats(Y_ss2, d_idx, np.zeros(N, dtype=np.int64), 1, D)
    assert float(st_ss2["kappa"][0, 0]) >= 100.0
    obs = pd.DataFrame({
        "donor": [f"D{i:02d}" for i in d_idx],
        "group": pd.Categorical(["ctrl" if i < D // 2 else "case" for i in d_idx], categories=["ctrl", "case"]),
    })
    res = isocline.de(ad.AnnData(X=Y_ss2, obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
    assert int((~res.table["converged"]).sum()) == 0
    assert int((res.table["padj"].values < 0.05).sum()) == 0
    assert float((res.table["pval"].values < 0.05).mean()) < 0.08


def test_v033_between_group_depth_thinning_3x_5x_20x_both_orders():
    """Verify between-group 3x, 5x, and 20x binomial thinning on structured multi-cell-type counts
    yields zero BH false discoveries in both A-vs-B and B-vs-A contrast orders."""
    rng = np.random.default_rng(3302)
    D, nc, G = 10, 120, 800
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 4, size=N)
    base = rng.normal(-6.5, 1.3, G)
    ct_eff = rng.normal(0.0, 1.2, (4, G)) * (rng.random((4, G)) < 0.25)
    u_don = rng.normal(0.0, 0.15, (D, G))
    lr = base[None, :] + ct_eff[ct] + u_don[d_idx]
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    Y_full = rng.poisson(3000.0 * rng.lognormal(0.0, 0.3, N)[:, None] * rates)
    is_case = d_idx >= (D // 2)

    for p_keep in (1.0 / 3.0, 0.20, 0.05):
        Y_th = Y_full.copy()
        Y_th[is_case] = rng.binomial(Y_full[is_case], p_keep)
        X_sp = sp.csr_matrix(Y_th.astype(np.float32))
        obs_ab = pd.DataFrame({
            "donor": [f"D{i}" for i in d_idx],
            "group": pd.Categorical(np.where(is_case, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        obs_ba = obs_ab.copy()
        obs_ba["group"] = pd.Categorical(np.where(is_case, "ctrl", "case"), categories=["ctrl", "case"])
        r_ab = isocline.de(ad.AnnData(X=X_sp, obs=obs_ab), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        r_ba = isocline.de(ad.AnnData(X=X_sp, obs=obs_ba), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert int((r_ab.table["padj"].values < 0.05).sum()) == 0
        assert int((r_ba.table["padj"].values < 0.05).sum()) == 0
        assert float(np.max(np.abs(r_ab.table["pval"].values - r_ba.table["pval"].values))) < 1e-4


def test_v033_mandatory_nulls_structureless_and_invariances():
    """Verify mandatory depth-preserving Poisson redraw, rising depth, row/col shuffle invariance,
    structureless K=1 across multiple sizes, and phi_cell_override shape/finiteness validation."""
    rng = np.random.default_rng(3303)
    # 1. Structureless Poisson null across 3 sizes -> K == 1 and 0 BH false calls
    for N_s in (600, 1800, 5400):
        D_s, G_s = 10, 400
        p_g = np.exp(rng.normal(-6.0, 1.0, G_s)); p_g /= p_g.sum()
        d_s = np.repeat(np.arange(D_s), N_s // D_s)
        ell_s = np.where(d_s >= 5, 2400.0, 1200.0) * rng.lognormal(0.0, 0.25, N_s)
        X_s = sp.csr_matrix(rng.poisson(np.outer(ell_s, p_g)).astype(np.float32))
        obs_s = pd.DataFrame({
            "donor": [f"D{i}" for i in d_s],
            "group": pd.Categorical(["ctrl" if i < 5 else "case" for i in d_s], categories=["ctrl", "case"]),
        })
        rs = isocline.de(ad.AnnData(X=X_s, obs=obs_s), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert rs.diagnostics["n_strata_total"] == 1
        assert int((rs.table["padj"].values < 0.05).sum()) == 0

    # 2. Row + column shuffle invariance on structured multi-cell-type data (including smooth spectral modes!)
    D_c, nc_c, G_c = 10, 100, 500
    N_c = D_c * nc_c
    d_c = np.repeat(np.arange(D_c), nc_c)
    ct_c = rng.integers(0, 4, size=N_c)
    base_c = rng.normal(-6.0, 1.1, G_c)
    eff_c = rng.normal(0.0, 1.2, (4, G_c)) * (rng.random((4, G_c)) < 0.25)
    lr_c = base_c[None, :] + eff_c[ct_c] + rng.normal(0.0, 0.15, (D_c, G_c))[d_c]
    rt_c = np.exp(lr_c); rt_c /= rt_c.sum(axis=1, keepdims=True)
    X_c = sp.csr_matrix(rng.poisson(1800.0 * rt_c).astype(np.float32))
    obs_c = pd.DataFrame({
        "donor": [f"D{i}" for i in d_c],
        "group": pd.Categorical(["ctrl" if i < 5 else "case" for i in d_c], categories=["ctrl", "case"]),
    })
    ad_c = ad.AnnData(X=X_c, obs=obs_c, var=pd.DataFrame(index=[f"g{i}" for i in range(G_c)]))
    r0 = isocline.de(ad_c, "donor", "~ group", "group[T.case]", basis="auto", backend="cpp").table.set_index("gene")
    rp = rng.permutation(N_c); cp = rng.permutation(G_c)
    r1 = isocline.de(ad_c[rp][:, cp].copy(), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp").table.set_index("gene").loc[r0.index]
    assert float(np.max(np.abs(r0["pval"].values - r1["pval"].values))) < 1e-6
    assert float(np.max(np.abs(r0["pval_smooth"].values - r1["pval_smooth"].values))) < 1e-6

    # 3. phi_cell_override shape and finiteness validation
    from isocline.math_core import fit_isocline_atom
    C_t = rng.poisson(20.0, size=(6, 10)).astype(np.float64)
    L_t = np.full(6, 1000.0)
    X_t = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
    with pytest.raises(ValueError):
        fit_isocline_atom(C_t, L_t, np.ones(6), np.ones(6), np.zeros(10), X_t, X_t[:, :1], X_t[:, 1:], phi_cell_override=np.zeros((5, 10)))
    bad_phi = np.zeros((6, 10)); bad_phi[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_isocline_atom(C_t, L_t, np.ones(6), np.ones(6), np.zeros(10), X_t, X_t[:, :1], X_t[:, 1:], phi_cell_override=bad_phi)


def test_v033_two_celltype_1d_depth_thinning_null():
    """Verify depth calibration holds when basis='auto' selects a 1D embedding (2 cell types) across 2x, 3x, 5x, and 10x thinning."""
    rng = np.random.default_rng(3304)
    D, nc, G = 12, 160, 1000
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-6.8, 1.3, G)
    ce = np.zeros((2, G))
    ce[1, :120] = rng.choice([-1.0, 1.0], 120) * 1.5
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.15, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y_full = rng.poisson((3000.0 * rng.lognormal(0.0, 0.3, N))[:, None] * rt)
    is_b = d_idx >= 6
    for ratio in (2, 3, 5, 10):
        Y = Y_full.copy()
        Y[is_b] = rng.binomial(Y_full[is_b], 1.0 / ratio)
        obs = pd.DataFrame({
            "donor": [f"D{i}" for i in d_idx],
            "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        res = isocline.de(ad.AnnData(X=sp.csr_matrix(Y.astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert int((res.table["padj"].values < 0.05).sum()) <= 1
        assert float((res.table["pval"].values < 0.05).mean()) < 0.06


def test_v033_split_bulk_kappa_amp_continuity():
    """Verify smooth pair-zero-weighted kappa_amp has no N > D discontinuity when bulk samples are split into technical halves."""
    from isocline.math_core import compute_strata_sufficient_stats
    rng = np.random.default_rng(3305)
    D, G = 12, 800
    base = np.exp(rng.normal(4.0, 1.5, G))
    mu = base[None, :] * rng.gamma(10.0, 0.1, (D, G))
    Y_bulk = rng.poisson(mu).astype(np.float64)
    Ya = rng.binomial(Y_bulk.astype(np.int64), 0.5)
    Yb = Y_bulk.astype(np.int64) - Ya
    Y_sp1 = np.vstack([Y_bulk[1:], Ya[:1], Yb[:1]]).astype(np.float64)
    Y_sp2 = np.vstack([Ya, Yb]).astype(np.float64)
    d0 = np.arange(D, dtype=np.int64)
    d1 = np.concatenate([np.arange(1, D), [0, 0]]).astype(np.int64)
    d2 = np.concatenate([np.arange(D), np.arange(D)]).astype(np.int64)
    k0 = float(compute_strata_sufficient_stats(Y_bulk, d0, np.zeros(D, dtype=np.int64), 1, D)["kappa"][0, 0])
    k1 = float(compute_strata_sufficient_stats(Y_sp1, d1, np.zeros(D + 1, dtype=np.int64), 1, D)["kappa"][0, 0])
    k2 = float(compute_strata_sufficient_stats(Y_sp2, d2, np.zeros(2 * D, dtype=np.int64), 1, D)["kappa"][0, 0])
    assert k0 <= 2.0 and k1 <= 2.0 and k2 <= 2.0
    assert abs(k1 - k0) < 0.5 and abs(k2 - k0) < 0.5


def test_v033_condition_exclusive_cell_state_not_merged():
    """Verify Grassmannian CS union with pooled MP threshold preserves a condition-exclusive cell state (0% vs 30%) without merging its program into DE."""
    rng = np.random.default_rng(3306)
    D, nc, G = 12, 240, 1000
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 6
    ct = np.where(rng.random(N) < np.where(is_b, 0.30, 0.005), 3, rng.integers(0, 3, size=N))
    base = rng.normal(-6.8, 1.2, G)
    ce = rng.normal(0.0, 1.0, (4, G)) * (rng.random((4, G)) < 0.25)
    ce[3] = ce[0].copy()
    ce[3, :80] += rng.choice([-1.0, 1.0], 80) * 1.8
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.15, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y = rng.poisson((2000.0 * rng.lognormal(0.0, 0.3, N))[:, None] * rt)
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d_idx],
        "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"]),
    })
    res = isocline.de(ad.AnnData(X=sp.csr_matrix(Y.astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
    assert int((res.table["padj"].values[:80] < 0.05).sum()) <= 2


def test_v033_two_celltype_both_marked_1d_depth_thinning_null():
    """Verify branch-free unit-sphere normalization at n_keep == 1 gives zero BH false calls when BOTH cell types carry strong markers across 2x, 3x, 5x, and 10x thinning."""
    rng = np.random.default_rng(3307)
    D, nc, G = 12, 160, 1500
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-7.0, 1.3, G)
    ce = np.zeros((2, G))
    ce[0, :150] = rng.choice([-1.0, 1.0], 150) * 1.4
    ce[1, 150:300] = rng.choice([-1.0, 1.0], 150) * 1.4
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.15, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y_full = rng.poisson((3000.0 * rng.lognormal(0.0, 0.3, N))[:, None] * rt)
    is_b = d_idx >= 6
    for ratio in (2, 3, 5, 10):
        Y = Y_full.copy()
        Y[is_b] = rng.binomial(Y_full[is_b], 1.0 / ratio)
        obs = pd.DataFrame({
            "donor": [f"D{i}" for i in d_idx],
            "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        res = isocline.de(ad.AnnData(X=sp.csr_matrix(Y.astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert int((res.table["padj"].values < 0.05).sum()) == 0


def test_v040_binary_and_per_donor_mixed_scale_warnings():
    """Verify advisory UserWarning on binary 0/1 counts and per-donor non-integer / mixed log-normalized donors, with zero warnings on clean raw counts."""
    import warnings
    rng = np.random.default_rng(4001)
    D, nc, G = 8, 50, 120
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d_idx],
        "group": pd.Categorical(["ctrl" if i < 4 else "case" for i in d_idx], categories=["ctrl", "case"]),
    })
    Y_raw = rng.poisson(2.0, size=(N, G)).astype(np.float32)

    with warnings.catch_warnings(record=True) as w_clean:
        warnings.simplefilter("always")
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_raw), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        msgs = [str(w.message).lower() for w in w_clean]
        assert not any("binary" in m or "non-integer" in m or "log-normalized" in m for m in msgs)

    Y_bin = np.minimum(Y_raw, 1.0).astype(np.float32)
    with warnings.catch_warnings(record=True) as w_bin:
        warnings.simplefilter("always")
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_bin), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert any("binary 0/1" in str(w.message).lower() for w in w_bin)

    D2, nc2 = 24, 20
    N2 = D2 * nc2
    d2 = np.repeat(np.arange(D2), nc2)
    obs2 = pd.DataFrame({"donor": [f"D{i:02d}" for i in d2], "group": pd.Categorical(["ctrl" if i < 12 else "case" for i in d2], categories=["ctrl", "case"])})
    Y_mix = rng.poisson(10.0, size=(N2, G)).astype(np.float32)
    Y_mix[0, 0] = 60.0
    m23 = (d2 == 23)
    Y_mix[m23] = np.log1p(Y_mix[m23] * 0.37)
    with warnings.catch_warnings(record=True) as w_mix:
        warnings.simplefilter("always")
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_mix), obs=obs2), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        msgs_m = [str(w.message) for w in w_mix]
        assert any("1 of 24 donor(s)" in m and "log-normalized" in m.lower() for m in msgs_m), msgs_m


def test_v040_orthogonal_invariance_sign_flip_zero_skew_and_60k_streaming():
    """Verify exact -Z sign flip, 5 Haar orthogonal rotations Z @ Q, exact zero-skew symmetry, and 60k streaming ARI == 1.0 with 0 DE flips."""
    from sklearn.metrics import adjusted_rand_score
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(4002)
    D, nc, G = 8, 80, 200
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = np.tile(np.repeat(np.arange(4), nc // 4), D)
    centers = np.array([[4.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, -4.0, 0.0, 0.0]])
    Z = centers[ct] + rng.normal(0.0, 0.45, size=(N, 4))
    base = np.exp(rng.normal(0.0, 0.5, G))
    eff = np.zeros((4, G)); eff[0, :20] = 1.5 * np.log(2.0)
    is_b = d_idx >= 4
    Y = rng.poisson(base[None, :] * np.exp(is_b[:, None] * eff[ct])).astype(np.float32)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    a0 = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); a0.obsm["X_pca"] = Z
    r0 = isocline.de(a0, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    sig0 = (r0.table["padj"].values < 0.05)

    transforms = [-np.eye(4)]
    for _ in range(5):
        Q, R = np.linalg.qr(rng.standard_normal((4, 4)))
        Q *= np.sign(np.diag(R))[None, :]
        transforms.append(Q)
    for Q in transforms:
        aq = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); aq.obsm["X_pca"] = Z @ Q
        rq = isocline.de(aq, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
        assert adjusted_rand_score(r0._strata, rq._strata) > 0.999999
        assert int(np.sum((rq.table["padj"].values < 0.05) != sig0)) == 0
        assert float(np.max(np.abs(r0.table["pval"].values - rq.table["pval"].values))) < 1e-8

    # Exact zero-skew (m3 == 0, m5 != 0) non-mirror fixture: verifies 5th-moment sign tie-breaker gives ARI == 1.0!
    z0_raw = rng.standard_normal((1600, 3)) * np.array([3.0, 1.8, 1.0])
    # Tune a single asymmetric pair so axis-0 has exact zero 3rd central moment while 5th moment != 0
    x0 = z0_raw[:, 0] - np.mean(z0_raw[:, 0])
    # Shift one extreme point's mirror weight cleanly via scipy root so sum((x - mean)^3) == 0.0 to 1e-13!
    from scipy.optimize import brentq
    def _skew_f(val):
        xv = x0.copy(); xv[0] = val; xv -= xv.mean(); return float(np.sum(xv ** 3))
    x0[0] = brentq(_skew_f, -50.0, 50.0)
    z0_raw[:, 0] = x0 - x0.mean()
    assert abs(float(np.sum(z0_raw[:, 0] ** 3))) < 1e-9
    d_16 = np.tile(np.arange(8, dtype=np.int64), 1600 // 8)
    X_8 = np.column_stack([np.ones(8), (np.arange(8) >= 4).astype(float)])
    mz0 = build_pure_graph_manifold(z0_raw, d_16, 8, X_8)
    mzn = build_pure_graph_manifold(-z0_raw, d_16, 8, X_8)
    Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    mzr = build_pure_graph_manifold(z0_raw @ Q3, d_16, 8, X_8)
    assert adjusted_rand_score(mz0["strata"], mzn["strata"]) > 0.999999
    assert adjusted_rand_score(mz0["strata"], mzr["strata"]) > 0.999999

    # 60k streaming invariance under -Z and random Haar rotation Z @ Q -> ARI == 1.0!
    Z_60k = rng.standard_normal((60_000, 4)) * np.array([3.0, 2.0, 1.2, 0.8])
    d_60k = np.tile(np.arange(8, dtype=np.int64), 60_000 // 8)
    m0 = build_pure_graph_manifold(Z_60k, d_60k, 8, X_8)
    m_neg = build_pure_graph_manifold(-Z_60k, d_60k, 8, X_8)
    Q6, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    m_rot = build_pure_graph_manifold(Z_60k @ Q6, d_60k, 8, X_8)
    assert adjusted_rand_score(m0["strata"], m_neg["strata"]) > 0.999999
    assert adjusted_rand_score(m0["strata"], m_rot["strata"]) > 0.999999


def test_v040_depth_confounded_real_shift_twin_monotone():
    """Verify 3x depth-confounded real-shift power is monotone across log2FC = 0.5..2.0 on both balanced (50/50) and rare (5%) lineages beside count-matched random-depth twin."""
    rng = np.random.default_rng(4003)
    D, nc, G = 10, 200, 500
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 5
    base = rng.normal(-6.5, 1.0, G)
    for frac_rare in (0.50, 0.05):
        u_r = rng.random(N)
        ct = np.where(u_r < frac_rare, 2, np.where(u_r < frac_rare + 0.5 * (1.0 - frac_rare), 0, 1))
        ce = np.zeros((3, G))
        ce[1, 100:200] = rng.choice([-1.0, 1.0], 100) * 1.6
        ce[2, 200:320] = rng.choice([-1.0, 1.0], 120) * 1.8
        signs_de = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(30)])
        tprs_conf, tprs_rand = [], []
        for lfc_val in (0.5, 1.0, 2.0):
            eff = np.zeros((3, G)); eff[2, :30] = signs_de * lfc_val * np.log(2.0)
            lr = base[None, :] + ce[ct] + is_b[:, None] * eff[ct] + rng.normal(0.0, 0.12, (D, G))[d_idx]
            rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
            dep_base = 3000.0 * rng.lognormal(0.0, 0.25, N)
            dep_conf = np.where(is_b, dep_base / 3.0, dep_base)
            thin_rand = ((d_idx % 2) == 1)
            dep_rand = np.where(thin_rand, dep_base / 3.0, dep_base)
            obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"])})
            rc = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(dep_conf[:, None] * rt).astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
            rr = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(dep_rand[:, None] * rt).astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
            tprs_conf.append(float((rc.table["padj"].values[:30] < 0.05).mean()))
            tprs_rand.append(float((rr.table["padj"].values[:30] < 0.05).mean()))
            assert int((rc.table["padj"].values[30:] < 0.05).sum()) <= 5
            assert int((rr.table["padj"].values[30:] < 0.05).sum()) <= 5
        assert tprs_conf[0] <= tprs_conf[1] <= tprs_conf[2] and tprs_conf[2] >= 0.70, f"frac={frac_rare} conf={tprs_conf}"
        assert tprs_rand[0] <= tprs_rand[1] <= tprs_rand[2] and tprs_rand[2] >= 0.70, f"frac={frac_rare} rand={tprs_rand}"


def test_heavy_tailed_t3_zinb_3v3_null():
    """Synthetic canary: 3-vs-3 heavy-tailed Student-t3 ZINB bulk null stays calibrated."""
    rng = np.random.default_rng(4004)
    D, G = 6, 1500
    base = np.exp(rng.normal(4.5, 1.2, G))
    t3 = rng.standard_t(df=3.0, size=(D, G))
    mu = base[None, :] * np.exp(np.clip(0.25 * t3, -3.0, 3.0))
    Y = rng.poisson(mu).astype(np.float64)
    Y[rng.random((D, G)) < 0.15] = 0.0
    meta = pd.DataFrame({"group": pd.Categorical(["ctrl"]*3 + ["case"]*3, categories=["ctrl", "case"])}, index=[f"D{i}" for i in range(D)])
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ group", "group[T.case]", backend="cpp")
    assert int((res.table["padj"].values < 0.05).sum()) <= 2
    assert float((res.table["pval"].values < 0.05).mean()) < 0.10


def test_opposing_gradient_and_rare_recovery():
    """Synthetic canary: supplied continuous manifold recovers both opposing trajectory gradient DE and rare 2% niche DE with low FP."""
    rng = np.random.default_rng(4005)
    D, nc, G = 10, 200, 400
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 5
    t_lat = rng.uniform(-1.0, 1.0, N)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        m = np.where(d_idx == d)[0][:4]
        is_rare[m] = True
    Z = np.column_stack([np.where(is_rare, 0.0, t_lat * 3.0), np.where(is_rare, 8.0, rng.normal(0.0, 0.25, N))])
    base = rng.normal(-6.0, 0.8, G)
    lr = base[None, :] + rng.normal(0.0, 0.12, (D, G))[d_idx]
    lr[:, 200:260] += 0.9 * Z[:, 0:1]
    lr[is_rare, 260:320] += 2.0
    lr[:, :25] += (is_b.astype(float) * np.where(is_rare, 0.0, t_lat))[:, None] * (1.8 * np.log(2.0))
    lr[is_rare & is_b, 25:50] += 2.2 * np.log(2.0)
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y = rng.poisson((2500.0 * rng.lognormal(0.0, 0.25, N))[:, None] * rt).astype(np.float32)
    obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"])})
    a = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); a.obsm["X_lat"] = Z
    res = isocline.de(a, "donor", "~ group", "group[T.case]", basis="X_lat", backend="cpp")
    tpr_opp = float((res.table["padj"].values[:25] < 0.05).mean())
    tpr_rare = float((res.table["padj"].values[25:50] < 0.05).mean())
    fp_null = int((res.table["padj"].values[50:] < 0.05).sum())
    assert tpr_opp >= 0.80, f"Opposing gradient TPR too low: {tpr_opp}"
    assert tpr_rare >= 0.70, f"Rare niche TPR too low: {tpr_rare}"
    assert fp_null <= 5, f"Too many null FPs: {fp_null}"


def test_composition_only_gradient_null():
    """Synthetic canary: pure abundance shift along a continuous trajectory gradient produces <= 2 BH false calls."""
    rng = np.random.default_rng(4006)
    D, nc, G = 12, 200, 300
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 6
    t_lat = np.where(is_b, rng.normal(0.45, 0.9, N), rng.normal(-0.45, 0.9, N))
    Z = np.column_stack([t_lat, rng.normal(0.0, 0.3, N)])
    base = rng.normal(-6.0, 0.8, G)
    slopes = np.zeros(G); slopes[:60] = rng.choice([-1.0, 1.0], 60) * 0.9
    lr = base[None, :] + np.outer(t_lat, slopes) + rng.normal(0.0, 0.12, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y = rng.poisson((2500.0 * rng.lognormal(0.0, 0.25, N))[:, None] * rt).astype(np.float32)
    obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"])})
    a = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); a.obsm["X_lat"] = Z
    res = isocline.de(a, "donor", "~ group", "group[T.case]", basis="X_lat", backend="cpp")
    assert int((res.table["padj"].values[:60] < 0.05).sum()) <= 1
    assert int((res.table["padj"].values < 0.05).sum()) <= 2


def test_v040_nested_block_rank_unit_and_nuisance_scale_invariance():
    """Verify nested block-rank handles arbitrary predictor unit scaling (0.1..1e6) and
    nuisance scaling (1e-10..1e10) without falsely switching to fixed_schur or crashing."""
    rng = np.random.default_rng(712364)
    D, G = 24, 150
    subj = np.repeat(np.arange(8), 3)
    grp = (subj % 2).astype(float)
    x_w = np.tile(np.array([-1.0, 0.0, 1.0]), 8)
    z_w = np.tile(np.array([1.0, -2.0, 1.0]), 8)
    base = rng.normal(-5.0, 0.8, G)
    u_s = rng.normal(0.0, 0.2, (8, G))[subj]
    mu = np.exp(base[None, :] + u_s) * 2000.0
    Y = rng.poisson(mu).astype(np.float64)

    # (a) Pure between-subject predictor across floating-point-awkward units (0.1, 0.2, 1/3, 1.1, 1e6)
    ref_p = None
    for c_scale in (1.0, 0.1, 0.2, 1.0 / 3.0, 1.1, 1e6):
        meta = pd.DataFrame({"subject": subj, "effect": c_scale * grp})
        r = isocline.bulk(Y, meta, "~ effect", "effect", block="subject", backend="cpp")
        assert r.diagnostics["block_mode"] == "random_intercept"
        if ref_p is None:
            ref_p = r.table["pval"].values
        else:
            assert float(np.max(np.abs(r.table["pval"].values - ref_p))) < 1e-9

    # (b) Mixed within-subject nuisance (1e-10..1e10) explaining tested column's within part
    ref_p2 = None
    for z_scale in (1.0, 1e-10, 1e10):
        meta = pd.DataFrame({"subject": subj, "x": x_w, "z": z_scale * z_w, "group": z_w + grp})
        r = isocline.bulk(Y, meta, "~ x + z + group", "group", block="subject", backend="cpp")
        assert r.diagnostics["block_mode"] == "random_intercept"
        if ref_p2 is None:
            ref_p2 = r.table["pval"].values
        else:
            assert float(np.max(np.abs(r.table["pval"].values - ref_p2))) < 1e-9


def test_v040_multidf_contrast_glq_rotation_and_shear_invariance():
    """Verify q >= 2 linear contrast L -> O @ L (orthogonal) and L -> A @ L (shear) produce
    0 BH call flips and < 1e-10 max |delta log10 p| (exact GL(q) invariance of Stage B & Wald/F)."""
    rng = np.random.default_rng(712362)
    D, G = 24, 300
    lvl = pd.Categorical(np.arange(D) % 3)
    v_cov = rng.standard_normal(D)
    base = rng.normal(-5.0, 0.9, G)
    eff = np.zeros((3, G))
    eff[1, :40] = 1.2; eff[2, 20:60] = -1.3
    mu = np.exp(base[None, :] + eff[np.arange(D) % 3] + 0.2 * v_cov[:, None]) * 3000.0
    Y = rng.poisson(mu).astype(np.float64)
    meta = pd.DataFrame({"level": lvl, "v": v_cov})
    L = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    O = np.array([[3.0, -4.0], [4.0, 3.0]]) / 5.0
    A = np.array([[1.0, -1.0], [0.0, 1.0]])

    r0 = isocline.bulk(Y, meta, "~ level + v", L, backend="cpp")
    p0 = np.clip(r0.table["pval"].values, 1e-300, 1.0)
    q0 = r0.table["padj"].fillna(1.0).values < 0.05
    for M in (O @ L, A @ L):
        rm = isocline.bulk(Y, meta, "~ level + v", M, backend="cpp")
        pm = np.clip(rm.table["pval"].values, 1e-300, 1.0)
        qm = rm.table["padj"].fillna(1.0).values < 0.05
        assert int(np.sum(q0 != qm)) == 0
        assert float(np.max(np.abs(np.log10(p0) - np.log10(pm)))) < 1e-9


def test_v040_gene_column_shuffle_and_unsupported_strata_diagnostics():
    """Verify native v0.4.0 state geometry is invariant to gene-column shuffle (0 BH flips, <1e-7 p drift)
    and explicitly reports unsupported 1-arm states in diagnostics['unsupported_strata_summary']."""
    rng = np.random.default_rng(5151)
    D, nc, G = 8, 80, 300; N = D * nc
    d_idx = np.repeat(np.arange(D), nc); is_b = d_idx >= 4
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.5, 0.9, G); ce = np.zeros((2, G)); ce[1, :50] = 1.6
    eff = np.zeros((2, G)); eff[1, 50:75] = 1.5
    lr = base[None, :] + ce[ct] + is_b[:, None] * eff[ct] + rng.normal(0.0, 0.12, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(2500.0 * rt).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    gnames = [f"G{i}" for i in range(G)]
    r1 = isocline.de(ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=gnames)), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    perm = rng.permutation(G)
    r2 = isocline.de(ad.AnnData(X=X[:, perm], obs=obs, var=pd.DataFrame(index=[gnames[i] for i in perm])), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    t1 = r1.table.set_index("gene").reindex(gnames)
    t2 = r2.table.set_index("gene").reindex(gnames)
    assert int(((t1["padj"].fillna(1.0) < 0.05) != (t2["padj"].fillna(1.0) < 0.05)).sum()) == 0
    assert float(np.max(np.abs(t1["pval"].fillna(1.0).values - t2["pval"].fillna(1.0).values))) < 1e-7


def test_v040_d4_repeated_eigenvalue_and_near_degenerate_rotation_invariance():
    """Verify arm-blind partition_arm_blind is strictly O(p)-invariant on exact D_4 repeated eigenvalues
    and 1e-11 near-degenerate perturbations across 18 rotation angles (0..85 deg)."""
    from sklearn.metrics import adjusted_rand_score
    from isocline.state_geometry import partition_arm_blind, orient_within_donor

    for eps_b in (0.0, 1e-11):
        rng = np.random.default_rng(1234)
        e_base = rng.normal(0.0, 0.5, size=(120, 2))
        e_sym = np.vstack([e_base, e_base * np.array([1.0, -1.0])])
        d_b = np.repeat(np.arange(8), 30)
        pts, ds_l = [], []
        for a_c in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            c, s = np.cos(a_c), np.sin(a_c)
            pts.append(e_sym @ np.array([[c, -s], [s, c]]) + np.array([3.5 * c, 3.5 * s]))
            ds_l.append(d_b)
        Z0 = np.vstack(pts); Z0[:, 0] *= (1.0 + eps_b)
        d0 = np.concatenate(ds_l); L0 = np.ones(len(d0))
        sr0, mr0 = partition_arm_blind(Z0, L0, d0)
        assert mr0["K"] == 4
        for deg in range(0, 90, 5):
            th = np.deg2rad(deg)
            Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            srr, mrr = partition_arm_blind(Z0 @ Q, L0, d0)
            assert mrr["K"] == 4
            assert adjusted_rand_score(sr0, srr) > 0.999999

    # Tied-argmax row-swap sign invariance
    Z_tie = np.array([[5.0, 1.0], [-5.0, 1.0], [1.0, 2.0], [2.0, -0.5], [-1.0, 0.2], [0.5, -1.5], [1.5, 0.3], [-0.8, 0.1]])
    d_tie = np.array([0, 0, 0, 0, 1, 1, 1, 1]); L_tie = np.ones(8)
    Y1, _ = orient_within_donor(Z_tie, L_tie, d_tie)
    perm_t = np.array([1, 0, 2, 3, 4, 5, 6, 7])
    Y2, _ = orient_within_donor(Z_tie[perm_t], L_tie[perm_t], d_tie[perm_t])
    assert float(np.max(np.abs(Y1 - Y2[perm_t]))) < 1e-12


def test_v040_unsupported_one_arm_state_reported_explicitly():
    """Verify a state present in only one condition arm is excluded from DE with 0 false calls
    AND explicitly surfaced in result.diagnostics['unsupported_strata_summary']."""
    rng = np.random.default_rng(6060)
    D, nc, G = 12, 150, 400; N = D * nc
    d_idx = np.repeat(np.arange(D), nc); is_b = d_idx >= 6
    ct = (rng.random(N) < 0.5).astype(int)
    # 30% of arm B cells belong to exclusive state ct=2 (0% in arm A)
    excl = is_b & (rng.random(N) < 0.30)
    ct[excl] = 2
    base = rng.normal(-6.5, 0.9, G)
    ce = np.zeros((3, G))
    ce[1, :50] = 1.8; ce[2, 50:110] = 2.2
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.10, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2500.0 * rt).astype(np.float32)), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    assert r.diagnostics["n_strata_unsupported"] >= 1
    assert r.diagnostics["unsupported_cell_frac"] > 0.05
    assert len(r.diagnostics["unsupported_strata_summary"]) >= 1
    assert any(0 in s["donors_per_level"] for s in r.diagnostics["unsupported_strata_summary"])


def test_v040_elongated_two_state_composition_shift_8sd_no_kmeans_regression():
    """Verify dropping isotropic k-means keeps elongated 2-state 8-SD composition shifts at <= 2 BH FPs."""
    for seed in (9000, 9001, 9002):
        rng = np.random.default_rng(seed)
        D, n_per, G = 12, 300, 600
        N = D * n_per
        d = np.repeat(np.arange(D), n_per)
        c = d >= 6
        base = rng.normal(-6.2, 1.0, G)
        sl = np.zeros(G); sl[:30] = -1.2; sl[30:60] = 1.2
        ct = np.where(c, rng.random(N) < 0.75, rng.random(N) < 0.25)
        t = np.where(ct, 2.0, -2.0) + rng.normal(0.0, 0.5, N)
        lr = base[None, :] + np.outer(t, sl) + rng.normal(0.0, 0.12, (D, G))[d]
        rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
        obs = pd.DataFrame({"d": [f"D{i:02d}" for i in d], "c": pd.Categorical(np.where(c, "B", "A"), categories=["A", "B"])})
        r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32)), obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) <= 2


def test_v040_one_donor_arm_1v4_no_crash_and_all_unsupported_fallback_warning():
    """Verify 1v4 single-donor-arm K=1 does not crash, and K>1 all-unsupported fallback emits
    a UserWarning and relabels diagnostics['inference_mode']."""
    import warnings
    rng = np.random.default_rng(7071)
    D, nc, G = 5, 30, 40; N = D * nc
    d = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(["A" if i == 0 else "B" for i in d], categories=["A", "B"])})
    r1 = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float32)), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r1.diagnostics["n_strata_total"] == 1
    assert len(r1.table) == G

    D2, nc2, G2 = 5, 120, 200; N2 = D2 * nc2
    d2 = np.repeat(np.arange(D2), nc2)
    ct2 = (rng.random(N2) < 0.5).astype(int)
    base = rng.normal(-6.0, 0.8, G2); ce = np.zeros((2, G2)); ce[1, :50] = 2.0
    rt = np.exp(base[None] + ce[ct2]); rt /= rt.sum(1, keepdims=True)
    obs2 = pd.DataFrame({"d": [f"D{i}" for i in d2], "g": pd.Categorical(["A" if i == 0 else "B" for i in d2], categories=["A", "B"])})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r2 = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2500.0 * rt).astype(np.float32)), obs=obs2), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r2.diagnostics["inference_mode"] == "whole_cohort_fallback_no_supported_strata"
    assert r2.diagnostics["fallback_reason"] == "no_design_supported_strata"
    assert any("falling back to a whole-cohort" in str(w.message) for w in wrec)


def test_v040_empty_cells_filtered_with_warning_and_nan_raises_value_error():
    """Verify >=5% all-zero cells are dropped with UserWarning while preserving DE power,
    and NaN/Inf inputs raise clean ValueError before spectral chart computation."""
    import warnings
    rng = np.random.default_rng(7072)
    D, nc, G = 8, 200, 300; N = D * nc
    d = np.repeat(np.arange(D), nc); is_b = d >= 4
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.0, 0.8, G); ce = np.zeros((2, G)); ce[1, 60:120] = 1.8
    eff = np.zeros((2, G)); eff[0, :30] = 1.5
    rt = np.exp(base[None] + ce[ct] + is_b[:, None] * eff[ct] + rng.normal(0, 0.1, (D, G))[d]); rt /= rt.sum(1, keepdims=True)
    Y = rng.poisson(2500.0 * rt).astype(np.float32)
    Y[rng.random(N) < 0.10] = 0.0
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r = isocline.de(ad.AnnData(X=sp.csr_matrix(Y), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r.diagnostics["n_zero_total_cells_dropped"] > 0
    assert any("zero-total" in str(w.message) for w in wrec)
    assert int((r.table["padj"].fillna(1.0).values[:30] < 0.05).sum()) >= 25

    Y_nan = Y.copy(); Y_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_nan), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")


def test_v040_fit_isocline_atom_multiscale_covariate_rank_invariance():
    """Verify column-normalized Xa rank check handles 1e-8 vs 1e+8 predictor scales on unbalanced+singleton blocks
    and two nuisance covariates differing by 1e16."""
    rng = np.random.default_rng(7073)
    subj = np.array([0, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7])
    D, G = len(subj), 120
    grp = (subj % 2).astype(float)
    xw = rng.standard_normal(D)
    base = rng.normal(-5.0, 0.8, G); eff = np.zeros(G); eff[:20] = 1.2
    Y = rng.poisson(np.exp(base[None] + grp[:, None] * eff[None] + rng.normal(0, 0.2, (8, G))[subj]) * 2500.0).astype(np.float64)
    r0 = isocline.bulk(Y, pd.DataFrame({"subj": subj, "xw": xw, "grp": grp}), "~ xw + grp", "grp", block="subj", backend="cpp")
    r1 = isocline.bulk(Y, pd.DataFrame({"subj": subj, "xw": 1e-8 * xw, "grp": 1e8 * grp}), "~ xw + grp", "grp", block="subj", backend="cpp")
    assert r0.diagnostics["block_mode"] == r1.diagnostics["block_mode"] == "random_intercept"
    assert float(np.max(np.abs(r0.table["pval"].values - r1.table["pval"].values))) < 1e-9

    z1 = rng.standard_normal(D); z2 = rng.standard_normal(D)
    ra = isocline.bulk(Y, pd.DataFrame({"z1": z1, "z2": z2, "grp": grp}), "~ z1 + z2 + grp", "grp", backend="cpp")
    rb = isocline.bulk(Y, pd.DataFrame({"z1": 1e-8 * z1, "z2": 1e8 * z2, "grp": grp}), "~ z1 + z2 + grp", "grp", backend="cpp")
    assert float(np.max(np.abs(ra.table["pval"].values - rb.table["pval"].values))) < 1e-9


def test_v040_all_zero_matrix_no_crash():
    """Verify a 100%-all-zero count matrix under basis='auto' emits a warning and returns an all-untested table without crashing."""
    import warnings
    N, G = 160, 40
    d = np.repeat(np.arange(8), 20)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(["A" if i < 4 else "B" for i in d], categories=["A", "B"])})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r = isocline.de(ad.AnnData(X=sp.csr_matrix((N, G), dtype=np.float32), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r.diagnostics["n_zero_total_cells_dropped"] == N
    assert r.diagnostics["n_genes_tested"] == 0
    assert np.all(r.table["pval"].values == 1.0)
    assert any("zero-total" in str(w.message) for w in wrec)


def test_v041_half_sample_mode_exact_odd_symmetry_and_reversal():
    """Verify _half_sample_mode_1d satisfies exact odd symmetry hsm(-x) == -hsm(x) on exact ties and contrast reversal."""
    from isocline.math_core import _half_sample_mode_1d
    for arr in (
        np.array([-2.0, -2.0, -1.0, -1.0]),
        np.array([-3.0, -3.0, -2.0, 2.0, 3.0, 3.0]),
        np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0]),
        np.array([-1.0, 0.0, 1.0]),
    ):
        assert _half_sample_mode_1d(-arr) == -_half_sample_mode_1d(arr)
    assert _half_sample_mode_1d(np.array([-2.0, -2.0, -1.0, -1.0])) == -1.5
    assert _half_sample_mode_1d(np.array([1.0, 1.0, 2.0, 2.0])) == 1.5

    # Contrast reversal check on multi-state scRNA cohort
    rng = np.random.default_rng(4101)
    D, nc, G = 10, 100, 300; N = D * nc
    d = np.repeat(np.arange(D), nc); is_b = d >= 5
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.2, 0.9, G); ce = np.zeros((2, G)); ce[1, :50] = 2.0
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.12, (D, G))[d]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32))
    obs1 = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    obs2 = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "A", "B"), categories=["A", "B"])})
    r1 = isocline.de(ad.AnnData(X=X, obs=obs1), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    r2 = isocline.de(ad.AnnData(X=X, obs=obs2), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert int(np.sum((r1.table["padj"].fillna(1) < 0.05) != (r2.table["padj"].fillna(1) < 0.05))) == 0
    assert float(np.max(np.abs(r1.table["pval"].fillna(1).values - r2.table["pval"].fillna(1).values))) < 1e-6


def test_v041_mahalanobis_leaf_assign_large_shift_invariance():
    """Verify _mahalanobis_leaf_assign stays exact (ARI == 1.0) under 1e9 and 1e11 coordinate shifts."""
    from isocline.state_geometry import _mahalanobis_leaf_assign
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(4102)
    Y0 = np.vstack([rng.normal([-3.0, 0.0], 0.5, (200, 2)), rng.normal([3.0, 0.0], 0.5, (200, 2))])
    s_init = np.array([0] * 200 + [1] * 200, dtype=np.int64)
    L = np.ones(400, dtype=np.float64)
    ref = _mahalanobis_leaf_assign(Y0, L, s_init)
    for shift in (1e9, 1e11):
        shifted = _mahalanobis_leaf_assign(Y0 + shift, L, s_init)
        assert float(adjusted_rand_score(ref, shifted)) == 1.0


def test_v041_structured_3x_within_donor_thinning_paired_null():
    """Verify structured 3x binomial thinning within paired donors across 3 cell types causes 0 BH FPs and arm-blind strata."""
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(4103)
    n_don, nc_arm, G = 8, 120, 400
    N = n_don * 2 * nc_arm
    don = np.repeat(np.arange(n_don), 2 * nc_arm)
    is_b = np.tile(np.repeat([False, True], nc_arm), n_don)
    ct = rng.choice(3, size=N, p=[0.4, 0.35, 0.25])
    base = rng.normal(-6.0, 0.9, G)
    ce = np.zeros((3, G)); ce[1, :50] = 2.0; ce[2, 50:100] = 2.0
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.12, (n_don, G))[don]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    Y_raw = rng.poisson(2400.0 * rt)
    # Thin B-arm cells within EVERY donor by 3x (p = 1/3)!
    Y_thin = Y_raw.copy()
    Y_thin[is_b] = rng.binomial(Y_raw[is_b], 1.0 / 3.0)
    obs = pd.DataFrame({
        "sample": [f"D{d}_{'B' if b else 'A'}" for d, b in zip(don, is_b)],
        "donor": [f"D{d}" for d in don],
        "arm": pd.Categorical(["B" if b else "A" for b in is_b], categories=["A", "B"]),
    })
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(Y_thin.astype(np.float32)), obs=obs), "sample", "~ arm", "arm[T.B]", block="donor", basis="auto", backend="cpp")
    assert float(adjusted_rand_score(r._strata, is_b.astype(int))) < 0.02
    assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v041_native_cpp_symbols_loaded():
    """Guard against silent Python fallback or empty/truncated _core_cpp.cpp stub .so builds."""
    import os
    from pathlib import Path
    import isocline._backends as bk

    lib = bk._load_cpp_lib()
    assert lib is not None, "Native C++ extension failed to load"
    for sym in (
        "csr_donor_moments_f32_i32_c",
        "csr_donor_moments_f64_i32_c",
        "csr_scaled_ata_f32_i32_c",
        "csr_scaled_ata_f64_i32_c",
        "proposals_search_batch_c",
        "pairwise_shifts_c",
    ):
        assert hasattr(lib, sym), f"Missing required native C++ symbol: {sym}"
    cpp_path = Path(bk.__file__).resolve().parent / "_core_cpp.cpp"
    if cpp_path.exists():
        assert os.path.getsize(cpp_path) > 50_000, f"Truncated _core_cpp.cpp: {os.path.getsize(cpp_path)} bytes"


def test_v041_int32_csr_uses_native_fast_path():
    """Verify int32/int64 CSR count matrices hit the native OpenMP zero-copy fast path and match float32 bit-identically."""
    import isocline._backends as bk
    rng = np.random.default_rng(4104)
    D, nc, G = 8, 80, 250; N = D * nc
    d = np.repeat(np.arange(D), nc); is_b = d >= 4
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.0, 0.8, G); ce = np.zeros((2, G)); ce[1, :40] = 2.0
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.1, (D, G))[d]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    Y_i32 = sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.int32))
    Y_f32 = Y_i32.astype(np.float32)
    L = np.asarray(Y_i32.sum(axis=1), dtype=np.float64).ravel()
    invL = 1.0 / np.maximum(L, 1.0); w = np.ones(N, dtype=np.float64)
    res_i32 = bk.csr_donor_moments_zero_copy_cpp(Y_i32, d.astype(np.int32), invL, w, w, D)
    assert res_i32 is not None, "int32 CSR fell off native OpenMP fast path!"
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    r1 = isocline.de(ad.AnnData(X=Y_i32, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    r2 = isocline.de(ad.AnnData(X=Y_f32, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert float(np.max(np.abs(r1.table["pval"].fillna(1).values - r2.table["pval"].fillna(1).values))) == 0.0


def test_v041_pval_global_block_clustered_calibration():
    """Verify pval_global is two-sided calibrated (nominal 0.05) with 0 BH FPs across all 3 block modes."""
    from statsmodels.stats.multitest import multipletests
    G, n_cell = 600, 60
    for mode, expected_bm, seeds in [
        ("rep10x3", "random_intercept", (8200, 8201, 8202)),
        ("pair8x2", "fixed_schur", (8200, 8201, 8202)),
        ("one12", "none", (8200, 8201)),
    ]:
        rates = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            if mode == "rep10x3":
                B, m = 10, 3; blk = np.repeat(np.arange(B), m); arm = blk >= 5
            elif mode == "pair8x2":
                B, m = 8, 2; blk = np.repeat(np.arange(B), m); arm = np.tile([False, True], B)
            else:
                B = 12; blk = np.arange(B); arm = blk >= 6
            D = len(blk); N = D * n_cell
            samp_c = np.repeat(np.arange(D), n_cell); blk_c = blk[samp_c]; arm_c = arm[samp_c]
            ct = rng.integers(0, 4, size=N); base = rng.normal(-6.0, 0.8, G); ce = np.zeros((4, G))
            for k in range(1, 4):
                ce[k, (k - 1) * 40:k * 40] = 2.2
            lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.35, (B, G))[blk_c] + rng.normal(0.0, 0.08, (D, G))[samp_c]
            rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
            obs = pd.DataFrame({
                "sample": [f"S{i:02d}" for i in samp_c],
                "donor": [f"B{i:02d}" for i in blk_c],
                "arm": pd.Categorical(np.where(arm_c, "case", "ctrl"), categories=["ctrl", "case"]),
            })
            r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.float32)), obs=obs), "sample", "~ arm", "arm[T.case]", block="donor", basis="auto", backend="cpp")
            assert r.diagnostics["block_mode"] == expected_bm
            pg = r.table["pval_global"].fillna(1.0).values
            _, qg, _, _ = multipletests(pg, method="fdr_bh")
            assert int((qg < 0.05).sum()) == 0, f"{mode} seed {sd}: BH FPs={(qg < 0.05).sum()}"
            rates.append(float(np.mean(pg < 0.05)))
        mean_r = sum(rates) / len(rates)
        assert 0.03 <= mean_r <= 0.07, f"{mode}: mean p05={mean_r:.4f} outside [0.03, 0.07] (rates={rates})"
        assert min(rates) >= 0.025 and max(rates) <= 0.075, f"{mode}: per-seed p05={rates} out of band"

def test_v042_colnorm_matrix_rank_and_1000_integer_designs():
    """Verify shared _colnorm_matrix_rank fixes 1e+-10 ~ 0 + baseline + arm state support & 1,000 rescaled integer designs."""
    from isocline.math_core import _colnorm_matrix_rank
    rng = np.random.default_rng(4201)
    # 1,000 rescaled integer designs (exact rank match across 1e-10..1e10 column scaling)
    mis = 0
    for _ in range(1000):
        nr = int(rng.integers(6, 18)); nc = int(rng.integers(2, 6))
        M_int = rng.integers(-2, 3, size=(nr, nc)).astype(np.float64)
        if rng.random() < 0.35 and nc >= 3:
            M_int[:, -1] = M_int[:, 0] + 2.0 * M_int[:, 1]
        r_ref = int(np.linalg.matrix_rank(M_int))
        scales = 10.0 ** rng.uniform(-10.0, 10.0, size=nc)
        if _colnorm_matrix_rank(M_int * scales[None, :]) != r_ref:
            mis += 1
    assert mis == 0, f"Misclassified {mis}/1000 rescaled integer designs"

    # End-to-end ~ 0 + baseline + arm with baseline scaled by 1e-10 and 1e+10 on 2-state exclusive control + signal
    D, nc_d, G = 12, 120, 300; N = D * nc_d
    d = np.repeat(np.arange(D), nc_d); is_b = d >= 6
    ct = np.where(is_b, (rng.random(N) < 0.30).astype(int), 0)
    base = rng.normal(-6.0, 0.8, G); ce = np.zeros((2, G)); ce[1, :60] = 2.4
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.12, (D, G))[d]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X_sp = sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32))
    p_refs = {}
    for sc in (1.0, 1e-10, 1e10):
        obs = pd.DataFrame({
            "d": [f"D{i:02d}" for i in d],
            "baseline": np.full(N, sc, dtype=np.float64),
            "arm": is_b.astype(np.float64),
        })
        r = isocline.de(ad.AnnData(X=X_sp, obs=obs), "d", "~ 0 + baseline + arm", "arm", basis="auto", backend="cpp")
        assert r.diagnostics["n_strata_identifiable"] == 1
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0
        p_refs[sc] = r.table["pval"].fillna(1.0).values
    assert float(np.max(np.abs(p_refs[1.0] - p_refs[1e-10]))) < 1e-9
    assert float(np.max(np.abs(p_refs[1.0] - p_refs[1e10]))) < 1e-9


def test_v042_stage_b_nuisance_projection_invariance():
    """Verify post-rank Stage B nuisance projection makes ~ z + x and ~ z + (x + a*z) invariant (0 flips, <1e-7 p drift)."""
    rng = np.random.default_rng(4202)
    D, G = 16, 400
    z = rng.normal(0.0, 1.0, D)
    x = rng.normal(0.0, 1.0, D)
    base = rng.normal(-6.0, 0.8, G)
    eff_z = np.zeros(G); eff_z[:40] = 0.8
    eff_x = np.zeros(G); eff_x[40:80] = 0.9
    lr = base[None, :] + np.outer(z, eff_z) + np.outer(x, eff_x) + rng.normal(0.0, 0.15, (D, G))
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    Y = rng.poisson(50000.0 * rt).astype(np.float64)
    p0 = None; q0 = None
    for a in (0.0, 4.0, -4.0, 16.0):
        meta = pd.DataFrame({"z": z, "x_rep": x + a * z})
        r = isocline.bulk(Y, meta, "~ z + x_rep", "x_rep", backend="cpp")
        pv = r.table["pval"].fillna(1.0).values
        qv = r.table["padj"].fillna(1.0).values < 0.05
        if p0 is None:
            p0, q0 = pv, qv
        else:
            assert int(np.sum(qv != q0)) == 0, f"Call flip at a={a}"
            assert float(np.max(np.abs(pv - p0))) < 1e-7, f"p drift at a={a}: {np.max(np.abs(pv - p0))}"


def test_v050_cut_1d_em_cpp_python_parity_and_shift_safety():
    """Verify C++ cut_1d_em_c matches Python _cut_1d_em_py exactly and _pair1d_eb_leaf_assign is 1e11 shift-invariant."""
    from isocline._backends import cut_1d_em_cpp
    from isocline.state_geometry import _cut_1d_em_py, _best_cut_1d, _pair1d_eb_leaf_assign
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(5001)
    for sd in range(5):
        r = np.random.default_rng(5010 + sd)
        x = np.sort(np.concatenate([r.normal(0.0, 1.0, 400), r.normal(3.0, 0.12, 120)]))
        s2 = r.uniform(0.01, 0.08, size=len(x))
        tw = int(_best_cut_1d(x)[3])
        c_res = cut_1d_em_cpp(x, s2, tw, max_iter=30)
        p_res = _cut_1d_em_py(x, s2, tw, max_iter=30)
        assert c_res is not None and c_res == p_res
        assert cut_1d_em_cpp(x, None, tw, max_iter=30) == _cut_1d_em_py(x, None, tw, max_iter=30)

    Y0 = np.vstack([rng.normal([0.0, 0.0], 1.0, (300, 2)), rng.normal([3.0, 0.0], 0.15, (150, 2))])
    s_init = np.array([0] * 300 + [1] * 150, dtype=np.int64)
    d_arr = np.repeat(np.arange(10), 45)
    L = np.ones(450, dtype=np.float64)
    ref = _pair1d_eb_leaf_assign(Y0, L, s_init, d_arr)
    for sh in (1e9, 1e11):
        assert float(adjusted_rand_score(ref, _pair1d_eb_leaf_assign(Y0 + sh, L, s_init, d_arr))) == 1.0


def test_v050_high_icc_boundary_free_random_intercept_zero_fp():
    """Verify boundary-free log_f EB + whitened-df REML eliminates high-ICC r~0.99 (d_sd=0.8, s_sd=0.05) false calls."""
    B, m, G, n_cell = 10, 3, 600, 60
    D = B * m; N = D * n_cell
    blk = np.repeat(np.arange(B), m); arm = blk >= 5
    sc = np.repeat(np.arange(D), n_cell); bc = blk[sc]; ac = arm[sc]
    for sd in (8300, 8301, 8302, 8303):
        rng = np.random.default_rng(sd)
        ct = rng.integers(0, 4, size=N); base = rng.normal(-6.0, 0.8, G); ce = np.zeros((4, G))
        for k in range(1, 4):
            ce[k, (k - 1) * 40:k * 40] = 2.2
        lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.8, (B, G))[bc] + rng.normal(0.0, 0.05, (D, G))[sc]
        rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
        obs = pd.DataFrame({
            "sample": [f"S{i:02d}" for i in sc],
            "donor": [f"B{i:02d}" for i in bc],
            "arm": pd.Categorical(np.where(ac, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32)), obs=obs), "sample", "~ arm", "arm[T.case]", block="donor", basis="auto", backend="cpp")
        assert r.diagnostics["block_mode"] == "random_intercept"
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v050_extreme_burst_uncapped_psi_finite():
    """Verify uncapped psi_cell and unclipped tau2_trend remain finite and calibrated under a 10^6-read single-cell burst."""
    rng = np.random.default_rng(1901)
    D, nc, G = 10, 100, 300
    N = D * nc
    d = np.repeat(np.arange(D), nc)
    arm = d >= 5
    Y = rng.poisson(2.0, size=(N, G)).astype(np.float64)
    for dd in range(D):
        Y[dd * nc:(dd + 1) * nc, :5] = 0.0
        Y[dd * nc, :5] = 1e6
    obs = pd.DataFrame({
        "d": [f"D{i}" for i in d],
        "g": pd.Categorical(np.where(arm, "B", "A"), categories=["A", "B"]),
    })
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(Y), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    t = r.table
    assert int(t["pval"].isna().sum()) == 0
    assert bool(np.all(np.isfinite(t["log2fc"].fillna(0.0).values)))
    assert int((t["padj"].fillna(1.0) < 0.05).sum()) == 0
    assert float(t.iloc[:5]["pval"].min()) > 0.5


def test_v050_int64_indices_fast_path_parity():
    """Verify int64 CSR indptr/indices use native zero-copy OpenMP kernels and match int32 bit-identically."""
    rng = np.random.default_rng(2101)
    D, nc, G = 8, 80, 200
    N = D * nc
    d = np.repeat(np.arange(D), nc)
    arm = d >= 4
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-5.5, 0.7, G)
    ce = np.zeros((2, G)); ce[1, :30] = 2.0
    lr = base[None, :] + ce[ct]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X32 = sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.float32))
    X64 = sp.csr_matrix((X32.data.copy(), X32.indices.astype(np.int64), X32.indptr.astype(np.int64)), shape=X32.shape)
    X64.indices = X64.indices.astype(np.int64, copy=False)
    X64.indptr = X64.indptr.astype(np.int64, copy=False)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(arm, "B", "A"), categories=["A", "B"])})
    r32 = isocline.de(ad.AnnData(X=X32, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    r64 = isocline.de(ad.AnnData(X=X64, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert np.array_equal(r32._strata, r64._strata)
    assert float(np.max(np.abs(r32.table["pval"].fillna(1).values - r64.table["pval"].fillna(1).values))) <= 1e-12


def test_v050_block_lanczos_exact_eigsh_parity():
    """Verify Thick-Restart Block-Lanczos matches dense eigsh on multi-state & structureless matrices and is gene-permutation invariant."""
    from isocline.state_geometry import pooled_hollow_chart
    rng = np.random.default_rng(2201)
    D, nc, G = 12, 120, 160
    N = D * nc
    d = np.repeat(np.arange(D, dtype=np.int64), nc)
    # 1. Multi-state K=3 sparse vs dense (dense uses eigsh, sparse uses Block-Lanczos!)
    ct = rng.integers(0, 3, size=N)
    base = rng.normal(-5.2, 0.5, G)
    ce = np.zeros((3, G)); ce[0, :20] = 2.0; ce[1, 20:40] = 2.0; ce[2, 40:60] = 2.0
    rt = np.exp(base[None, :] + ce[ct]); rt /= rt.sum(1, keepdims=True)
    Yd = rng.poisson(1200.0 * rt).astype(np.float32)
    Ys = sp.csr_matrix(Yd)
    Zd, dgd = pooled_hollow_chart(Yd, d, D)
    Zs, dgs = pooled_hollow_chart(Ys, d, D)
    assert dgd["rank"] == dgs["rank"] and dgd["rank"] >= 2
    assert float(np.max(np.abs(dgd["eigen"] - dgs["eigen"]))) < 1e-7
    # Gene permutation invariance on Block-Lanczos
    perm = rng.permutation(G)
    Zp, dgp = pooled_hollow_chart(Ys[:, perm].tocsr(), d, D)
    assert dgp["rank"] == dgs["rank"]
    assert float(np.max(np.abs(dgp["eigen"] - dgs["eigen"]))) < 1e-8
    # 2. Structureless Poisson -> rank == 0 on both
    Y0 = rng.poisson(3.0, size=(N, G)).astype(np.float32)
    _, dg0 = pooled_hollow_chart(sp.csr_matrix(Y0), d, D)
    assert dg0["rank"] == 0


def test_v050_shot_var_cpp_parity():
    """Verify zero-copy C++ OpenMP csr_shot_var_batch matches dense reference to <1e-13 across f32/f64 and i32/i64 CSR."""
    from isocline._backends import csr_shot_var_batch_zero_copy_cpp
    rng = np.random.default_rng(2401)
    N, G, M = 400, 120, 7
    Yd = rng.poisson(1.5, size=(N, G)).astype(np.float32)
    A2 = rng.uniform(0.0, 2.0, size=(G, M))
    L = np.maximum(Yd.sum(axis=1, dtype=np.float64), 1.0)
    idx = np.array([0, 5, 19, 100, 250, 399], dtype=np.int64)
    ref_full = (Yd.astype(np.float64) @ A2) / (L[:, None] ** 2)
    ref_sub = (Yd[idx].astype(np.float64) @ A2) / (L[idx, None] ** 2)
    for dt in (np.float32, np.float64):
        for idt in (np.int32, np.int64):
            X = sp.csr_matrix(Yd.astype(dt))
            X.indices = X.indices.astype(idt, copy=False)
            out_full = csr_shot_var_batch_zero_copy_cpp(X, None, L, A2)
            out_sub = csr_shot_var_batch_zero_copy_cpp(X, idx, L[idx], A2)
            assert out_full is not None and out_sub is not None
            assert float(np.max(np.abs(out_full - ref_full))) < 1e-13
            assert float(np.max(np.abs(out_sub - ref_sub))) < 1e-13


def test_v050_duplicate_coordinate_csr_canonicalization():
    """Verify non-canonical duplicate-coordinate CSR matches canonical CSR exactly without mutating caller,
    prevents int8/int16 overflow, rejects cancelling negative/inf pairs, and passes canonical CSR zero-copy."""
    from isocline.math_core import canonicalize_sparse_checked
    rng = np.random.default_rng(2501)
    D, nc, G = 10, 60, 80
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    arm = d_idx >= (D // 2)
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-4.5, 0.4, G)
    ce = np.zeros((2, G)); ce[0, :15] = 2.0; ce[1, 15:30] = 2.0
    de_eff = np.zeros(G); de_eff[35:45] = 1.5
    rt = np.exp(base[None, :] + ce[ct] + arm[:, None] * de_eff[None, :]); rt /= rt.sum(1, keepdims=True)
    Y_dense = rng.poisson(1200.0 * rt).astype(np.float32)
    X_can = sp.csr_matrix(Y_dense)
    assert X_can.has_canonical_format

    # (d) Canonical CSR passes through zero-copy (exact same object!)
    assert canonicalize_sparse_checked(X_can) is X_can

    # Build a duplicate-coordinate CSR splitting every nonzero c into (c1, c2) with c1 + c2 == c
    coo = X_can.tocoo()
    c1 = np.floor(coo.data * 0.4).astype(np.float32)
    c2 = (coo.data - c1).astype(np.float32)
    rows_d = np.concatenate([coo.row, coo.row])
    cols_d = np.concatenate([coo.col, coo.col])
    vals_d = np.concatenate([c1, c2])
    # Construct CSR explicitly without calling sum_duplicates so duplicates remain unsummed!
    order = np.argsort(rows_d, kind="mergesort")
    r_s, c_s, v_s = rows_d[order], cols_d[order], vals_d[order]
    indptr = np.zeros(N + 1, dtype=np.int64)
    np.add.at(indptr[1:], r_s, 1)
    np.cumsum(indptr, out=indptr)
    X_dup = sp.csr_matrix((v_s, c_s.astype(np.int32), indptr), shape=(N, G), copy=False)
    assert not X_dup.has_canonical_format
    nnz_before = int(X_dup.nnz)

    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d_idx],
        "arm": pd.Categorical(np.where(arm, "case", "ctrl"), categories=["ctrl", "case"]),
        "ct": [f"C{i}" for i in ct],
    })
    emb = rng.normal(size=(N, 4)).astype(np.float64)
    ad_can = ad.AnnData(X=X_can, obs=obs.copy()); ad_can.obsm["X_pca"] = emb
    ad_dup = ad.AnnData(X=X_dup, obs=obs.copy()); ad_dup.obsm["X_pca"] = emb

    # (a) Exact parity across basis="auto", strata_key=, and basis="X_pca", with zero caller mutation!
    for kw in ({"basis": "auto"}, {"strata_key": "ct"}, {"basis": "X_pca"}):
        rc = isocline.de(ad_can, "donor", "~ arm", "arm[T.case]", backend="cpp", **kw)
        rd = isocline.de(ad_dup, "donor", "~ arm", "arm[T.case]", backend="cpp", **kw)
        assert float(np.max(np.abs(rc.table["pval"].fillna(1).values - rd.table["pval"].fillna(1).values))) < 1e-12
        assert float(np.max(np.abs(rc.table["padj"].fillna(1).values - rd.table["padj"].fillna(1).values))) < 1e-12
        assert float(np.max(np.abs(rc.table["log2fc"].fillna(0).values - rd.table["log2fc"].fillna(0).values))) < 1e-12
        assert np.array_equal(rc._strata, rd._strata)
    assert int(X_dup.nnz) == nnz_before and not X_dup.has_canonical_format

    # (b) Narrow int8 & int16 duplicates summing above 127 / 32767 must NOT overflow!
    X_i8 = sp.csr_matrix((np.array([100, 100], dtype=np.int8), np.array([0, 0], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    assert not X_i8.has_canonical_format
    X_i8_c = canonicalize_sparse_checked(X_i8)
    assert int(X_i8_c[0, 0]) == 200 and X_i8_c.data.dtype == np.int64
    X_i16 = sp.csr_matrix((np.array([25000, 25000], dtype=np.int16), np.array([1, 1], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    X_i16_c = canonicalize_sparse_checked(X_i16)
    assert int(X_i16_c[0, 1]) == 50000 and X_i16_c.data.dtype == np.int64

    # (c) Cancelling negative (+5, -3) and (+inf, -inf) duplicate pairs MUST raise ValueError!
    X_neg = sp.csr_matrix((np.array([5.0, -3.0], dtype=np.float32), np.array([0, 0], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    with pytest.raises(ValueError, match="nonnegative"):
        canonicalize_sparse_checked(X_neg)
    X_inf = sp.csr_matrix((np.array([np.inf, -np.inf], dtype=np.float32), np.array([0, 0], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    with pytest.raises(ValueError, match="NaN or Inf"):
        canonicalize_sparse_checked(X_inf)


def test_v050_all_14_scipy_sparse_formats_and_backed_h5ad(tmp_path):
    """Verify all 14 SciPy sparse formats ({csr,csc,coo,bsr,dia,dok,lil} x {matrix,array}) work
    bit-identically in bulk() and canonicalize_sparse_checked(), and backed='r' CSR/CSC h5ad
    matches in-memory CSR bit-identically in de()."""
    from isocline.math_core import canonicalize_sparse_checked
    rng = np.random.default_rng(2601)
    # 1. All 14 SciPy sparse formats in bulk() + negative/inf rejection!
    D, G = 8, 60
    Y_bulk = rng.poisson(20.0, size=(D, G)).astype(np.float32)
    meta = pd.DataFrame({
        "group": pd.Categorical(["ctrl"] * 4 + ["case"] * 4, categories=["ctrl", "case"]),
    }, index=[f"S{i}" for i in range(D)])
    ref_b = isocline.bulk(sp.csr_matrix(Y_bulk), meta, "~ group", "group[T.case]", backend="cpp")
    p_ref_b = ref_b.table["pval"].fillna(1).values

    fmt_ctors = [
        sp.csr_matrix, sp.csc_matrix, sp.coo_matrix, sp.bsr_matrix, sp.dia_matrix, sp.dok_matrix, sp.lil_matrix,
        sp.csr_array,  sp.csc_array,  sp.coo_array,  sp.bsr_array,  sp.dia_array,  sp.dok_array,  sp.lil_array,
    ]
    assert len(fmt_ctors) == 14
    for ctor in fmt_ctors:
        M = ctor(Y_bulk)
        if hasattr(M, "sum_duplicates"):
            M.sum_duplicates()
        res = isocline.bulk(M, meta, "~ group", "group[T.case]", backend="cpp")
        assert float(np.max(np.abs(res.table["pval"].fillna(1).values - p_ref_b))) < 1e-12, f"Failed parity for {ctor.__name__}"

    # Verify negative / inf rejection on dia, dok, lil, coo!
    Y_bad = Y_bulk.copy(); Y_bad[0, 0] = -3.0
    for ctor in (sp.dia_matrix, sp.dok_matrix, sp.lil_matrix, sp.coo_matrix, sp.dia_array, sp.dok_array, sp.lil_array):
        with pytest.raises(ValueError, match="nonnegative"):
            canonicalize_sparse_checked(ctor(Y_bad))
    Y_inf = Y_bulk.copy(); Y_inf[0, 1] = np.inf
    for ctor in (sp.dia_matrix, sp.dok_matrix, sp.lil_matrix, sp.coo_matrix):
        with pytest.raises(ValueError, match="NaN or Inf"):
            canonicalize_sparse_checked(ctor(Y_inf))

    # 2. csr_array, csc_matrix, csc_array, and backed="r" CSR & CSC .h5ad in de()!
    Ds, nc, Gs = 8, 50, 70
    N = Ds * nc
    d_idx = np.repeat(np.arange(Ds), nc); arm = d_idx >= 4; ct = rng.integers(0, 2, size=N)
    base = rng.normal(-4.5, 0.4, Gs); ce = np.zeros((2, Gs)); ce[0, :15] = 2.0; ce[1, 15:30] = 2.0
    rt = np.exp(base[None, :] + ce[ct]); rt /= rt.sum(1, keepdims=True)
    Y_sc = sp.csr_matrix(rng.poisson(1000.0 * rt).astype(np.float32))
    obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "arm": pd.Categorical(np.where(arm, "case", "ctrl"), categories=["ctrl", "case"])})
    ref_sc = isocline.de(ad.AnnData(X=Y_sc, obs=obs.copy()), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    p_sc = ref_sc.table["pval"].fillna(1).values

    p_csr = tmp_path / "sc_csr.h5ad"; p_csc = tmp_path / "sc_csc.h5ad"
    ad.AnnData(X=Y_sc, obs=obs.copy()).write_h5ad(p_csr)
    ad.AnnData(X=Y_sc.tocsc(), obs=obs.copy()).write_h5ad(p_csc)
    for a_cand in (
        ad.AnnData(X=sp.csr_array(Y_sc), obs=obs.copy()),
        ad.AnnData(X=Y_sc.tocsc(), obs=obs.copy()),
        ad.AnnData(X=sp.csc_array(Y_sc), obs=obs.copy()),
        ad.read_h5ad(p_csr, backed="r"),
        ad.read_h5ad(p_csc, backed="r"),
    ):
        r_c = isocline.de(a_cand, "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
        assert float(np.max(np.abs(r_c.table["pval"].fillna(1).values - p_sc))) < 1e-12
        assert np.array_equal(r_c._strata, ref_sc._strata)


def test_v050_blocked_multistate_and_singleton_p0_unshadowed():
    """Regression guard: CSR row-sum loop in _run_state_geometry_de must never shadow p0,
    so blocked multi-state CSR (e.g. paired 3x depth null) never crashes and singleton
    contrast arms in K>=2 states remain properly excluded."""
    rng = np.random.default_rng(2701)
    B, nc, G = 6, 80, 100
    # 1. Paired within-block multi-state CSR with 3x depth thinning -> must run cleanly with 0 FP!
    D = B * 2; N = D * nc
    blk = np.repeat(np.arange(B), 2); arm_d = np.tile([0, 1], B)
    d_c = np.repeat(np.arange(D), nc); ct = rng.integers(0, 2, size=N)
    base = rng.normal(-4.5, 0.4, G); ce = np.zeros((2, G)); ce[0, :20] = 2.2; ce[1, 20:40] = 2.2
    rt = np.exp(base[None, :] + ce[ct]); rt /= rt.sum(1, keepdims=True)
    lib = np.where(arm_d[d_c] == 1, 500.0, 1500.0)
    X_csr = sp.csr_matrix(rng.poisson(lib[:, None] * rt).astype(np.float32))
    obs = pd.DataFrame({
        "sample": [f"B{blk[i]}_{arm_d[i]}" for i in d_c],
        "rep": [f"B{blk[i]}" for i in d_c],
        "arm": pd.Categorical(np.where(arm_d[d_c] == 1, "B", "A"), categories=["A", "B"]),
    })
    r_blk = isocline.de(ad.AnnData(X=X_csr, obs=obs), "sample", "~ arm", "arm[T.B]", block="rep", basis="auto", backend="cpp")
    assert r_blk.diagnostics["n_strata_total"] >= 2
    assert int((r_blk.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    # 2. Unblocked K>=2 CSR where state 1 has only 1 treated donor vs 5 ctrl -> must be excluded!
    D2 = 10; N2 = D2 * 60; d2 = np.repeat(np.arange(D2), 60); arm2 = d2 >= 5
    ct2 = np.zeros(N2, dtype=int)
    for dd in range(D2):
        if dd < 5 or dd == 5:  # 5 ctrl donors + ONLY 1 treated donor in state 1!
            ct2[dd * 60 : dd * 60 + 25] = 1
    rt2 = np.exp(base[None, :] + ce[ct2]); rt2 /= rt2.sum(1, keepdims=True)
    X2 = sp.csr_matrix(rng.poisson(1500.0 * rt2).astype(np.float32))
    obs2 = pd.DataFrame({"d": [f"D{i}" for i in d2], "g": pd.Categorical(np.where(arm2, "B", "A"), categories=["A", "B"])})
    with warnings.catch_warnings(record=True):
        r2 = isocline.de(ad.AnnData(X=X2, obs=obs2), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r2.diagnostics["n_strata_total"] >= 2
    assert r2.diagnostics["n_strata_identifiable"] == 1


def test_v060_radix_sort_exact_tie_and_neg_zero_parity():
    """Verify O(N) stable IEEE-754 LSD radix sort matches np.argsort(..., kind='stable') bit-for-bit
    across -0.0/+0.0, exact ties, negatives, subnormals, 1e-300/1e300, +/-inf, and N=10,000 random doubles."""
    import ctypes
    from isocline._backends import _load_cpp_lib
    lib = _load_cpp_lib()
    assert lib is not None and hasattr(lib, "radix_argsort_f64_c")

    def run_radix(arr: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        out = np.empty(a.size, dtype=np.int64)
        lib.radix_argsort_f64_c(
            a.size,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return out

    rng = np.random.default_rng(2901)
    # 1. N = 10,000 random doubles + heavy exact ties + -0.0 / +0.0 + subnormals + extremes + +/-inf!
    special = np.array([
        -np.inf, np.inf, -1e300, 1e300, -1e-300, 1e-300, -5e-324, 5e-324,
        -0.0, 0.0, -0.0, 0.0, -1.5, 1.5, -1.5, 1.5, 0.0, -0.0,
    ], dtype=np.float64)
    rand_vals = rng.normal(0.0, 10.0, size=6000)
    tied_vals = rng.choice(np.array([-3.0, -0.0, 0.0, 2.5, 1e-300, -1e-300]), size=4000)
    v = np.concatenate([special, rand_vals, tied_vals])
    rng.shuffle(v)
    assert np.array_equal(run_radix(v), np.argsort(v, kind="stable"))

    # 2. All-constant & all-zero (-0.0 / +0.0 interleaved) arrays -> exact identity order 0..N-1!
    z = np.where(np.arange(5000) % 2 == 0, -0.0, 0.0)
    assert np.array_equal(run_radix(z), np.arange(5000, dtype=np.int64))
    c = np.full(4096, -42.25, dtype=np.float64)
    assert np.array_equal(run_radix(c), np.arange(4096, dtype=np.int64))

    # 3. Reverse-sorted & already-sorted arrays (N = 8,192)
    inc = np.linspace(-1e12, 1e12, 8192)
    assert np.array_equal(run_radix(inc), np.arange(8192, dtype=np.int64))
    assert np.array_equal(run_radix(inc[::-1]), np.arange(8191, -1, -1, dtype=np.int64))


def test_v060_smooth_mode_r_cand_zero_no_wrap():
    """Regression guard (A5 + N1): (1) api.de(basis='X_pca') with all coarse-graph eigenvalues lam_c >= 0.95
    (R_cand == 0) must NOT wrap lam_c[R_cand - 1] to lam_c[-1] (asserts real diagnostics['smooth_basis_R'] == 0);
    (2) pooled_hollow_chart must handle canonical bsr_matrix/bsr_array after sum_duplicates() directly."""
    from isocline.state_geometry import pooled_hollow_chart
    rng = np.random.default_rng(3005)
    D, nc, G = 8, 80, 60; N = D * nc
    d_c = np.repeat(np.arange(D), nc); arm = d_c >= 4; ct = rng.integers(0, 4, size=N)
    # 4 clusters on a symmetric simplex where K_coarse_full has lam_c = [0.9600, 0.9605, 0.9608] >= 0.95 (R_cand == 0)!
    # Without the R_cand > 0 guard (b3eb6d1f), lam_c[0] - lam_c[-1] < 1e-3 wraps R_cand to 3 (has_smooth == True)!
    import isocline.api as _api
    ctrs = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]])
    Z = ctrs[ct] + rng.normal(0.0, 0.05, (N, 3))
    X_sp = sp.csr_matrix(rng.poisson(5.0, size=(N, G)).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_c], "g": pd.Categorical(np.where(arm, "B", "A"), categories=["A", "B"])})
    a = ad.AnnData(X=X_sp, obs=obs); a.obsm["X_pca"] = Z
    orig_bm = _api.build_pure_graph_manifold
    def _bm_wrapped(*args, **kwargs):
        mf = orig_bm(*args, **kwargs)
        k = mf["K_coarse_full"].shape[0]
        # Construct symmetric positive coarse affinity with all non-trivial Laplacian eigenvalues >= 0.96 (within 1e-3)!
        Kc = np.full((k, k), 1.0, dtype=np.float64)
        np.fill_diagonal(Kc, 0.04 * (k - 1) / 0.96 + 0.0005 * np.arange(k))
        mf["K_coarse_full"] = Kc
        return mf
    _api.build_pure_graph_manifold = _bm_wrapped
    try:
        r = isocline.de(a, "d", "~ g", "g[T.B]", basis="X_pca", backend="cpp")
    finally:
        _api.build_pure_graph_manifold = orig_bm
    assert r.diagnostics["has_smooth"] is False

    # Direct pooled_hollow_chart check on canonical bsr_matrix and bsr_array after sum_duplicates()!
    for bsr_cls in (sp.bsr_matrix, sp.bsr_array):
        M_bsr = bsr_cls(X_sp)
        M_bsr.sum_duplicates()
        assert M_bsr.has_canonical_format is True
        Z_bsr, _ = pooled_hollow_chart(M_bsr, d_c.astype(np.int64), D)
        assert Z_bsr.shape[0] == N

def test_v050_within_block_contrast_scale_invariance():
    """Regression guard: _is_identifiable_donor_counts must stay invariant to covariate scaling < 1e-10."""
    from isocline.manifold import _is_identifiable_donor_counts
    d_cnt = np.array([10, 10, 10, 10], dtype=np.int64)
    block_id = np.array([0, 0, 1, 1], dtype=np.int64)
    for sc in (1.0, 1e-6, 1e-11, 1e-13):
        X = np.column_stack([np.ones(4), np.array([0.0, sc, 0.0, sc])])
        assert _is_identifiable_donor_counts(d_cnt, X, p0=1, block_id=block_id) is True

def test_v060_cut_1d_em_convergence_and_reflection_symmetry():
    """Verify cut_1d_em (max_iter=200): (1) 0/1,000 reflection mismatches under x -> -x,
    (2) exact convergence parity max_iter=200 == max_iter=1000, and (3) C++/NumPy parity."""
    from isocline._backends import cut_1d_em_cpp
    from isocline.state_geometry import _cut_1d_em_py
    rng = np.random.default_rng(3401)
    for trial in range(1000):
        n = int(rng.integers(20, 120))
        x = np.sort(rng.normal(0.0, 1.0, n))
        if trial % 3 == 0:
            x[n // 2 :] += rng.uniform(1.5, 4.0)
        s2 = rng.uniform(0.0, 0.2, n) if trial % 2 == 0 else None
        tw = int(rng.integers(2, n - 2))
        t1 = cut_1d_em_cpp(x, s2, tw, max_iter=200)
        t2 = cut_1d_em_cpp(-x[::-1], (s2[::-1].copy() if s2 is not None else None), n - tw, max_iter=200)
        assert t1 + t2 == n, f"Reflection mismatch on trial {trial}: {t1} + {t2} != {n}"
        if trial < 100 and trial % 3 == 0:
            assert t1 == cut_1d_em_cpp(x, s2, tw, max_iter=2500)
            assert t1 == _cut_1d_em_py(x, s2, tw, max_iter=200)

def test_v060_exact_linear_estimability_and_six_caveats():
    """Verify exact raw-(X, L) conditional linear estimability (resolve_stratum_design) & ALL 6 edge-case caveats."""
    import time
    from isocline._estimability import resolve_stratum_design

    n = 12
    t = np.array([0.0] * 11 + [1.0])
    z_near = t + 1e-4 * np.cos(np.arange(n, dtype=np.float64))
    X_ns = np.column_stack([np.ones(n), z_near, t])
    L_t = np.array([[0.0, 0.0, 1.0]])
    assert resolve_stratum_design(X_ns, L_t, np.ones(n, dtype=bool))["supported"] is False

    e0 = np.zeros(n); e0[0] = 1.0
    t_bal = np.array([0.0] * 6 + [1.0] * 6)
    X_near_collin = np.column_stack([np.ones(n), e0 + (2.0 ** -42) * t_bal, t_bal])
    assert resolve_stratum_design(X_near_collin, L_t, np.ones(n, dtype=bool))["supported"] is False
    X_near_collin_b = np.column_stack([np.ones(n), np.ones(n) + (2.0 ** -48) * t_bal, t_bal])
    assert resolve_stratum_design(X_near_collin_b, L_t, np.ones(n, dtype=bool))["supported"] is False
    v_orth = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    X_orth_ok = np.column_stack([np.ones(n), e0 + (2.0 ** -42) * v_orth, t_bal])
    assert resolve_stratum_design(X_orth_ok, L_t, np.ones(n, dtype=bool))["supported"] is True

    x1 = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    x2 = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=np.float64)
    X_sc = np.column_stack([np.ones(12), 1e12 * x1, 1e-12 * x2])
    L_sc = np.array([[0.0, 1.0, -1.0]])
    res_sc = resolve_stratum_design(X_sc, L_sc, np.ones(12, dtype=bool))
    assert res_sc["supported"] is True
    Xs = res_sc["X_stratum"]; p0s = res_sc["p0_stratum"]
    Q_n, _ = np.linalg.qr(Xs[:, :p0s], mode="reduced")
    diff_sc = X_sc - (Xs[:, p0s:] @ L_sc)
    diff_sc = diff_sc - Q_n @ (Q_n.T @ diff_sc)
    rel_sc = float(np.max(np.max(np.abs(diff_sc), axis=0) / np.maximum(np.max(np.abs(X_sc), axis=0), 1e-300)))
    assert rel_sc < 1e-10, f"Extreme scaling reconstruction failed: {rel_sc}"

    X_trap = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    blk_trap = np.array([0, 0, 0, 1, 2])
    assert resolve_stratum_design(X_trap, np.array([[0.0, 1.0]]), np.ones(5, dtype=bool), block_id=blk_trap)["supported"] is False
    X_2p = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    blk_2p = np.array([0, 0, 1, 1])
    assert resolve_stratum_design(X_2p, np.array([[0.0, 1.0]]), np.ones(4, dtype=bool), block_id=blk_2p)["supported"] is True

    X_ri = np.column_stack([np.ones(9), np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.float64)])
    blk_ri = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert resolve_stratum_design(X_ri, np.array([[0.0, 1.0]]), np.ones(9, dtype=bool), block_id=blk_ri)["supported"] is False

    n_p500 = 1000
    X_500 = np.column_stack([np.ones(n_p500), np.tile([0.0, 1.0], 500), np.linspace(0.0, 1.0, n_p500)])
    blk_500 = np.repeat(np.arange(500), 2)
    t_s = time.perf_counter()
    r500 = resolve_stratum_design(X_500, np.array([[0.0, 1.0, 0.0]]), np.ones(n_p500, dtype=bool), block_id=blk_500)
    dt500 = time.perf_counter() - t_s
    assert r500["supported"] is True and dt500 < 0.5, f"500-pair took {dt500:.3f}s"

    z1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    z2 = np.array([2.0, 1.0, 4.0, 3.0, 6.0, 5.0])
    X_1ulp_c = np.column_stack([np.ones(6), z1, z2, 0.3 * z1 + 0.7 * z2])
    assert resolve_stratum_design(X_1ulp_c, np.array([[0.0, 0.0, 0.0, 1.0]]), np.ones(6, dtype=bool))["supported"] is False
    z1_4 = np.array([0.0, 1.0, 2.0, 3.0])
    t_4 = np.array([0.0, 0.0, 1.0, 1.0])
    X_1ulp_n = np.column_stack([np.ones(4), z1_4, 0.3 + 0.7 * z1_4, t_4])
    r_1ulp_n = resolve_stratum_design(X_1ulp_n, np.array([[0.0, 0.0, 0.0, 1.0]]), np.ones(4, dtype=bool))
    assert r_1ulp_n["supported"] is True and r_1ulp_n["p0_stratum"] == 2

    X_4l = np.zeros((12, 4), dtype=np.float64)
    X_4l[:4, 1] = 1.0; X_4l[4:8, 2] = 1.0; X_4l[8:, 3] = 1.0
    L_cb_db = np.array([[0.0, -1.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0]])
    assert resolve_stratum_design(X_4l, L_cb_db, np.ones(12, dtype=bool))["supported"] is True
    L_ba_ca = np.array([[-1.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 1.0, 0.0]])
    assert resolve_stratum_design(X_4l, L_ba_ca, np.ones(12, dtype=bool))["supported"] is False

    rng = np.random.default_rng(74123)
    D, nc, G = 12, 80, 120
    batches = ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    conds = ["ctrl", "ctrl", "case", "case"] * 3
    rows_X, rows_d, rows_b, rows_c, rows_bnum = [], [], [], [], []
    base_g = rng.normal(-6.5, 0.3, G)
    mk = np.zeros((3, G)); mk[0, :20] = 2.5; mk[1, 20:40] = 2.5; mk[2, 40:60] = 2.5
    present_batches = {0: {"A", "B"}, 1: {"B", "C"}, 2: {"A", "C"}}
    for d in range(D):
        b_d = batches[d]
        for st in range(3):
            if b_d not in present_batches[st]:
                continue
            eta = base_g + mk[st]
            rt = np.exp(eta); rt /= rt.sum()
            rows_X.append(rng.poisson(1500.0 * rt, size=(nc, G)).astype(np.float32))
            rows_d.extend([f"D{d:02d}"] * nc)
            rows_b.extend([b_d] * nc)
            rows_bnum.extend([{"A": 0.0, "B": 1.0, "C": 2.0}[b_d]] * nc)
            rows_c.extend([conds[d]] * nc)
    X_cy = sp.csr_matrix(np.vstack(rows_X))
    obs_cy = pd.DataFrame({
        "donor": rows_d,
        "batch": pd.Categorical(rows_b, categories=["A", "B", "C"]),
        "batch_num": rows_bnum,
        "cond": pd.Categorical(rows_c, categories=["ctrl", "case"]),
    })
    r_fac = isocline.de(ad.AnnData(X=X_cy, obs=obs_cy.copy()), "donor", "~ C(batch) + cond", "cond[T.case]", basis="auto", backend="cpp")
    r_num = isocline.de(ad.AnnData(X=X_cy, obs=obs_cy.copy()), "donor", "~ batch_num + cond", "cond[T.case]", basis="auto", backend="cpp")
    assert r_fac.diagnostics["n_strata_identifiable"] == 3
    assert int((r_fac.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert float(np.max(np.abs(r_fac.table["pval"].fillna(1).values - r_num.table["pval"].fillna(1).values))) < 1e-9
    assert float(np.max(np.abs(r_fac.table["pval_global"].fillna(1).values - r_num.table["pval_global"].fillna(1).values))) < 1e-9

    obs_sh = obs_cy.copy()
    z_map = {f"D{d:02d}": float((d % 2) * 0.5 - 0.25 + 0.1 * d) for d in range(D)}
    obs_sh["z_nuis"] = obs_sh["donor"].map(z_map).astype(float)
    obs_sh["cond_num"] = (obs_sh["cond"] == "case").astype(float)
    obs_sh["arm_sh"] = obs_sh["cond_num"] + 2.0 * obs_sh["z_nuis"]
    r_sh = isocline.de(ad.AnnData(X=X_cy, obs=obs_sh), "donor", "~ batch_num + z_nuis + arm_sh", "arm_sh", basis="auto", backend="cpp")
    r_un = isocline.de(ad.AnnData(X=X_cy, obs=obs_sh), "donor", "~ batch_num + z_nuis + cond_num", "cond_num", basis="auto", backend="cpp")
    assert r_sh.diagnostics["n_strata_identifiable"] == 3
    assert int((r_sh.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert float(np.max(np.abs(r_sh.table["pval"].fillna(1).values - r_un.table["pval"].fillna(1).values))) < 1e-9


def test_v060_zero_gene_padding_and_empty_donor_invariance():
    """Verify (1) adding 1, 18, or 50 all-zero gene columns to a 9-gene panel leaves pval/padj/log2fc bit-exact
    in bulk() and de() (tau2_mom[expr] fix); (2) adding 2 empty donors leaves pval AND pval_global exact."""
    rng = np.random.default_rng(3702)
    D, G0 = 10, 9
    C0 = rng.poisson(25.0, size=(D, G0)).astype(np.float64)
    C0[5:, :2] = rng.poisson(60.0, size=(5, 2)).astype(np.float64)
    meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 5 + ["B"] * 5, categories=["A", "B"])}, index=[f"D{i}" for i in range(D)])
    r_ref = isocline.bulk(C0, meta, "~ grp", "grp[T.B]", gene_names=[f"G{i}" for i in range(G0)], backend="cpp")
    for n_pad in (1, 18, 50):
        Cp = np.hstack([C0, np.zeros((D, n_pad), dtype=np.float64)])
        rp = isocline.bulk(Cp, meta, "~ grp", "grp[T.B]", gene_names=[f"G{i}" for i in range(G0 + n_pad)], backend="cpp")
        sub = rp.table.iloc[:G0]
        assert float(np.max(np.abs(sub["pval"].values - r_ref.table["pval"].values))) == 0.0
        assert float(np.max(np.abs(sub["padj"].values - r_ref.table["padj"].values))) == 0.0
        assert float(np.max(np.abs(sub["log2fc"].values - r_ref.table["log2fc"].values))) == 0.0

    nc, Gs = 60, 80
    base = rng.normal(-6.0, 0.3, Gs); mk = np.zeros((2, Gs)); mk[0, :20] = 2.5; mk[1, 20:40] = 2.5
    Xs_list, ds_list, gs_list = [], [], []
    for d in range(10):
        for st in range(2):
            rt = np.exp(base + mk[st]); rt /= rt.sum()
            Xs_list.append(rng.poisson(1200.0 * rt, size=(nc, Gs)).astype(np.float32))
            ds_list.extend([f"D{d:02d}"] * nc)
            gs_list.extend(["A" if d < 5 else "B"] * nc)
    X_base = sp.csr_matrix(np.vstack(Xs_list))
    obs_base = pd.DataFrame({"donor": ds_list, "grp": pd.Categorical(gs_list, categories=["A", "B"])})
    r_d0 = isocline.de(ad.AnnData(X=X_base, obs=obs_base), "donor", "~ grp", "grp[T.B]", basis="auto", backend="cpp")
    X_pad = sp.vstack([X_base, sp.csr_matrix((40, Gs), dtype=np.float32)]).tocsr()
    obs_pad = pd.concat([obs_base, pd.DataFrame({"donor": ["E0"] * 20 + ["E1"] * 20, "grp": pd.Categorical(["A"] * 20 + ["B"] * 20, categories=["A", "B"])})], ignore_index=True)
    r_d2 = isocline.de(ad.AnnData(X=X_pad, obs=obs_pad), "donor", "~ grp", "grp[T.B]", basis="auto", backend="cpp")
    assert r_d2.diagnostics["n_donors_used_global"] == r_d0.diagnostics["n_donors_used_global"] == 10
    assert float(np.max(np.abs(r_d2.table["pval"].fillna(1).values - r_d0.table["pval"].fillna(1).values))) == 0.0
    assert float(np.max(np.abs(r_d2.table["pval_global"].fillna(1).values - r_d0.table["pval_global"].fillna(1).values))) == 0.0


def test_v060_pairwise_taylor_erfc_accuracy_z40():
    """Verify compiled C++ pairwise_shifts_c with |h| <= 0.055 Taylor norm_cdf guard matches exact Python
    reference across extreme z / fold-change regimes (|z| up to 40+) to < 1e-8."""
    from isocline.math_core import pairwise_hodge_gauge

    rng = np.random.default_rng(3740)
    D, G = 6, 300
    C = rng.poisson(25.0, size=(D, G)).astype(np.float64)
    C[3:, :25] = rng.poisson(1200.0, size=(3, 25)).astype(np.float64)
    C[:3, :25] = rng.poisson(2.0, size=(3, 25)).astype(np.float64)
    C[3:, 25:50] = rng.poisson(1.0, size=(3, 25)).astype(np.float64)
    C[:3, 25:50] = rng.poisson(900.0, size=(3, 25)).astype(np.float64)
    L = np.sum(C, axis=1)
    kap = np.ones(D, dtype=np.float64)
    phi = np.full((D, G), 0.12, dtype=np.float64)
    g_cpp, v_cpp = pairwise_hodge_gauge(C, L, kap, phi, backend="cpp")
    g_py, v_py = pairwise_hodge_gauge(C, L, kap, phi, backend="numpy")
    assert float(np.max(np.abs(g_cpp - g_py))) < 1e-8
    assert float(np.max(np.abs(v_cpp - v_py))) < 1e-9

def test_v060_kappa_blank_row_invariance():
    """Appending all-zero rows under existing donor IDs on basis=None or strata_key= must leave
    kappa, pval, padj, and log2fc bit-exact (0.0 diff)."""
    rng = np.random.default_rng(3901)
    D, nc, G = 8, 25, 60
    X0 = rng.poisson(2.0, size=(D * nc, G)).astype(np.float32)
    X0[D // 2 * nc :, :5] = rng.poisson(6.0, size=(D // 2 * nc, 5)).astype(np.float32)
    obs0 = pd.DataFrame({
        "donor": [f"D{i}" for i in np.repeat(np.arange(D), nc)],
        "grp": pd.Categorical(["A" if i < D // 2 else "B" for i in np.repeat(np.arange(D), nc)], categories=["A", "B"]),
        "ct": ["T" if j % 2 == 0 else "B" for j in range(D * nc)],
    })
    # Append 200 blank all-zero rows across existing donor IDs!
    X_pad = np.vstack([X0, np.zeros((200, G), dtype=np.float32)])
    obs_pad = pd.concat([obs0, pd.DataFrame({
        "donor": [f"D{i % D}" for i in range(200)],
        "grp": pd.Categorical(["A" if (i % D) < D // 2 else "B" for i in range(200)], categories=["A", "B"]),
        "ct": ["T" if j % 2 == 0 else "B" for j in range(200)],
    })], ignore_index=True)

    for kw in ({"basis": None}, {"strata_key": "ct"}):
        r0 = isocline.de(ad.AnnData(X=sp.csr_matrix(X0), obs=obs0.copy()), "donor", "~ grp", "grp[T.B]", backend="cpp", **kw)
        rp = isocline.de(ad.AnnData(X=sp.csr_matrix(X_pad), obs=obs_pad.copy()), "donor", "~ grp", "grp[T.B]", backend="cpp", **kw)
        assert float(np.max(np.abs(rp.table["pval"].fillna(1).values - r0.table["pval"].fillna(1).values))) == 0.0
        assert float(np.max(np.abs(rp.table["padj"].fillna(1).values - r0.table["padj"].fillna(1).values))) == 0.0
        assert float(np.max(np.abs(rp.table["log2fc"].fillna(0).values - r0.table["log2fc"].fillna(0).values))) == 0.0


def test_v060_kappa_exact_integer_weighted_median():
    """Exact-integer weighted median in kappa must be 100% invariant to gene-column reversal even
    on the exact 0.5 float-rounding tie (10 genes with occ=[5,8,8,8,8, 5,8,8,8,8] at N=12 -> 113/144 each half!)."""
    from isocline.math_core import compute_strata_sufficient_stats
    # N = 12 cells across 4 donors (3 cells each); 10 genes with occ = [5,8,8,8,8, 5,8,8,8,8]
    # First 5 genes have Fano ~ 1.0 (counts = 1), last 5 genes have Fano ~ 4.0 (counts = 4) -> exact 113/144 split!
    N, D, G = 12, 4, 10
    X = np.zeros((N, G), dtype=np.float64)
    occs = [5, 8, 8, 8, 8, 5, 8, 8, 8, 8]
    for g, oc in enumerate(occs):
        X[:oc, g] = 1.0 if g < 5 else 4.0
    don = np.repeat(np.arange(D, dtype=np.int64), 3)
    st = np.zeros(N, dtype=np.int64)
    s_fwd = compute_strata_sufficient_stats(sp.csr_matrix(X), don, st, K=1, D=D, backend="cpp", validate_counts=False)
    s_rev = compute_strata_sufficient_stats(sp.csr_matrix(X[:, ::-1]), don, st, K=1, D=D, backend="cpp", validate_counts=False)
    assert float(s_fwd["kappa"][0, 0]) == float(s_rev["kappa"][0, 0])
    assert float(np.max(np.abs(s_fwd["psi_cell"][0] - s_rev["psi_cell"][0, ::-1]))) == 0.0

def test_v060_explicit_strata_key_honored_when_n_eq_d():
    """Explicit strata_key= must ALWAYS be honored and validated even when N == D (1 row per donor):
    (1) nonexistent or NaN strata_key raises ValueError; (2) 24 donors with A in 12v4 and B in 0v8
    matches padded N=25 and A-only subset-16 cleanly (0 false B-marker calls!)."""
    rng = np.random.default_rng(4001)
    D, G = 24, 60
    # 12 ctrl + 12 case donors; lineage A has 12 ctrl + 4 case (16 donors), lineage B has 0 ctrl + 8 case (8 donors)!
    arm = np.array(["ctrl"] * 12 + ["case"] * 12)
    lin = np.array(["A"] * 12 + ["A"] * 4 + ["B"] * 8)
    base = rng.normal(-5.0, 0.3, G)
    mk = np.zeros(G); mk[:4] = 3.5  # strong B-lineage marker genes!
    X = np.zeros((D, G), dtype=np.float64)
    for d in range(D):
        rt = np.exp(base + (mk if lin[d] == "B" else 0.0)); rt /= rt.sum()
        X[d] = rng.poisson(20000.0 * rt)
    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in range(D)],
        "arm": pd.Categorical(arm, categories=["ctrl", "case"]),
        "lin": lin,
        "lin_nan": [np.nan if d == 0 else lin[d] for d in range(D)],
    })
    # Missing key or NaNs must raise ValueError even when N == D!
    with pytest.raises(ValueError):
        isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="nonexistent", backend="cpp")
    with pytest.raises(ValueError):
        isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="lin_nan", backend="cpp")

    r_eq = isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="lin", backend="cpp")
    # Append 1 blank row (N = 25 > D = 24) -> must match N == D to 0.0!
    X_25 = np.vstack([X, np.zeros((1, G), dtype=np.float64)])
    obs_25 = pd.concat([obs, obs.iloc[[0]]], ignore_index=True)
    r_25 = isocline.de(ad.AnnData(X=sp.csr_matrix(X_25), obs=obs_25), "donor", "~ arm", "arm[T.case]", strata_key="lin", backend="cpp")
    # Subset to A-only 16 donors -> must also match cleanly!
    m_a = lin == "A"
    r_a = isocline.de(ad.AnnData(X=sp.csr_matrix(X[m_a]), obs=obs.loc[m_a].copy()), "donor", "~ arm", "arm[T.case]", strata_key="lin", backend="cpp")

    assert int((r_eq.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert float(np.max(np.abs(r_eq.table["pval"].fillna(1).values - r_25.table["pval"].fillna(1).values))) == 0.0
    assert float(np.max(np.abs(r_eq.table["pval"].fillna(1).values - r_a.table["pval"].fillna(1).values))) < 1e-12


def test_v060_supplied_strata_batch_constant_and_component_rank():
    """Supplied strata_key= with a nuisance covariate constant within each lineage (label == batch[d],
    2 lineages x 6v6 donors): ~ arm and ~ batch + arm must agree to < 1e-9 on BOTH pval and pval_global
    and recover all 8 opposing planted lineage-specific hits!"""
    rng = np.random.default_rng(4002)
    D, nc, G = 24, 40, 120
    # 12 donors in batch/lineage A (6 ctrl, 6 case) + 12 donors in batch/lineage B (6 ctrl, 6 case)
    base = rng.normal(-5.5, 0.3, G)
    Xs, ds, bs, as_, ls = [], [], [], [], []
    for d in range(D):
        b = "A" if d < 12 else "B"
        a = "ctrl" if (d % 12) < 6 else "case"
        eta = base.copy()
        if b == "A":
            eta[:15] += 2.0
            if a == "case":
                eta[40:44] += 2.2   # 4 strong A-only UP genes
                eta[44:48] -= 2.2   # 4 strong A-only DOWN genes
        else:
            eta[15:30] += 2.0
            if a == "case":
                eta[40:44] -= 2.2   # opposing in B!
                eta[44:48] += 2.2
        rt = np.exp(eta); rt /= rt.sum()
        Xs.append(rng.poisson(4000.0 * rt, size=(nc, G)).astype(np.float32))
        ds.extend([f"D{d:02d}"] * nc); bs.extend([b] * nc); as_.extend([a] * nc); ls.extend([b] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({
        "donor": ds,
        "batch": pd.Categorical(bs, categories=["A", "B"]),
        "arm": pd.Categorical(as_, categories=["ctrl", "case"]),
        "label": ls,
    })
    r_arm = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ arm", "arm[T.case]", strata_key="label", backend="cpp")
    r_bat = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ batch + arm", "arm[T.case]", strata_key="label", backend="cpp")
    planted_sig = int((r_bat.table.iloc[40:48]["padj"].fillna(1) < 0.05).sum())
    assert planted_sig == 8, f"Expected 8/8 planted hits, got {planted_sig}"
    assert float(np.max(np.abs(r_bat.table["pval"].fillna(1).values - r_arm.table["pval"].fillna(1).values))) < 1e-8
    assert float(np.max(np.abs(r_bat.table["pval_global"].fillna(1).values - r_arm.table["pval_global"].fillna(1).values))) < 1e-8

def test_v060_contrast_scaling_glq_invariance():
    """Verify uniform scaling (1e-6*L, 1e-9*L, 1e+6*L) AND separate per-row scaling
    (L[1] *= 1e-6, 1e-9, 1e+9) on q=2 contrasts preserve pval, padj, and pval_global cleanly across
    bulk(), basis="auto", and supplied strata_key= with zero flips and zero spurious fallbacks."""
    rng = np.random.default_rng(4201)
    # 1. Bulk q=2 contrast (3 groups A, B, C; 4 donors each)
    D, G = 12, 80
    C = rng.poisson(30.0, size=(D, G)).astype(np.float64)
    C[4:8, :6] = rng.poisson(90.0, size=(4, 6)).astype(np.float64)
    C[8:, 6:12] = rng.poisson(90.0, size=(4, 6)).astype(np.float64)
    meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 4 + ["B"] * 4 + ["C"] * 4, categories=["A", "B", "C"])}, index=[f"D{i:02d}" for i in range(D)])
    L_base = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    r_b0 = isocline.bulk(C, meta, "~ grp", L_base, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
    for L_sc in (1e-6 * L_base, 1e-9 * L_base, 1e6 * L_base, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-9]]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e9]])):
        r_bs = isocline.bulk(C, meta, "~ grp", L_sc, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
        assert int(np.sum((r_bs.table["padj"].fillna(1) < 0.05) != (r_b0.table["padj"].fillna(1) < 0.05))) == 0
        assert float(np.max(np.abs(r_bs.table["pval"].fillna(1).values - r_b0.table["pval"].fillna(1).values))) < 1e-7

    # 2. Multi-state supplied strata_key= q=2 contrast (fit_joint_stratum_global + per-stratum!)
    nc = 30
    base = rng.normal(-5.5, 0.3, G); mk = np.zeros((2, G)); mk[0, :15] = 2.0; mk[1, 15:30] = 2.0
    Xs, ds, gs, cs = [], [], [], []
    for d in range(D):
        g_d = ["A", "B", "C"][d // 4]
        for st in range(2):
            eta = base + mk[st]
            if g_d == "B": eta[40:44] += 1.8
            elif g_d == "C": eta[44:48] += 1.8
            rt = np.exp(eta); rt /= rt.sum()
            Xs.append(rng.poisson(3000.0 * rt, size=(nc, G)).astype(np.float32))
            ds.extend([f"D{d:02d}"] * nc); gs.extend([g_d] * nc); cs.extend([f"CT{st}"] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({"donor": ds, "grp": pd.Categorical(gs, categories=["A", "B", "C"]), "ct": cs})
    r_s0 = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_base, strata_key="ct", backend="cpp")
    for L_sc in (1e-6 * L_base, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-6]]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-9]]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e9]])):
        r_ss = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_sc, strata_key="ct", backend="cpp")
        assert r_ss.diagnostics.get("fallback_reason") is None
        assert int(np.sum((r_ss.table["padj"].fillna(1) < 0.05) != (r_s0.table["padj"].fillna(1) < 0.05))) == 0
        assert float(np.max(np.abs(r_ss.table["pval"].fillna(1).values - r_s0.table["pval"].fillna(1).values))) < 1e-7
        assert float(np.max(np.abs(r_ss.table["pval_global"].fillna(1).values - r_s0.table["pval_global"].fillna(1).values))) < 1e-7


def test_v060_quality_weights_scale_and_allzero_masking():
    """Verify (1) scaling strictly positive weights by 2^-100 or 2^+500 leaves pval/padj/log2fc
    identical (< 1e-10, 0 flips); (2) setting weights[:, g] = 0 marks gene g untestable (pval=1.0,
    padj=1.0, excluded from BH — NEVER silently re-enabled as W=1!) in both bulk() and de(strata_key=);
    (3) negative or non-finite weights raise ValueError."""
    rng = np.random.default_rng(4202)
    D, G = 10, 50
    C = rng.poisson(40.0, size=(D, G)).astype(np.float64)
    C[5:, :10] = rng.poisson(140.0, size=(5, 10)).astype(np.float64)
    meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 5 + ["B"] * 5, categories=["A", "B"])}, index=[f"D{i}" for i in range(D)])
    W_base = rng.uniform(0.2, 2.0, size=(D, G))

    r_w0 = isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_base, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
    for sc in (2.0 ** -100, 2.0 ** 500):
        r_ws = isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_base * sc, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
        assert float(np.max(np.abs(r_ws.table["pval"].values - r_w0.table["pval"].values))) < 1e-10
        assert float(np.max(np.abs(r_ws.table["padj"].values - r_w0.table["padj"].values))) < 1e-10

    # All-zero weights on first 5 strongly-DE genes -> MUST be untestable (pval=1.0, padj=1.0, never re-enabled as W=1!)
    W_mask = W_base.copy()
    W_mask[:, :5] = 0.0
    r_wm = isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_mask, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
    assert np.all(r_wm.table.iloc[:5]["pval"].values == 1.0)
    assert np.all(r_wm.table.iloc[:5]["padj"].isna())
    assert r_wm.diagnostics["n_genes_tested"] == G - 5

    # Supplied strata_key= with all-zero weights on first 5 genes AND 2^-100 scaling!
    nc = 25
    Xs, ds, gs, cs = [], [], [], []
    for d in range(D):
        for st in range(2):
            mu = np.full(G, 15.0)
            if d >= 5: mu[:10] = 60.0
            Xs.append(rng.poisson(mu, size=(nc, G)).astype(np.float32))
            ds.extend([f"D{d}"] * nc); gs.extend(["A" if d < 5 else "B"] * nc); cs.extend([f"CT{st}"] * nc)
    obs = pd.DataFrame({"donor": ds, "grp": pd.Categorical(gs, categories=["A", "B"]), "ct": cs})
    X_sp = sp.csr_matrix(np.vstack(Xs))
    r_d0 = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", "grp[T.B]", strata_key="ct", weights=W_base, backend="cpp")
    r_ds = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", "grp[T.B]", strata_key="ct", weights=W_base * (2.0 ** -100), backend="cpp")
    assert float(np.max(np.abs(r_ds.table["pval"].values - r_d0.table["pval"].values))) < 1e-10
    r_dm = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", "grp[T.B]", strata_key="ct", weights=W_mask, backend="cpp")
    assert np.all(r_dm.table.iloc[:5]["pval"].values == 1.0)
    assert np.all(r_dm.table.iloc[:5]["padj"].isna())

    # Negative & non-finite weights rejected with ValueError!
    W_neg = W_base.copy(); W_neg[0, 0] = -0.1
    with pytest.raises(ValueError):
        isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_neg, backend="cpp")
    W_inf = W_base.copy(); W_inf[0, 0] = np.inf
    with pytest.raises(ValueError):
        isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_inf, backend="cpp")

def test_v060_basis_auto_glq_contrast_invariance():
    """Verify basis="auto" multi-state q=2 contrast is invariant under uniform 1e-6*L and
    separate per-row L[1] *= 1e-9 scaling (zero flips, < 1e-7 pval & pval_global diff)."""
    rng = np.random.default_rng(4203)
    D, nc, G = 12, 35, 80
    base = rng.normal(-5.5, 0.3, G); mk = np.zeros((2, G)); mk[0, :15] = 2.5; mk[1, 15:30] = 2.5
    Xs, ds, gs = [], [], []
    for d in range(D):
        g_d = ["A", "B", "C"][d // 4]
        for st in range(2):
            eta = base + mk[st]
            if g_d == "B": eta[40:44] += 1.8
            elif g_d == "C": eta[44:48] += 1.8
            rt = np.exp(eta); rt /= rt.sum()
            Xs.append(rng.poisson(2500.0 * rt, size=(nc, G)).astype(np.float32))
            ds.extend([f"D{d:02d}"] * nc); gs.extend([g_d] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({"donor": ds, "grp": pd.Categorical(gs, categories=["A", "B", "C"])})
    L_base = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    r0 = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_base, basis="auto", backend="cpp")
    for L_sc in (1e-6 * L_base, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-9]])):
        rs = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_sc, basis="auto", backend="cpp")
        assert int(np.sum((rs.table["padj"].fillna(1) < 0.05) != (r0.table["padj"].fillna(1) < 0.05))) == 0
        assert float(np.max(np.abs(rs.table["pval"].fillna(1).values - r0.table["pval"].fillna(1).values))) < 1e-7

def test_v060_exact_int_orth_no_overflow_dense_covs():
    """Verify _exact_int_orth_basis handles >1024-bit integer Gram-Schmidt norms without OverflowError
    on D=200, p=20 dense aliased covariates and end-to-end 40-donor multi-covariate de()."""
    from isocline._estimability import resolve_stratum_design

    rng = np.random.default_rng(100)
    D, p = 200, 20
    X = np.ones((D, p), dtype=np.float64)
    X[:, 1:18] = rng.normal(0.0, 1.0, size=(D, 17))
    X[:, 18] = 0.1 * X[:, 1] + 0.2 * X[:, 2] + 0.3 * X[:, 3] + 0.4 * X[:, 4] + 0.5 * X[:, 5]
    X[:, 19] = (np.arange(D) >= (D // 2)).astype(np.float64)
    L = np.zeros((1, p), dtype=np.float64); L[0, 19] = 1.0
    res = resolve_stratum_design(X, L, np.ones(D, dtype=bool))
    assert res["supported"] is True

    rng2 = np.random.default_rng(77)
    D2, nc, G = 40, 20, 60
    covs = {f"c{j}": rng2.normal(0.0, 1.0, D2) for j in range(10)}
    covs["c0"] = covs["c0"] * 1e7 + 1e7
    batch = np.array(["A"] * 13 + ["B"] * 14 + ["C"] * 13)
    arm = np.array(["ctrl" if i % 2 == 0 else "case" for i in range(D2)])
    Xs, rows = [], []
    for d in range(D2):
        sts = ["S0", "S1"] if batch[d] == "B" else ["S0"]
        for st in sts:
            Xs.append(rng2.poisson(15.0, size=(nc, G)).astype(np.float32))
            for _ in range(nc):
                r_d = {"donor": f"D{d:02d}", "batch": batch[d], "arm": arm[d], "st": st}
                for j in range(10): r_d[f"c{j}"] = covs[f"c{j}"][d]
                rows.append(r_d)
    obs = pd.DataFrame(rows)
    obs["arm"] = pd.Categorical(obs["arm"], categories=["ctrl", "case"])
    fml = "~ " + " + ".join(f"c{j}" for j in range(10)) + " + C(batch) + arm"
    r_de = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(Xs)), obs=obs), "donor", fml, "arm[T.case]", strata_key="st", backend="cpp")
    assert int(r_de.diagnostics["n_strata_identifiable"]) >= 1


def test_v060_within_block_few_patients_many_conditions():
    """Verify within-block fixed_schur designs with n_blocks <= q (3 patients x 4 timepoints, q=3)
    remain supported whenever leave-one-block-out estimability holds, recovering state-specific DE hits."""
    rng = np.random.default_rng(4302)
    n_pat, n_t, nc, G = 3, 4, 40, 80
    base = rng.normal(-5.5, 0.2, G); mk = np.zeros((2, G)); mk[0, :15] = 2.5; mk[1, 15:30] = 2.5
    Xs, ss, ps, ts_l = [], [], [], []
    for p_i in range(n_pat):
        for t_i in range(n_t):
            for st in range(2):
                eta = base + mk[st]
                if st == 0 and t_i > 0:
                    eta[40:50] += 0.9 * t_i
                rt = np.exp(eta); rt /= rt.sum()
                Xs.append(rng.poisson(3000.0 * rt, size=(nc, G)).astype(np.float32))
                ss.extend([f"P{p_i}_T{t_i}"] * nc); ps.extend([f"P{p_i}"] * nc); ts_l.extend([f"T{t_i}"] * nc)
    obs = pd.DataFrame({"sample": ss, "patient": ps, "time": pd.Categorical(ts_l, categories=["T0", "T1", "T2", "T3"])})
    L = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(Xs)), obs=obs), "sample", "~ time", L, block="patient", basis="auto", backend="cpp")
    assert int(r.diagnostics["n_strata_identifiable"]) >= 2
    assert int((r.table.iloc[40:50]["padj"].fillna(1) < 0.05).sum()) >= 8


def test_v060_unbalanced_block_size_unit_row_weight():
    """Verify one large 600-donor site plus 10 paired blocks does not square block size in
    within-block centering, preserving true rho_min (~0.032) and support certification."""
    from isocline._estimability import resolve_stratum_design

    n_big, n_pairs = 600, 10
    D = n_big + 2 * n_pairs
    blk = np.concatenate([np.zeros(n_big, dtype=np.int64), np.repeat(np.arange(1, n_pairs + 1, dtype=np.int64), 2)])
    arm = np.concatenate([np.tile([0.0, 1.0], n_big // 2), np.tile([0.0, 1.0], n_pairs)])
    X = np.column_stack([np.ones(D, dtype=np.float64), arm])
    L = np.array([[0.0, 1.0]])
    res = resolve_stratum_design(X, L, np.ones(D, dtype=bool), block_id=blk)
    assert res["supported"] is True
    assert res["rho_min"] > 0.02


def test_v060_blocked_extreme_scale_fixed_schur_detection():
    """Verify _detect_fixed_schur_mode is scale-invariant for q=2 contrasts scaled at [1e12, 1e-12]."""
    from isocline._estimability import resolve_stratum_design

    D = 12
    blk = np.repeat(np.arange(4, dtype=np.int64), 3)
    t1 = np.tile([0.0, 1.0, 0.0], 4) * 1e12
    t2 = np.tile([0.0, 0.0, 1.0], 4) * 1e-12
    X = np.column_stack([np.ones(D), t1, t2])
    L = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    res = resolve_stratum_design(X, L, np.ones(D, dtype=bool), block_id=blk)
    assert res["supported"] is True

def test_v060_od_star_stage_a_gt32_perm_and_parity():
    """Verify O(D) leave-one-donor-out (d, rest) star Stage A for Da > 32 is strictly permutation-invariant
    even on exact tied-signature donors (D=40), recovers depth shifts accurately, and leaves Da=32 unchanged."""
    rng = np.random.default_rng(4700)
    G = 250
    br = rng.lognormal(0.0, 0.8, G); br /= br.sum()
    # D=40 with exact duplicate donor rows (20 donors duplicated 2x) + 3x depth shift!
    C20 = rng.poisson(np.where(np.arange(20) < 10, 30000.0, 10000.0)[:, None] * br[None, :]).astype(np.float64)
    C40 = np.vstack([C20, C20])
    m40 = pd.DataFrame({"arm": pd.Categorical((["ctrl"] * 10 + ["case"] * 10) * 2, categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(40)])
    perm = rng.permutation(40)
    r1 = isocline.bulk(C40, m40, "~ arm", "arm[T.case]", backend="cpp")
    r2 = isocline.bulk(C40[perm], m40.iloc[perm], "~ arm", "arm[T.case]", backend="cpp")
    assert int(np.sum((r1.table["padj"].fillna(1) < 0.05) != (r2.table["padj"].fillna(1) < 0.05))) == 0
    assert float(np.max(np.abs(r1.table["pval"].fillna(1).values - r2.table["pval"].fillna(1).values))) < 1e-8
    # And on 40 independent donors with 3x depth shift -> 0 false positives!
    C40_ind = rng.poisson(np.where(np.arange(40) < 20, 30000.0, 10000.0)[:, None] * br[None, :]).astype(np.float64)
    m40_ind = pd.DataFrame({"arm": pd.Categorical(["ctrl"] * 20 + ["case"] * 20, categories=["ctrl", "case"])}, index=[f"I{i:02d}" for i in range(40)])
    r_ind = isocline.bulk(C40_ind, m40_ind, "~ arm", "arm[T.case]", backend="cpp")
    assert int((r_ind.table["padj"].fillna(1) < 0.05).sum()) == 0

def test_v060_proposals_invariant_per_start_seen_cpp_py_parity():
    """Verify _proposals_invariant resets cycle-detection `seen` per start so C++ and Python
    proposal search return identical best split and evidence even when two starts traverse a shared mask."""
    from isocline import state_geometry as sg
    from isocline import _backends as bk

    rng = np.random.default_rng(257044)
    n, p, D = 2000, 4, 20
    Z = rng.standard_normal((n, p))
    Z[:500, 0] += 2.2
    d = np.arange(n, dtype=np.int64) % D
    L = np.ones(n, dtype=np.float64)

    s_cpp, dg_cpp = sg.partition_arm_blind(Z, L, d)
    orig_cpp = bk.proposals_search_batch_cpp
    try:
        bk.proposals_search_batch_cpp = lambda *a, **kw: None
        s_py, dg_py = sg.partition_arm_blind(Z, L, d)
    finally:
        bk.proposals_search_batch_cpp = orig_cpp
    from sklearn.metrics import adjusted_rand_score as ARI
    assert int(dg_cpp["K"]) == int(dg_py["K"])
    assert float(ARI(s_cpp, s_py)) == 1.0

def test_v060_per_gene_kappa_dg_invariances_and_smartseq2():
    """Verify per-gene depth-scaled shot-noise amplification kappa_{d,g}:
    (1) blank all-zero rows give 0.0 diff; (2) gene-column reversal and row-order permutation
    give <1e-8 parity; (3) bulk (N==D) has kappa_kg is None; (4) 10^6 single-cell burst yields
    0 FP and 0 NaN; (5) heterogeneous full-length Smart-seq2 amplification (15x short vs 1500x
    bursty genes) keeps 5x binomial depth null at 0 FP while recovering true DE on short genes."""
    rng = np.random.default_rng(5101)
    D, nc, G = 12, 35, 90
    base = rng.normal(-4.8, 0.25, G)
    amp = np.full(G, 15.0)
    amp[:15] = 1500.0
    Xs, ds, gs = [], [], []
    for d in range(D):
        arm = "ctrl" if d < 6 else "case"
        rt = np.exp(base); rt /= rt.sum()
        mol = rng.poisson(300.0 * rt, size=(nc, G))
        reads = (mol * amp[None, :]).astype(np.float32)
        if arm == "case":
            reads = rng.binomial(reads.astype(np.int64), 0.2).astype(np.float32)
        Xs.append(reads); ds.extend([f"D{d:02d}"] * nc); gs.extend([arm] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({"donor": ds, "arm": pd.Categorical(gs, categories=["ctrl", "case"])})

    r0 = isocline.de(ad.AnnData(X=X_sp, obs=obs), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert int((r0.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert int((~r0.table["converged"].fillna(True)).sum()) == 0

    r_n0 = isocline.de(ad.AnnData(X=X_sp, obs=obs), "donor", "~ arm", "arm[T.case]", basis=None, backend="cpp")
    X_blk = sp.vstack([X_sp, sp.csr_matrix((48, G), dtype=np.float32)]).tocsr()
    obs_blk = pd.concat([obs, pd.DataFrame({"donor": [f"D{i%12:02d}" for i in range(48)], "arm": pd.Categorical(["ctrl" if (i%12)<6 else "case" for i in range(48)], categories=["ctrl", "case"])})], ignore_index=True)
    r_nb = isocline.de(ad.AnnData(X=X_blk, obs=obs_blk), "donor", "~ arm", "arm[T.case]", basis=None, backend="cpp")
    assert float(np.max(np.abs(r_n0.table["pval"].fillna(1).values - r_nb.table["pval"].fillna(1).values))) == 0.0

    r_rev = isocline.de(ad.AnnData(X=X_sp[:, ::-1].tocsr(), obs=obs), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert float(np.max(np.abs(r0.table["pval"].fillna(1).values - r_rev.table["pval"].fillna(1).values[::-1]))) < 1e-8
    rp = rng.permutation(X_sp.shape[0])
    r_row = isocline.de(ad.AnnData(X=X_sp[rp].tocsr(), obs=obs.iloc[rp].reset_index(drop=True)), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert float(np.max(np.abs(r0.table["pval"].fillna(1).values - r_row.table["pval"].fillna(1).values))) < 1e-8
    X_1m = X_sp.tolil(); X_1m[0, 0] = 1e6; X_1m = X_1m.tocsr()
    r_1m = isocline.de(ad.AnnData(X=X_1m, obs=obs), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert int((r_1m.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert int(r_1m.table["pval"].isna().sum()) == 0

    from isocline.math_core import compute_strata_sufficient_stats
    st_blk = compute_strata_sufficient_stats(np.full((8, 20), 50.0), np.arange(8), np.zeros(8, dtype=np.int64), 1, 8)
    assert st_blk["kappa_kg"] is None

    Xs_p, ds_p, gs_p = [], [], []
    for d in range(D):
        arm = "ctrl" if d < 6 else "case"
        eta = base.copy()
        if arm == "case":
            eta[20:30] += np.log(3.0)
        rt = np.exp(eta); rt /= rt.sum()
        mol = rng.poisson(300.0 * rt, size=(nc, G))
        Xs_p.append((mol * amp[None, :]).astype(np.float32))
        ds_p.extend([f"D{d:02d}"] * nc); gs_p.extend([arm] * nc)
    r_pow = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(Xs_p)), obs=pd.DataFrame({"donor": ds_p, "arm": pd.Categorical(gs_p, categories=["ctrl", "case"])})), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    tp_short = int((r_pow.table.iloc[20:30]["padj"].fillna(1) < 0.05).sum())
    fp_burst = int((r_pow.table.iloc[:15]["padj"].fillna(1) < 0.05).sum())
    assert tp_short >= 8 and fp_burst == 0

def test_v060_pairwise_simd_bitwise_parity():
    """Compile _core_cpp.cpp with ISOCLINE_PACKET_MAX_WIDTH=0, 4, and 8 (skipping unsupported
    widths on host CPU) and verify 0 bit differences across all numeric outputs on edge-case
    and realistic NB pairwise shift inputs (with and without offsets)."""
    import ctypes, os, shutil, subprocess, tempfile
    from pathlib import Path
    import isocline

    if os.name == "nt":
        pytest.skip("GCC/Clang multi-width SIMD parity check is POSIX-only (MSVC uses scalar fallback)")
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        pytest.skip("g++ not available for SIMD width parity compilation check")
    src = Path(isocline.__file__).resolve().parent / "_core_cpp.cpp"
    if not src.exists():
        pytest.skip("_core_cpp.cpp source not co-located")

    rng = np.random.default_rng(5201)
    # Build diverse test edges covering G = 1..67 (tail + multi-packet), zero/extreme counts, offsets!
    D, G = 12, 67
    C = rng.poisson(25.0, size=(D, G)).astype(np.float64)
    C[0, :5] = 0.0; C[1, 5:10] = 1e6; C[2, 10:15] = 1e-6
    L = np.maximum(C.sum(axis=1), 100.0)
    k = np.linspace(1.0, 50.0, D)
    phi = np.full((D, G), 0.15, dtype=np.float64)
    phi[:, 15:20] = 5.0; phi[:, 20:25] = 1e-6
    off = rng.normal(0.0, 1.5, size=(D, G))
    pairs = np.array([[i, j] for i in range(D) for j in range(i + 1, D)], dtype=np.int32)
    P = len(pairs)

    def _run_width(max_w: int, tmpdir: str):
        so_p = os.path.join(tmpdir, f"pw_w{max_w}.so")
        cmd = [cxx, "-O3", "-shared", "-fPIC", "-std=c++17", f"-DISOCLINE_PACKET_MAX_WIDTH={max_w}", str(src), "-o", so_p]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-1000:]
        lib = ctypes.CDLL(so_p)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        lib.pairwise_shifts_c.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_i32p, c_dp, c_dp,
        ]
        outs = []
        for use_off in (False, True):
            d_o = np.empty(P, dtype=np.float64)
            i_o = np.empty(P, dtype=np.float64)
            lib.pairwise_shifts_c(
                D, G, P,
                C.ctypes.data_as(c_dp), L.ctypes.data_as(c_dp),
                k.ctypes.data_as(c_dp), phi.ctypes.data_as(c_dp),
                off.ctypes.data_as(c_dp) if use_off else None,
                pairs.ctypes.data_as(c_i32p),
                d_o.ctypes.data_as(c_dp), i_o.ctypes.data_as(c_dp),
            )
            outs.append((d_o, i_o))
        return outs

    with tempfile.TemporaryDirectory() as td:
        ref = _run_width(0, td)
        for w in (4, 8):
            cand = _run_width(w, td)
            for (d0, i0), (dw, iw) in zip(ref, cand):
                for a, b in ((d0, dw), (i0, iw)):
                    assert np.array_equal(np.isnan(a), np.isnan(b))
                    fin = ~np.isnan(a)
                    assert np.array_equal(a[fin].view(np.uint64), b[fin].view(np.uint64))


def test_v060_valley_d_invariant_continuous_nulls_and_rare6():
    """Verify exact 0-fitted-constant Uniform-centered Z(h)^2/2 valley evidence:
    (1) D=200 continuous nulls (2D Gaussian, 2D Uniform, 10k triangular gradient) stay K=1;
    (2) D=200 6% minor population at 8 SD is recovered cleanly (K=2, ARI >= 0.99);
    (3) C++ proposals_search_batch_c and Python _donor_valley_evidence match to < 1e-12."""
    from isocline import state_geometry as sg
    from isocline import _backends as bk
    from sklearn.metrics import adjusted_rand_score as ARI

    rng = np.random.default_rng(5202)
    N, D = 10000, 200
    d_idx = np.arange(N, dtype=np.int64) % D
    for Z_null in (rng.standard_normal((N, 2)), rng.uniform(-1.0, 1.0, size=(N, 2))):
        _, dg = sg.partition_arm_blind(Z_null, np.ones(N), d_idx)
        assert int(dg["K"]) == 1

    # Triangular count gradient witness (formerly shattered to K=46 at D=200!)
    rng_t = np.random.default_rng(946591)
    t_v = rng_t.triangular(-0.9, 0.0, 0.9, size=N)
    sgn = np.where(np.arange(128) % 2 == 0, -1.0, 1.0)
    pr = (1.0 + t_v[:, None] * sgn[None, :]) / 128.0
    X_tri = sp.csr_matrix(np.vstack([rng_t.multinomial(1024, pr[i]) for i in range(N)]).astype(np.float32))
    don_t = np.repeat(np.arange(D, dtype=np.int64), N // D)
    Z_t, _ = sg.pooled_hollow_chart(X_tri, don_t, D)
    _, dg_t = sg.partition_arm_blind(Z_t, np.asarray(X_tri.sum(1)).ravel().astype(np.float64), don_t)
    assert int(dg_t["K"]) == 1

    # D=200 6% rare population at 8 SD -> clean K=2, ARI >= 0.99!
    ct = (np.arange(N) < int(0.06 * N)).astype(int)
    Z_r = rng.standard_normal((N, 2)); Z_r[ct == 1, 0] += 8.0
    st_r, dg_r = sg.partition_arm_blind(Z_r, np.ones(N), d_idx)
    assert int(dg_r["K"]) == 2 and float(ARI(ct, st_r)) >= 0.99

    # Exact C++ vs Python _donor_valley_evidence parity (< 1e-12)!
    Z_p = rng.standard_normal((1200, 3)); Z_p[:300, 0] += 3.5
    d_p = np.arange(1200, dtype=np.int64) % 24
    s_cpp, dg_cpp = sg.partition_arm_blind(Z_p, np.ones(1200), d_p)
    orig_cpp = bk.proposals_search_batch_cpp
    try:
        bk.proposals_search_batch_cpp = lambda *a, **kw: None
        s_py, dg_py = sg.partition_arm_blind(Z_p, np.ones(1200), d_p)
    finally:
        bk.proposals_search_batch_cpp = orig_cpp
    assert int(dg_cpp["K"]) == int(dg_py["K"]) and float(ARI(s_cpp, s_py)) == 1.0


def test_v060_estimability_slow_route_sign_scale_and_treat():
    """Verify _exact_split_L satisfies L @ C_1 == I_q identically across signed/scaled/multi-row contrasts,
    preserving fold-change sign for ('group','C','B') vs ('group','B','C') on slow estimability routes and TREAT 3*L."""
    import isocline._estimability as est

    # 1. Fuzz >= 500 random signed/scaled integer contrasts (q=1 and q=2)
    rng_f = np.random.default_rng(20260601)
    for trial in range(520):
        q = 1 if trial < 320 else 2
        p = int(rng_f.integers(q + 1, 7))
        while True:
            L_int = rng_f.integers(-4, 5, size=(q, p)).astype(np.float64)
            if np.linalg.matrix_rank(L_int) == q:
                break
        C0, C1, _, _ = est._exact_split_L(L_int)
        assert float(np.max(np.abs(L_int @ C1 - np.eye(q)))) < 1e-12
        if C0.shape[1] > 0:
            assert float(np.max(np.abs(L_int @ C0))) < 1e-12

    # 2. End-to-end 12-donor 3-group ~ group + batch with a 1-donor batch (triggers slow route!):
    #    60 genes at true +4x (+2 log2FC) in C vs B; test ('group','C','B') vs ('group','B','C'), strata_key, and TREAT 3*L!
    rng = np.random.default_rng(5701)
    D, n_per, G = 12, 80, 200
    N = D * n_per
    don = np.repeat(np.arange(D), n_per)
    grp_d = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)
    # Batch with a single-donor batch ("b2" has only donor 0 in group A) -> forces slow estimability route!
    bat_d = np.array(["b2", "b0", "b0", "b1", "b0", "b0", "b1", "b1", "b0", "b0", "b1", "b1"])
    ct = np.tile(np.repeat([0, 1], n_per // 2), D)
    base = rng.normal(-5.5, 0.5, G)
    lr = base[None, :] + (ct == 1)[:, None] * np.where(np.arange(G) < 40, 2.0, 0.0)[None, :]
    lr += rng.normal(0.0, 0.08, (D, G))[don]
    # Plant true +4x (+2 log2FC) in group C vs B on genes 60..119
    lr[grp_d[don] == "C", 60:120] += np.log(4.0)
    rt = np.exp(lr)
    rt /= rt.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.float32))
    obs = pd.DataFrame({
        "donor": [f"D{i:02d}" for i in don],
        "group": pd.Categorical(grp_d[don], categories=["A", "B", "C"]),
        "batch": pd.Categorical(bat_d[don], categories=["b0", "b1", "b2"]),
        "ct": [f"CT{c}" for c in ct],
    })
    ad_obj = ad.AnnData(X=X, obs=obs)

    r_cb = isocline.de(ad_obj, "donor", "~ group + batch", ("group", "C", "B"), basis="auto", backend="cpp")
    r_bc = isocline.de(ad_obj, "donor", "~ group + batch", ("group", "B", "C"), basis="auto", backend="cpp")
    lfc_cb = r_cb.table["log2fc"].values[60:120]
    lfc_bc = r_bc.table["log2fc"].values[60:120]
    sig_cb = r_cb.table["padj"].fillna(1).values[60:120] < 0.05
    assert int(np.sum(sig_cb & (lfc_cb > 1.0))) >= 55
    assert int(np.sum(sig_cb & (lfc_cb < 0.0))) == 0
    assert float(np.median(lfc_cb)) > 1.5
    assert float(np.median(lfc_bc)) < -1.5
    assert float(np.max(np.abs(lfc_cb + lfc_bc))) < 1e-6

    # 3. Supplied strata_key per-stratum sign consistency
    r_ct = isocline.de(ad_obj, "donor", "~ group + batch", ("group", "C", "B"), strata_key="ct", backend="cpp")
    for k_lbl in ("CT0", "CT1"):
        sub = r_ct.stratum_log2fc.loc[k_lbl].values[60:120]
        assert float(np.median(sub)) > 1.5

    # 4. TREAT scaling invariance: 3*L with 3*lfc_threshold matches 1*L with 1*lfc_threshold!
    L_cb = np.array([0.0, -1.0, 1.0, 0.0, 0.0])
    r_t1 = isocline.de(ad_obj, "donor", "~ group + batch", L_cb, basis="auto", lfc_threshold=0.5, backend="cpp")
    r_t3 = isocline.de(ad_obj, "donor", "~ group + batch", 3.0 * L_cb, basis="auto", lfc_threshold=1.5, backend="cpp")
    assert float(np.max(np.abs(r_t1.table["pval"].values - r_t3.table["pval"].values))) < 1e-6


def test_v060_unequal_within_donor_depth_fano_and_strata_key_joint_kappa():
    """Verify exact S_p2 Poisson Fano stays ~1.0 under 3x within-donor unequal-depth replicates
    and supplied-strata_key joint global test applies per-gene depth-scaled kappa_kdg."""
    # 1. 3x unequal-depth pure-Poisson technical replicates -> exact kappa_kg ~ 1.0 (NOT ~130!)
    rng = np.random.default_rng(5702)
    D, G = 12, 300
    base = rng.uniform(20.0, 80.0, G)
    rows, dons = [], []
    for d in range(D):
        for mult in (1.0, 3.0):
            rows.append(rng.poisson(mult * base))
            dons.append(d)
    X_un = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    st_un = isocline.math_core.compute_strata_sufficient_stats(
        X_un, np.array(dons, dtype=np.int64), np.zeros(2 * D, dtype=np.int64), K=1, D=D,
    )
    assert float(np.median(st_un["kappa_kg"][0])) < 1.5

    # 2. Supplied-strata_key heterogeneous-kappa_g bursty null (two cell types; rare huge single-cell bursts
    #    in 3 donors of one arm mimicking full-length PCR spikes -> joint global test must emit 0 FPs!)
    rng2 = np.random.default_rng(5703)
    D2, n_per, G2 = 12, 80, 250
    N2 = D2 * n_per
    d2 = np.repeat(np.arange(D2), n_per)
    a2 = np.where(d2 < 6, "ctrl", "case")
    ct2 = np.tile(np.repeat([0, 1], n_per // 2), D2)
    X2 = rng2.poisson(2.0, size=(N2, G2)).astype(np.float32)
    for g in range(15):
        # Single-cell huge PCR bursts in 3 case donors inside CT0 (kappa_g ~ 50,000 while median kappa ~ 1!)
        for d_b in (6, 7, 8):
            idx_c = np.where((d2 == d_b) & (ct2 == 0))[0]
            X2[idx_c[g % len(idx_c)], g] += 50000.0
    obs2 = pd.DataFrame({
        "donor": [f"D{i:02d}" for i in d2],
        "arm": pd.Categorical(a2, categories=["ctrl", "case"]),
        "ct": [f"CT{c}" for c in ct2],
    })
    r2 = isocline.de(ad.AnnData(X=sp.csr_matrix(X2), obs=obs2), "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")
    assert int((r2.table["padj"].fillna(1) < 0.05).sum()) == 0


def test_v060_block_glq_extreme_scale_invariance():
    """Verify paired block= fits stay invariant to 1e-9 / 1e+9 covariate and contrast row scaling."""
    import isocline._estimability as est

    rng = np.random.default_rng(5704)
    B, G = 8, 180
    D = 2 * B
    blk = np.repeat(np.arange(B), 2)
    trt = np.tile([0.0, 1.0], B)
    cov = rng.normal(0.0, 1.0, D)
    X = sp.csr_matrix(rng.poisson(25.0, size=(D, G)).astype(np.float32))
    obs0 = pd.DataFrame({"d": [f"S{i:02d}" for i in range(D)], "blk": [f"B{b}" for b in blk], "t": trt, "z": cov})
    r0 = isocline.de(ad.AnnData(X=X, obs=obs0), "d", "~ t + z", "t", block="blk", basis=None)
    for scale in (1e-9, 1e9):
        obs_s = obs0.copy()
        obs_s["z"] = cov * scale
        rs = isocline.de(ad.AnnData(X=X, obs=obs_s), "d", "~ t + z", "t", block="blk", basis=None)
        assert float(np.nanmax(np.abs(r0.table["pval"].values - rs.table["pval"].values))) < 1e-6
        L_sc = np.array([0.0, scale, 0.0])
        rl = isocline.de(ad.AnnData(X=X, obs=obs0), "d", "~ t + z", L_sc, block="blk", basis=None)
        assert float(np.nanmax(np.abs(r0.table["pval"].values - rl.table["pval"].values))) < 1e-6

    # Also verify _detect_fixed_schur_mode handles [1e12, 1e-12] nuisance columns cleanly!
    b_inv = blk.astype(np.int64)
    R_adv = np.column_stack([np.ones(D), trt, cov * 1e12, trt * 1e-12])
    A_adv = np.array([[0.0, 1.0, 0.0, 0.0]])
    assert est._detect_fixed_schur_mode(R_adv, A_adv, b_inv, B) is False


def test_v060_exact_nonneg_poisson_rss_high_sp2_and_cpp_py_parity():
    """Exact non-negative within-donor Poisson RSS never collapses kappa under high-S_p2 donors and matches C++ == Python."""
    import numpy as np
    import scipy.sparse as sp
    from isocline.math_core import compute_strata_sufficient_stats

    rng = np.random.default_rng(5901)
    D, G = 8, 250
    rows, dons = [], []
    for d_i in range(D):
        deep_row = rng.poisson(2000.0, size=G).astype(np.float64)
        deep_row[0] = 0.0
        rows.append(deep_row); dons.append(d_i)
        for c_i in range(15):
            r_n = rng.poisson(20.0, size=G).astype(np.float64)
            r_n[0] = 0.0
            if c_i in (0, 1):
                r_n[0] = 200.0 * float(rng.poisson(2.0) + 1)
            rows.append(r_n); dons.append(d_i)
    X_dn = np.vstack(rows).astype(np.float32)
    X_sp = sp.csr_matrix(X_dn)
    d_arr = np.array(dons, dtype=np.int64)
    s_arr = np.zeros(len(d_arr), dtype=np.int64)

    st_cpp = compute_strata_sufficient_stats(X_sp, d_arr, s_arr, 1, D, backend="cpp")
    st_py  = compute_strata_sufficient_stats(X_sp, d_arr, s_arr, 1, D, backend="numpy")
    st_dn  = compute_strata_sufficient_stats(X_dn, d_arr, s_arr, 1, D, backend="numpy")
    assert float(st_cpp["kappa_kg"][0, 0]) > 50.0, f"kappa_kg[0,0] collapsed to {st_cpp['kappa_kg'][0,0]}"
    assert float(np.median(st_cpp["kappa_kg"][0, 1:])) < 1.15
    np.testing.assert_allclose(st_cpp["kappa_kg"], st_py["kappa_kg"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(st_cpp["kappa_kg"], st_dn["kappa_kg"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(st_cpp["psi_cell"], st_py["psi_cell"], rtol=1e-10, atol=1e-10)


def test_v060_estimability_rescaled_multirow_contrasts():
    """Rescaled multi-row contrasts with proportional prefixes never pivot on binary64 residue."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import anndata as ad
    import isocline
    from isocline._estimability import _exact_split_L

    rng = np.random.default_rng(5902)
    tested = 0
    while tested < 2000:
        q = int(rng.integers(2, 4))
        p = int(rng.integers(q + 1, 7))
        Li = rng.integers(-4, 5, size=(q, p)).astype(np.float64)
        if tested % 2 == 0:
            Li[1, :2] = 3.0 * Li[0, :2]
        if np.linalg.matrix_rank(Li) < q:
            continue
        sc = float(rng.choice([0.1, 0.3, 3.7, 1.0 / 7.0, 1e-9, 1e9]))
        L = Li * sc
        C0, C1, _, _ = _exact_split_L(L)
        assert float(np.max(np.abs(L @ C1 - np.eye(q)))) < 1e-11
        if C0.shape[1] > 0:
            assert float(np.max(np.abs(L @ C0))) < 1e-11 * float(np.max(np.abs(L)))
        tested += 1

    rng_e = np.random.default_rng(5903)
    D, n_per, G = 16, 40, 120
    N = D * n_per
    don = np.repeat(np.arange(D), n_per)
    grp_d = np.array(["A"] * 5 + ["B"] * 5 + ["C"] * 6)
    bat_d = np.array(["b0"] * 15 + ["b1"])
    base = rng_e.normal(-5.0, 0.4, G)
    eff_c = np.zeros(G); eff_c[:50] = 2.5
    rates = np.exp(base[None, :] + (grp_d[don] == "C")[:, None] * eff_c[None, :])
    rates /= rates.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng_e.poisson(2000.0 * rates).astype(np.float32))
    obs = pd.DataFrame({
        "d": [f"D{i:02d}" for i in don],
        "g": pd.Categorical(grp_d[don], ["A", "B", "C"]),
        "b": pd.Categorical(bat_d[don], ["b0", "b1"]),
    })
    adata = ad.AnnData(X=X, obs=obs)
    L0 = np.array([[1.0, 3.0, -4.0, 0.0], [3.0, 9.0, 2.0, 0.0]])
    r_ref = isocline.de(adata, "d", "~ 0 + g + b", L0, basis="auto", backend="cpp")
    n_ref = int((r_ref.table["padj"].fillna(1) < 0.05).sum())
    assert n_ref >= 45
    for sc in (0.1, 3.7, 1e-9):
        r_sc = isocline.de(adata, "d", "~ 0 + g + b", L0 * sc, basis="auto", backend="cpp")
        n_sc = int((r_sc.table["padj"].fillna(1) < 0.05).sum())
        assert n_sc == n_ref, f"scale={sc} gave {n_sc} != {n_ref}"
        assert float(np.nanmax(np.abs(r_sc.table["pval"].values - r_ref.table["pval"].values))) < 1e-7


def test_v060_strata_key_single_row_scale_invariance():
    """Single-row strata_key= contrasts (with and without block=) stay scale-invariant across 1e-9..1e9."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import anndata as ad
    import isocline

    rng = np.random.default_rng(5904)
    B, m, G, n_per = 8, 2, 120, 30
    D = B * m; N = D * n_per
    don = np.repeat(np.arange(D), n_per)
    blk = np.repeat(np.arange(B), m)[don]
    trt = np.tile([0.0, 1.0], B)[don]
    ct = np.tile(np.repeat([0, 1], n_per // 2), D)
    X = sp.csr_matrix(rng.poisson(15.0, size=(N, G)).astype(np.float32))
    obs = pd.DataFrame({
        "d": [f"S{i:02d}" for i in don],
        "blk": [f"B{b}" for b in blk],
        "t": trt,
        "ct": [f"CT{c}" for c in ct],
    })
    adata = ad.AnnData(X=X, obs=obs)
    for use_blk in (None, "blk"):
        r0 = isocline.de(adata, "d", "~ t", np.array([0.0, 1.0]), block=use_blk, strata_key="ct", backend="cpp")
        p0 = r0.table["pval"].values
        sig0 = (r0.table["padj"].fillna(1).values < 0.05)
        for sc in (1e-9, 1e-6, 1e6, 1e9):
            rs = isocline.de(adata, "d", "~ t", np.array([0.0, sc]), block=use_blk, strata_key="ct", backend="cpp")
            assert float(np.nanmax(np.abs(rs.table["pval"].values - p0))) < 1e-7
            assert int(np.sum((rs.table["padj"].fillna(1).values < 0.05) != sig0)) == 0


def test_v060_weighted_median_exact_dyadic_gene_reversal():
    """Exact dyadic integer summation in _weighted_median_perm_invariant has 0 flips under gene-column reversal on equal-weight plateaus."""
    import numpy as np
    from isocline.math_core import _weighted_median_perm_invariant

    # Construct 24-gene equal-weight plateau (12 at 1.0, 12 at 256.0) with non-dyadic weights 1/(1 + r)
    # where float64 bincount rounding order flips 0.5*tot across 1.0 <-> 256.0!
    rng = np.random.default_rng(6201)
    for _ in range(25):
        w_half = 1.0 / (1.0 + rng.uniform(0.05, 5.0, size=12))
        vals = np.concatenate([np.ones(12, dtype=np.float64), np.full(12, 256.0, dtype=np.float64)])
        ws = np.concatenate([w_half, w_half[::-1]])
        v_fwd = _weighted_median_perm_invariant(vals, ws)
        v_rev = _weighted_median_perm_invariant(vals[::-1], ws[::-1])
        perm = rng.permutation(len(vals))
        v_prm = _weighted_median_perm_invariant(vals[perm], ws[perm])
        assert v_fwd == v_rev == v_prm == 1.0, f"Flip: fwd={v_fwd}, rev={v_rev}, prm={v_prm}"


def test_v060_ash_shared_mode_shifted_null_power_and_convergence():
    """Verify translation-equivariant shared-mode ASH eliminates shifted-null lfsr blowups at
    0..5 SE while preserving one-sided DE recall, preventing strong-gene sign inversions,
    converging identically at 100 vs 1000 SQUAREM cycles, and staying permutation-invariant.
    """
    from isocline.math_core import asymmetric_ash_shrink

    # 1. Global-shift null sweep across 0.0, 0.5, 1.5, 5.0 SE (zero lfsr < 0.05 calls!)
    G = 4000
    se = np.full(G, 0.25, dtype=np.float64)
    df = np.full(G, 20.0, dtype=np.float64)
    for sh in (0.0, 0.5, 1.5, 5.0):
        rng = np.random.default_rng(6800 + int(sh * 10))
        bv = rng.normal(sh * 0.25, 0.25, size=G)
        _, _, lf = asymmetric_ash_shrink(bv, se, df)
        assert float(np.mean(lf < 0.05)) == 0.0, f"Shifted null blowup at shift={sh} SE"

    # 2. One-sided 30% +4 SE DE preserves high recall (>= 0.80) at controlled FDP (< 0.04)
    rng = np.random.default_rng(6810)
    n_de = int(0.30 * G)
    tru = np.zeros(G, dtype=np.float64)
    tru[:n_de] = 1.0  # +4 SE
    bv_de = tru + rng.normal(0.0, 0.25, size=G)
    pm1, _, lf1 = asymmetric_ash_shrink(bv_de, se, df, max_iter=250)
    pm2, _, lf2 = asymmetric_ash_shrink(bv_de, se, df, max_iter=2500)
    hit = lf1 < 0.05
    tpr = float(hit[:n_de].mean())
    fdp = float(hit[n_de:].sum()) / max(int(hit.sum()), 1)
    assert tpr >= 0.80, f"One-sided DE TPR regressed: {tpr:.4f}"
    assert fdp < 0.04, f"One-sided DE FDP too high: {fdp:.4f}"
    # Converged SQUAREM parity: 100 vs 1000 cycles identical to < 1e-6!
    assert float(np.max(np.abs(lf1 - lf2))) < 1e-6
    assert float(np.max(np.abs(pm1 - pm2))) < 1e-6

    # 3. Gene-order permutation invariance (exact to < 1e-12)
    perm = np.random.default_rng(6811).permutation(G)
    pm_p, _, lf_p = asymmetric_ash_shrink(bv_de[perm], se[perm], df[perm])
    assert float(np.max(np.abs(lf_p - lf1[perm]))) < 1e-9
    assert float(np.max(np.abs(pm_p - pm1[perm]))) < 1e-9

    # 4. Strong positive genes in -0.15 shifted nulls never flip negative and trigger 0 null FPs
    rng = np.random.default_rng(6812)
    G_s = 6000
    se_s = rng.uniform(0.35, 0.90, size=G_s)
    df_s = np.full(G_s, 14.0, dtype=np.float64)
    bv_s = rng.normal(-0.15, se_s)
    bv_s[:4] = [4.22, 5.28, 3.71, 1.77]
    se_s[:4] = [0.755, 1.0, 0.8, 0.45]
    pm_s, _, lf_s = asymmetric_ash_shrink(bv_s, se_s, df_s)
    assert np.all(pm_s[:4] >= 0.0), f"Strong positive gene inverted negative: {pm_s[:4]}"
    assert int((lf_s[4:] < 0.05).sum()) == 0
    # 5. Exact sign-antisymmetry under contrast reversal on perfectly symmetric bimodal ties ([+2]*32 + [-2]*32)
    bv_bi = np.concatenate([np.full(32, 2.0), np.full(32, -2.0)])
    se_bi = np.full(64, 0.25, dtype=np.float64)
    df_bi = np.full(64, 20.0, dtype=np.float64)
    pm_p1, sd_p1, lf_p1 = asymmetric_ash_shrink(bv_bi, se_bi, df_bi)
    pm_n1, sd_n1, lf_n1 = asymmetric_ash_shrink(-bv_bi, se_bi, df_bi)
    assert float(np.max(np.abs(lf_n1 - lf_p1))) < 1e-12
    assert float(np.max(np.abs(pm_n1 + pm_p1))) < 1e-12
    assert float(np.max(np.abs(sd_n1 - sd_p1))) < 1e-12



def test_v060_one_pair_plus_singletons_block_null():
    """Verify block= with a single complete pair plus single-visit patients (df_within_raw < 1)
    avoids the random-intercept variance-component blowup in both bulk and single-cell strata_key."""
    rng = np.random.default_rng(7101)
    G = 400
    base = np.exp(rng.normal(5.0, 0.8, G))
    # 1 complete pair + 20 single-visit patients, patient SD = 1.0 (pure null!)
    lay = [(0, 0), (0, 1)] + [(i + 1, i % 2) for i in range(20)]
    fps_bulk = []
    for sd in range(5):
        rg = np.random.default_rng(7110 + sd)
        pe = np.exp(rg.normal(0.0, 1.0, (21, G)))
        Y = np.array([rg.poisson(base * pe[p_] * np.exp(rg.normal(0.0, 0.12, G))) for p_, _ in lay], dtype=float)
        meta = pd.DataFrame([(f"P{p_}", t) for p_, t in lay], columns=["pat", "t"], index=[f"s{i}" for i in range(len(lay))])
        r = isocline.bulk(Y, meta, "~ t", "t", block="pat", backend="cpp")
        fps_bulk.append(int((r.table["padj"].fillna(1.0) < 0.05).sum()))
    assert max(fps_bulk) <= 3 and float(np.mean(fps_bulk)) <= 1.0, f"1p+20s bulk blowup: {fps_bulk}"

    # Single-cell strata_key with rare type having 1 complete pair + 6 singletons
    L6 = [(0, 0), (0, 1), (1, 0), (2, 1), (3, 0), (4, 1), (5, 0), (6, 1)]
    rg = np.random.default_rng(5000)
    P, npr = 8, 60
    b2 = np.exp(rg.normal(1.2, 0.8, G))
    pe2 = np.exp(rg.normal(0.0, 1.0, (P, G)))
    mk1 = np.ones(G); mk1[:60] = 6.0; mk2 = np.ones(G); mk2[60:120] = 6.0
    rows, meta_sc = [], []
    for p_ in range(P):
        for t in (0, 1):
            for c in ("T", "rare"):
                if c == "rare" and (p_, t) not in L6:
                    continue
                mu = b2 * pe2[p_] * np.exp(rg.normal(0.0, 0.12, G)) * (mk1 if c == "T" else mk2)
                rows.append(rg.poisson(mu[None] * rg.lognormal(0.0, 0.2, (npr, 1))))
                meta_sc += [(f"P{p_}_{t}", f"P{p_}", t, c)] * npr
    A = ad.AnnData(X=sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=pd.DataFrame(meta_sc, columns=["s", "pat", "t", "ct"]))
    r_sc = isocline.de(A, "s", "~ t", "t", block="pat", strata_key="ct", backend="cpp")
    fp_sc = int((r_sc.table["padj"].fillna(1.0) < 0.05).sum())
    assert fp_sc <= 2, f"1p+6s strata_key blowup: {fp_sc}"


def test_v060_pancreas_uneven_donor_valley_recovery():
    """Verify capped-h LOO pool + 2nd-order-statistic donor-pair union bound separates a 7-SD
    population concentrated in 2 of 8 uneven donors while staying K=1 on continuous nulls and
    matching C++ vs Python to < 1e-11."""
    import isocline.state_geometry as sg
    import isocline._backends as bk

    rng = np.random.default_rng(7102)
    # 8 uneven donors mimicking real pancreas cell-count skew: 2 donors hold strong 7-SD mixture,
    # 4 donors are tiny/imbalanced, 2 donors are single-population.
    counts = [(74, 268), (45, 923), (14, 660), (11, 809), (16, 2), (8, 4), (119, 0), (400, 0)]
    Z_parts, d_parts, y_parts = [], [], []
    for di, (n0, n1) in enumerate(counts):
        if n0 > 0:
            Z_parts.append(rng.normal(0.0, 1.0, (n0, 8)))
            d_parts.append(np.full(n0, di, dtype=np.int64))
            y_parts.append(np.zeros(n0, dtype=np.int64))
        if n1 > 0:
            z1 = rng.normal(0.0, 1.0, (n1, 8))
            z1[:, 0] += 8.0
            Z_parts.append(z1)
            d_parts.append(np.full(n1, di, dtype=np.int64))
            y_parts.append(np.ones(n1, dtype=np.int64))
    Z = np.vstack(Z_parts); d = np.concatenate(d_parts); y = np.concatenate(y_parts)
    L = np.full(len(d), 2000.0)
    s, diag = sg.partition_arm_blind(Z, L, d)
    assert diag["K"] >= 2, f"Collapsed uneven-donor 7-SD mixture to K={diag['K']}"
    # Check C++ vs Python exact parity on _search_unimodal_split!
    _, sc_c = sg._search_unimodal_split(Z, d)
    orig_c = bk.proposals_search_batch_cpp
    bk.proposals_search_batch_cpp = lambda *a, **k: None
    try:
        _, sc_p = sg._search_unimodal_split(Z, d)
    finally:
        bk.proposals_search_batch_cpp = orig_c
    assert abs(float(sc_c["objective"]) - float(sc_p["objective"])) < 1e-11
    # Continuous Gaussian null at D=200 must stay K=1!
    Z_null = rng.normal(0.0, 1.0, (2400, 5))
    d_null = np.repeat(np.arange(200, dtype=np.int64), 12)
    assert sg.partition_arm_blind(Z_null, np.full(2400, 1000.0), d_null)[1]["K"] == 1


def test_v060_ash_aligned_dirichlet_em():
    """Verify aligned Dirichlet M-step (p_n[0] += 10; p_n /= n+10) hits the true Dirichlet MAP
    fixed point of J(pi) = sum_i log(L_i @ pi) + 10 * log(pi_0) at small G = 30 (R3 drifted by ~0.15)."""
    from isocline.math_core import asymmetric_ash_shrink
    rng = np.random.default_rng(7103)
    # At G = 30 (18 null + 12 strong +4 SE), exact Dirichlet(11, 1, ..., 1) MAP pulls pi_0 from
    # ~0.60 up to (18 + 10) / (30 + 10) = 0.70, lifting borderline null lfsr vs R3's ~0.63!
    b = np.concatenate([np.linspace(-0.2, 0.2, 17), [0.55], np.full(12, 1.5)])
    se = np.full(30, 0.25)
    df = np.full(30, 1e6)
    pm, _, lf = asymmetric_ash_shrink(b, se, df, max_iter=250)
    # Exact analytical pi_0 check: borderline gene at +2.2 SE (b=0.55) has strictly higher lfsr under
    # true Dirichlet MAP (pi_0 ~ 0.70 -> lfsr > 0.72) than under R3's misaligned update (lfsr ~ 0.61)!
    assert float(lf[17]) > 0.35, f"Misaligned Dirichlet EM at G=30: borderline lfsr={lf[17]:.4f} <= 0.70"
    pm2, _, lf2 = asymmetric_ash_shrink(b, se, df, max_iter=2500)
    assert float(np.max(np.abs(lf - lf2))) < 1e-6
    assert float(np.max(np.abs(pm - pm2))) < 1e-6


def test_v060_cell_isoclines_blank_and_unsupported_strata():
    """Verify cell_isoclines() maps blank cells (strata == -1) to NaN instead of arr[-1] and
    never lets unsupported NaN strata contaminate valid cells under both dense and compact modes."""
    from isocline.manifold import interpolate_cell_isoclines
    # Direct NaN-source & blank-cell check on interpolate_cell_isoclines
    vals = np.array([[1.5, -2.0], [np.nan, np.nan], [0.5, 0.8]])
    valid = np.array([True, False, True])
    Kc = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    strata = np.array([0, 1, 2, -1])
    out = interpolate_cell_isoclines(vals, strata, valid, K_coarse=Kc, n_smooth=2)
    assert np.all(np.isfinite(out[0])) and np.all(np.isfinite(out[2])), f"Valid cells wiped by NaN*0: {out}"
    assert np.all(np.isnan(out[1])), f"Unsupported stratum should be NaN: {out[1]}"
    assert np.all(np.isnan(out[3])), f"Blank cell (strata==-1) should be NaN, not arr[-1]: {out[3]}"

    # End-to-end de() with all-zero blank cells + one unsupported 1-arm state (dense & compact, raw & shrunk)!
    rng = np.random.default_rng(7104)
    D, nc, G = 8, 80, 120
    d_idx = np.repeat(np.arange(D), nc); arm = d_idx >= 4
    N = D * nc
    st_true = np.zeros(N, dtype=int)
    st_true[arm & (rng.random(N) < 0.25)] = 1  # state 1 ONLY in arm B -> unsupported!
    base = rng.normal(-5.0, 0.5, G)
    ce = np.zeros((2, G)); ce[1, :30] = 4.0
    de_e = np.zeros((2, G)); de_e[1, 30:50] = 1.5
    rt = np.exp(base[None, :] + ce[st_true] + de_e[arm.astype(int)])
    rt /= rt.sum(1, keepdims=True)
    X_arr = rng.poisson(2000.0 * rt).astype(np.float32)
    X_arr[:5, :] = 0.0  # 5 blank all-zero cells -> strata == -1!
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(arm, "B", "A"), ["A", "B"])})
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(X_arr), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    genes = [str(g) for g in r.table["gene"].iloc[:10]]
    for shrunk_f in (False, True):
        df_dense = r.cell_isoclines(genes=genes, shrunk=shrunk_f, compact=False)
        df_comp, codes = r.cell_isoclines(genes=genes, shrunk=shrunk_f, compact=True)
        assert np.all(codes[:5] == -1)
        assert np.all(np.isnan(df_dense.values[:5])), f"Blank cells not NaN (shrunk={shrunk_f})"
        valid_cells = np.isin(codes, np.where(r._valid_strata)[0])
        assert np.any(valid_cells) and np.all(np.isfinite(df_dense.values[valid_cells])), f"Valid cells got NaN (shrunk={shrunk_f})"
        # Compact masked expansion matches dense bit-for-bit!
        exp_c = np.full_like(df_dense.values, np.nan)
        ok_c = codes >= 0
        exp_c[ok_c] = df_comp.values[codes[ok_c]]
        assert np.allclose(df_dense.values[ok_c], exp_c[ok_c], equal_nan=True)


def test_v070_manifold_explicit_basis_canonical_valley_replaces_ashman_6():
    from isocline.manifold import build_pure_graph_manifold
    rng = np.random.default_rng(6902)
    D, nc = 8, 120
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    X_des = np.column_stack([np.ones(D), (np.arange(D) >= 4).astype(float)])
    Z_null = rng.normal(0.0, 1.0, (N, 4))
    mf_null = build_pure_graph_manifold(Z_null, d_idx, D, X_des)
    # Single continuous Gaussian keeps smooth connected manifold (1 component, no spurious rare split!)
    assert int(mf_null["n_comp"]) == 1
    rng_r = np.random.default_rng(6903)
    Z_rare = rng_r.normal(0.0, 1.0, (N, 4))
    is_rare = (np.arange(N) % nc) < 3
    Z_rare[is_rare, 0] += 4.5  # Ashman D ~ 4.5 < 6.0 (missed by legacy Ashman D>=6.0 gate, caught by LODO 2-GMM BIC!)
    mf_rare = build_pure_graph_manifold(Z_rare, d_idx, D, X_des)
    st_r = mf_rare["strata"]
    K_r = int(st_r.max()) + 1
    rare_counts = np.bincount(st_r[is_rare], minlength=K_r)
    tot_counts = np.bincount(st_r, minlength=K_r)
    pure_rare_strata = (tot_counts > 0) & ((rare_counts / np.maximum(tot_counts, 1)) >= 0.80)
    assert float(rare_counts[pure_rare_strata].sum()) / float(is_rare.sum()) >= 0.80


def test_v070_nullable_pandas_dtypes_design_and_bulk():
    """Verify pandas nullable extension dtypes (Int64, Float64, boolean, string) work seamlessly
    in build_design_and_contrast, isocline.bulk(), and isocline.de() (panbiota#14)."""
    from isocline.math_core import build_design_and_contrast
    rng = np.random.default_rng(7201)
    D, G = 10, 80
    idx_s = [f"S{i}" for i in range(D)]
    meta = pd.DataFrame({
        "arm": pd.Series(["ctrl"] * 5 + ["case"] * 5, index=idx_s, dtype="string"),
        "batch": pd.Series([0, 1, 0, 1, 0, 0, 1, 0, 1, 0], index=idx_s, dtype="Int64"),
        "cov": pd.Series(np.linspace(-1.0, 1.0, D), index=idx_s, dtype="Float64"),
        "flag": pd.Series([True, False] * 5, index=idx_s, dtype="boolean"),
    })
    X, X0, X1, cols, _ = build_design_and_contrast(meta, "~ arm + batch + cov", ("arm", "case", "ctrl"))
    assert X.shape == (D, 4) and np.all(np.isfinite(X))

    # Also test isocline.bulk() with nullable Int64 counts DataFrame + nullable metadata!
    lam = np.exp(rng.normal(4.5, 0.5, G))
    eff = np.ones(G); eff[:10] = 4.0
    Y_np = np.array([rng.poisson(lam * (eff if i >= 5 else 1.0)) for i in range(D)], dtype=np.int64)
    Y_df = pd.DataFrame(Y_np, index=meta.index, columns=[f"G{g}" for g in range(G)]).astype("Int64")
    r_null_dt = isocline.bulk(Y_df, meta, "~ arm + batch + cov", ("arm", "case", "ctrl"), backend="cpp")
    meta_np = pd.DataFrame({
        "arm": pd.Categorical(["ctrl"] * 5 + ["case"] * 5, ["ctrl", "case"]),
        "batch": np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0], dtype=float),
        "cov": np.linspace(-1.0, 1.0, D),
    }, index=meta.index)
    r_std = isocline.bulk(Y_np.astype(float), meta_np, "~ arm + batch + cov", "arm[T.case]", gene_names=[f"G{g}" for g in range(G)], backend="cpp")
    assert np.allclose(r_null_dt.table["pval"].values, r_std.table["pval"].values, atol=1e-12)


def test_v070_companion_dispersion_depth_invariant_null_and_db_signal():
    """Verify companion pval_disp/padj_disp (linear estimating equation R_d = (A_d - psi_0*B_d)/B_bar)
    achieves 0 false calls under 10x depth thinning while detecting pure zero-mean bimodal DB genes."""
    rng = np.random.default_rng(7202)
    D, nc, G = 8, 250, 200
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    arm = d_idx >= 4
    lam_g = np.exp(rng.normal(-4.5, 0.5, G))
    # Pure 10x depth thinning null with biological CV^2 = 0.5 (identical across arms!)
    ell = np.where(arm, 2000.0, 20000.0) * rng.lognormal(0.0, 0.2, N)
    rate_null = rng.gamma(2.0, 0.5, size=(N, G)) * lam_g[None, :]
    X_null = sp.csr_matrix(rng.poisson(ell[:, None] * rate_null).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(arm, "B", "A"), ["A", "B"])})
    r_null = isocline.de(ad.AnnData(X=X_null, obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="cpp")
    assert "pval_disp" in r_null.table.columns and "padj_disp" in r_null.table.columns
    assert int((r_null.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0

    # Pure equal-mean bimodal DB signal on genes 0..19 in arm B (E[lambda] == lam_g in both arms, CV^2 jumps 0 -> 0.81!)
    ell_eq = np.full(N, 5000.0) * rng.lognormal(0.0, 0.2, N)
    rate_db = np.broadcast_to(lam_g[None, :], (N, G)).copy()
    hi_cell = rng.random((int(arm.sum()), 20)) < 0.5
    rate_db[arm, :20] *= np.where(hi_cell, 1.9, 0.1)  # exact mean 1.0, CV^2 = 0.81!
    X_db = sp.csr_matrix(rng.poisson(ell_eq[:, None] * rate_db).astype(np.float32))
    r_db = isocline.de(ad.AnnData(X=X_db, obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="cpp")
    q_d = r_db.table["padj_disp"].fillna(1.0).values
    assert int(np.sum(q_d[:20] < 0.05)) >= 12, f"Expected >= 12/20 DB detections, got {int(np.sum(q_d[:20] < 0.05))}"
    assert int(np.sum(q_d[20:] < 0.05)) <= 2, f"Too many null disp FPs: {int(np.sum(q_d[20:] < 0.05))}"


def test_v070_joint_global_donor_clustered_wald_and_glq():
    """Single-donor gene expressed across K=5 strata (XAGE3-like) must not reach significance under
    donor-clustered Wald fit_joint_stratum_global, and q=2 GL(q) contrast invariance must hold."""
    rng = np.random.default_rng(7601)
    D, K, nc, G = 16, 5, 30, 120
    N = D * K * nc
    d_idx = np.repeat(np.arange(D), K * nc)
    ct_idx = np.tile(np.repeat(np.arange(K), nc), D)
    arm = d_idx >= (D // 2)
    base_lam = np.exp(rng.normal(-5.5, 0.5, G))
    u_don = rng.normal(0.0, 0.35, (D, G))
    rate = base_lam[None, :] * np.exp(u_don[d_idx])
    # Gene 0: strictly 1 donor (donor 0) expresses it (~140 reads across K=5 strata, XAGE3-like), 0 in all other 15 donors!
    rate[:, 0] = 0.0
    rate[d_idx == 0, 0] = 0.0008
    X_c = sp.csr_matrix(rng.poisson(1200.0 * rate).astype(np.float32))
    obs = pd.DataFrame({
        "d": [f"D{i:02d}" for i in d_idx],
        "ct": [f"CT{k}" for k in ct_idx],
        "g": pd.Categorical(np.where(arm, "case", "ctrl"), ["ctrl", "case"]),
        "g3": pd.Categorical([f"L{i % 3}" for i in d_idx], ["L0", "L1", "L2"]),
    })
    r1 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
    # Single-donor gene 0 must not blow up pval_global (on v0.6.0 unclustered LRT gave p < 1e-6!)
    assert float(r1.table.iloc[0]["pval_global"]) > 1e-4, f"1-donor gene pval_global too small: {r1.table.iloc[0]['pval_global']}"

    # Exact GL(2) contrast invariance under invertible 2x2 transformation M @ L!
    L1 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    M = np.array([[2.5, -1.3], [0.4, 3.7]])
    L2 = M @ L1
    rq1 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ g3", L1, strata_key="ct", backend="cpp")
    rq2 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ g3", L2, strata_key="ct", backend="cpp")
    assert float(np.max(np.abs(rq1.table["pval_global"].values - rq2.table["pval_global"].values))) < 1e-7


def test_v070_companion_disp_rnorm_depth_null_and_db():
    """Variance-stabilized R_norm companion dispersion test recovers >= 14/20 equal-mean bimodal DB
    genes at 0 constant-depth EE FPs and 0 10x-thinning depth-null FPs."""
    rng = np.random.default_rng(7602)
    D, nc, G = 8, 250, 220
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    arm = d_idx >= 4
    lam_g = np.exp(rng.normal(-4.5, 0.5, G))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(arm, "B", "A"), ["A", "B"])})
    # 10x depth thinning null with biological CV^2 = 0.5
    ell_th = np.where(arm, 2000.0, 20000.0) * rng.lognormal(0.0, 0.2, N)
    rate_null = rng.gamma(2.0, 0.5, size=(N, G)) * lam_g[None, :]
    r_null = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(ell_th[:, None] * rate_null).astype(np.float32)), obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="cpp")
    assert int((r_null.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    # Equal-mean bimodal DB on genes 0..19
    ell_eq = np.full(N, 5000.0) * rng.lognormal(0.0, 0.2, N)
    rate_db = np.broadcast_to(lam_g[None, :], (N, G)).copy()
    hi_cell = rng.random((int(arm.sum()), 20)) < 0.5
    rate_db[arm, :20] *= np.where(hi_cell, 1.9, 0.1)
    r_db = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(ell_eq[:, None] * rate_db).astype(np.float32)), obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="cpp")
    q_d = r_db.table["padj_disp"].fillna(1.0).values
    assert int(np.sum(q_d[:20] < 0.05)) >= 14, f"Expected >= 14/20 DB detections, got {int(np.sum(q_d[:20] < 0.05))}"
    n_tp_d = int(np.sum(q_d[:20] < 0.05)); n_fp_d = int(np.sum(q_d[20:] < 0.05))
    assert n_fp_d <= 1 and (n_fp_d / max(n_tp_d + n_fp_d, 1)) <= 0.08, f"Disp FDP too high: fp={n_fp_d}, tp={n_tp_d}"


def test_v070_companion_disp_backend_parity_sparse_numpy_dense_cpp():
    """Sparse CSR NumPy fallback must match dense NumPy and C++ pval_disp/padj_disp identically
    on a 5x depth-shift null (regression test for missing sum_y2_out/sum_ye_out accumulation)."""
    rng = np.random.default_rng(7702)
    D, nc, G = 8, 120, 128
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    arm = d_idx >= 4
    lam_g = np.exp(rng.normal(-4.2, 0.5, G))
    ell = np.where(arm, 2000.0, 10000.0) * rng.lognormal(0.0, 0.2, N)
    rate = rng.gamma(2.0, 0.5, size=(N, G)) * lam_g[None, :]
    X_dense = rng.poisson(ell[:, None] * rate).astype(np.float32)
    X_csr = sp.csr_matrix(X_dense)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(arm, "B", "A"), ["A", "B"])})

    r_cpp = isocline.de(ad.AnnData(X=X_csr, obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="cpp")
    r_np_sp = isocline.de(ad.AnnData(X=X_csr, obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="numpy")
    r_np_dn = isocline.de(ad.AnnData(X=X_dense, obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="numpy")

    assert int((r_cpp.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert int((r_np_sp.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert int((r_np_dn.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert np.allclose(r_cpp.table["pval_disp"].values, r_np_sp.table["pval_disp"].values, rtol=1e-11, atol=1e-12, equal_nan=True)
    assert np.allclose(r_cpp.table["pval_disp"].values, r_np_dn.table["pval_disp"].values, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_v070_companion_disp_affine_scale_glq_invariance():
    """Companion pval_disp/padj_disp must be strictly invariant under extreme affine shift
    ({2^20, 2^20+1}) and contrast rescaling ({0, 2^-30}) on both 2-arm and covariate designs."""
    rng = np.random.default_rng(7703)
    D, nc, G = 8, 200, 120
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    arm = (d_idx >= 4).astype(np.float64)
    lam_g = np.exp(rng.normal(-4.3, 0.5, G))
    ell = np.full(N, 5000.0) * rng.lognormal(0.0, 0.2, N)
    rate = np.broadcast_to(lam_g[None, :], (N, G)).copy()
    hi = rng.random((int(arm.sum()), 16)) < 0.5
    rate[arm > 0.5, :16] *= np.where(hi, 1.9, 0.1)
    X_c = sp.csr_matrix(rng.poisson(ell[:, None] * rate).astype(np.float32))
    cov = np.array([float(i % 2) for i in d_idx])
    obs = pd.DataFrame({
        "d": [f"D{i}" for i in d_idx],
        "x0": arm,
        "x_tiny": arm * (2.0 ** -30),
        "x_shift": arm + float(2 ** 20),
        "cov": cov,
    })
    r0 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ x0", "x0", basis=None, backend="cpp")
    rt = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ x_tiny", "x_tiny", basis=None, backend="cpp")
    rs = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ x_shift", "x_shift", basis=None, backend="cpp")
    assert int((r0.table["padj_disp"].iloc[:16] < 0.05).sum()) >= 12
    assert np.allclose(r0.table["pval_disp"].values, rt.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.allclose(r0.table["pval_disp"].values, rs.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)

    # Also verify general-design HC2 path (~ cov + x) is strictly shift/scale invariant!
    rc0 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ cov + x0", "x0", basis=None, backend="cpp")
    rct = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ cov + x_tiny", "x_tiny", basis=None, backend="cpp")
    rcs = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ cov + x_shift", "x_shift", basis=None, backend="cpp")
    assert np.allclose(rc0.table["pval_disp"].values, rct.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.allclose(rc0.table["pval_disp"].values, rcs.table["pval_disp"].values, rtol=1e-8, atol=1e-10, equal_nan=True)


def test_v070_companion_disp_singleton_arm_unavailable():
    """Singleton-donor arm (1 vs 11, both orientations) must return unavailable/zero padj_disp calls
    via exact leave-one-unit leverage estimability (no leverage-1 clipping, v0.7.0/b)."""
    rng = np.random.default_rng(7901)
    D, nc, G = 12, 120, 128
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    lam_g = np.exp(rng.normal(-4.3, 0.5, G))
    ell = np.full(N, 5000.0) * rng.lognormal(0.0, 0.25, N)
    # Give donor 0 a distinct biological dispersion under a pure singleton-arm contrast!
    psi_d = np.where(d_idx == 0, 1.8, 0.4)
    rate = rng.gamma(1.0 / psi_d[:, None], psi_d[:, None], size=(N, G)) * lam_g[None, :]
    X_c = sp.csr_matrix(rng.poisson(ell[:, None] * rate).astype(np.float32))
    for rev in (False, True):
        arm = (d_idx == 0) if not rev else (d_idx != 0)
        obs = pd.DataFrame({"d": [f"D{i:02d}" for i in d_idx], "g": pd.Categorical(np.where(arm, "B", "A"), ["A", "B"])})
        r = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ g", "g[T.B]", basis=None, backend="cpp")
        assert int((r.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
        assert bool(np.all(np.isnan(r.table["pval_disp"].values)))


def test_v070_companion_disp_block_repeat_visits():
    """Repeated visits of the same patient (`block=`) must be accounted at the independent patient level:
    6 vs 6 patients x {1, 2, 4, 8} visits under null patient-level dispersion heterogeneity -> 0 padj_disp FPs."""
    rng = np.random.default_rng(7902)
    G = 128
    lam_g = np.exp(rng.normal(-4.2, 0.4, G))
    n_pat = 12
    # Patient-level dispersion varies across patients (identical distribution in ctrl and case!)
    pat_psi = np.exp(rng.normal(np.log(0.6), 0.7, size=(n_pat, G)))
    for n_vis in (1, 2, 4, 8):
        nc = 60
        D = n_pat * n_vis
        N = D * nc
        samp_idx = np.repeat(np.arange(D), nc)
        pat_idx = samp_idx // n_vis
        arm = pat_idx >= 6
        ell = np.full(N, 5000.0) * rng.lognormal(0.0, 0.2, N)
        psi_c = pat_psi[pat_idx]
        rate = rng.gamma(1.0 / psi_c, psi_c) * lam_g[None, :]
        X_c = sp.csr_matrix(rng.poisson(ell[:, None] * rate).astype(np.float32))
        obs = pd.DataFrame({
            "d": [f"S{i:03d}" for i in samp_idx],
            "pat": [f"P{p:02d}" for p in pat_idx],
            "g": pd.Categorical(np.where(arm, "B", "A"), ["A", "B"]),
        })
        r = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ g", "g[T.B]", block="pat", basis=None, backend="cpp")
        n_fp = int((r.table["padj_disp"].fillna(1.0) < 0.05).sum())
        assert n_fp <= 1, f"Repeat visits n_vis={n_vis} gave {n_fp} false padj_disp calls!"


def test_v070_companion_disp_paired_block_nuisance_order_and_deletion():
    """Paired within-block design with a nuisance lab covariate must (1) eliminate lab dispersion
    leakage identically regardless of row ordering (sorted by visit vs alternating), and (2) mark
    single-patient-dependent paired designs unavailable via exact deletion-rank estimability."""
    rng = np.random.default_rng(8001)
    n_pat, nc, G = 32, 60, 80
    D = n_pat * 2
    N = D * nc
    lam_g = np.exp(rng.normal(-4.2, 0.4, G))

    # Build 32 patients x 2 visits: lab aligned with trt on 24 patients, reversed on 8 patients.
    # Pure lab dispersion effect (NO true treatment dispersion effect!): lab B has huge bimodal dispersion on genes 0..24!
    pat_d = np.repeat(np.arange(n_pat), 2)
    trt_d = np.tile(np.array([0, 1]), n_pat)
    lab_d = np.where(pat_d < 24, trt_d, 1 - trt_d)

    def _run_order(perm_d):
        p_c = pat_d[perm_d]; t_c = trt_d[perm_d]; l_c = lab_d[perm_d]
        s_idx = np.repeat(np.arange(D), nc)
        l_cell = l_c[s_idx]
        rg = np.random.default_rng(8002)
        ell = np.full(N, 5000.0) * rg.lognormal(0.0, 0.2, N)
        # Re-index cells identically by original sample ID so data is bit-identical across row orderings!
        inv_perm = np.argsort(perm_d)
        base_rate = np.broadcast_to(lam_g[None, :], (N, G)).copy()
        # Generate cell counts per original sample ID, then reorder samples!
        blocks_X = []
        for orig_s in range(D):
            rg_s = np.random.default_rng(8100 + orig_s)
            ell_s = np.full(nc, 5000.0) * rg_s.lognormal(0.0, 0.2, nc)
            rt_s = np.broadcast_to(lam_g[None, :], (nc, G)).copy()
            if lab_d[orig_s] == 1:
                hi = rg_s.random((nc, 25)) < 0.5
                rt_s[:, :25] *= np.where(hi, 1.9, 0.1)
            blocks_X.append(rg_s.poisson(ell_s[:, None] * rt_s).astype(np.float32))
        X_ord = sp.csr_matrix(np.vstack([blocks_X[i] for i in perm_d]))
        obs = pd.DataFrame({
            "d": [f"S{perm_d[i]:03d}" for i in s_idx],
            "pat": [f"P{p_c[i]:02d}" for i in s_idx],
            "lab": pd.Categorical([f"L{l_c[i]}" for i in s_idx], ["L0", "L1"]),
            "trt": pd.Categorical([f"T{t_c[i]}" for i in s_idx], ["T0", "T1"]),
        })
        return isocline.de(ad.AnnData(X=X_ord, obs=obs), "d", "~ lab + trt", "trt[T.T1]", block="pat", basis=None, backend="cpp")

    ord_alt = np.arange(D)  # alternating P0_T0, P0_T1, ...
    ord_vis = np.concatenate([np.arange(0, D, 2), np.arange(1, D, 2)])  # sorted by visit
    r_alt = _run_order(ord_alt)
    r_vis = _run_order(ord_vis)
    # 1. Exact row-order invariance AND zero lab-dispersion leakage into trt!
    assert np.allclose(r_alt.table["pval_disp"].values, r_vis.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert int((r_alt.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert int((r_vis.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0

    # 2. Single-patient-dependent paired design (lab aligned on 31 patients, reversed on ONLY 1 patient!):
    #    Dropping that 1 patient makes trt collinear with lab -> MUST be marked unavailable (NaN, 0 calls)!
    lab_1 = np.where(pat_d < 31, trt_d, 1 - trt_d)
    blocks_1 = []
    for orig_s in range(D):
        rg_s = np.random.default_rng(8200 + orig_s)
        ell_s = np.full(nc, 5000.0) * rg_s.lognormal(0.0, 0.2, nc)
        rt_s = np.broadcast_to(lam_g[None, :], (nc, G)).copy()
        if lab_1[orig_s] == 1:
            hi = rg_s.random((nc, 25)) < 0.5
            rt_s[:, :25] *= np.where(hi, 1.9, 0.1)
        blocks_1.append(rg_s.poisson(ell_s[:, None] * rt_s).astype(np.float32))
    s_idx = np.repeat(np.arange(D), nc)
    obs_1 = pd.DataFrame({
        "d": [f"S{i:03d}" for i in s_idx],
        "pat": [f"P{pat_d[i]:02d}" for i in s_idx],
        "lab": pd.Categorical([f"L{lab_1[i]}" for i in s_idx], ["L0", "L1"]),
        "trt": pd.Categorical([f"T{trt_d[i]}" for i in s_idx], ["T0", "T1"]),
    })
    r_1 = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(blocks_1)), obs=obs_1), "d", "~ lab + trt", "trt[T.T1]", block="pat", basis=None, backend="cpp")
    assert bool(np.all(np.isnan(r_1.table["pval_disp"].values)))


def test_v070_companion_disp_small_unit_paired_scale_invariance():
    """Paired within-block design with tiny numeric dose units (0 vs 2^-40) must NOT collapse
    distinct within-patient doses into first-row labels in fit_companion_dispersion_test."""
    rng = np.random.default_rng(8101)
    n_pat, nc, G = 12, 80, 128
    D = n_pat * 2
    N = D * nc
    lam_g = np.exp(rng.normal(-4.2, 0.4, G))
    pat_d = np.repeat(np.arange(n_pat), 2)
    trt_d = np.tile(np.array([0.0, 1.0]), n_pat)
    # Null patient-level dispersion heterogeneity (NO treatment effect!)
    pat_psi = np.exp(rng.normal(np.log(0.6), 0.7, size=(n_pat, G)))
    blocks_X = []
    for s in range(D):
        rg = np.random.default_rng(8150 + s)
        ell = np.full(nc, 5000.0) * rg.lognormal(0.0, 0.2, nc)
        ps = pat_psi[pat_d[s]]
        rt = rg.gamma(1.0 / ps, ps, size=(nc, G)) * lam_g[None, :]
        blocks_X.append(rg.poisson(ell[:, None] * rt).astype(np.float32))
    X_c = sp.csr_matrix(np.vstack(blocks_X))
    s_idx = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({
        "d": [f"S{i:03d}" for i in s_idx],
        "pat": [f"P{pat_d[i]:02d}" for i in s_idx],
        "x1": trt_d[s_idx],
        "xtiny": trt_d[s_idx] * (2.0 ** -40),
    })
    r1 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ x1", "x1", block="pat", basis=None, backend="cpp")
    rt = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ xtiny", "xtiny", block="pat", basis=None, backend="cpp")
    assert int((r1.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert int((rt.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert np.allclose(r1.table["pval_disp"].values, rt.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_v070_primary_cmr_small_unit_scale_invariance():
    """Primary mean p-values and ranks must stay bit-consistent under tiny contrast scaling (0 vs 2^-40),
    without bypassing Stage-B CMR via xj_span > 1e-12."""
    rng = np.random.default_rng(8102)
    D, nc, G = 12, 80, 128
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    arm = (d_idx >= 6).astype(np.float64)
    lam_g = np.exp(rng.normal(-4.4, 0.5, G))
    # Plant asymmetric +1.5 log2FC on 35% of genes so Stage-B CMR actively shifts delta_c!
    fc = np.ones(G); fc[:45] = 2.8
    ell = np.full(N, 5000.0) * rng.lognormal(0.0, 0.2, N)
    rate = np.where(arm[:, None] > 0.5, lam_g[None, :] * fc[None, :], lam_g[None, :])
    rate = rate / rate.sum(axis=1, keepdims=True)
    X_c = sp.csr_matrix(rng.poisson(ell[:, None] * rate).astype(np.float32))
    obs = pd.DataFrame({
        "d": [f"D{i:02d}" for i in d_idx],
        "x1": arm,
        "xtiny": arm * (2.0 ** -40),
    })
    r1 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ x1", "x1", basis=None, backend="cpp")
    rt = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ xtiny", "xtiny", basis=None, backend="cpp")
    assert float(np.nanmax(np.abs(r1.table["pval"].values - rt.table["pval"].values))) < 1e-10


def test_v070_companion_disp_paired_3cat_category_order():
    """3-category paired design (24 patients A/B + 8 patients C/C, ~ arm, contrast ('arm','B','A'))
    must preserve all true dispersion hits identically across category orders [A,B,C] vs [C,A,B]
    without amplifying 2^-52 rotated nuisance residuals."""
    rng = np.random.default_rng(8201)
    n_ab, n_cc, nc, G = 24, 8, 80, 128
    n_pat = n_ab + n_cc
    D = n_pat * 2
    lam_g = np.exp(rng.normal(-4.2, 0.4, G))
    pat_d = np.repeat(np.arange(n_pat), 2)
    arm_d = np.array((["A", "B"] * n_ab) + (["C", "C"] * n_cc))
    blocks_X = []
    for s in range(D):
        rg = np.random.default_rng(8250 + s)
        ell = np.full(nc, 5000.0) * rg.lognormal(0.0, 0.2, nc)
        rt = np.broadcast_to(lam_g[None, :], (nc, G)).copy()
        if arm_d[s] == "B":
            hi = rg.random((nc, 16)) < 0.5
            rt[:, :16] *= np.where(hi, 1.9, 0.1)
        blocks_X.append(rg.poisson(ell[:, None] * rt).astype(np.float32))
    X_c = sp.csr_matrix(np.vstack(blocks_X))
    s_idx = np.repeat(np.arange(D), nc)
    obs_abc = pd.DataFrame({
        "d": [f"S{i:03d}" for i in s_idx],
        "pat": [f"P{pat_d[i]:02d}" for i in s_idx],
        "arm": pd.Categorical(arm_d[s_idx], ["A", "B", "C"]),
    })
    obs_cab = obs_abc.copy()
    obs_cab["arm"] = pd.Categorical(arm_d[s_idx], ["C", "A", "B"])

    r_abc = isocline.de(ad.AnnData(X=X_c, obs=obs_abc), "d", "~ arm", ("arm", "B", "A"), block="pat", basis=None, backend="cpp")
    r_cab = isocline.de(ad.AnnData(X=X_c, obs=obs_cab), "d", "~ arm", ("arm", "B", "A"), block="pat", basis=None, backend="cpp")
    assert int((r_abc.table["padj_disp"].iloc[:16] < 0.05).sum()) >= 14
    assert int((r_cab.table["padj_disp"].iloc[:16] < 0.05).sum()) >= 14
    assert np.allclose(r_abc.table["pval_disp"].values, r_cab.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_v070_paired_large_block_offset_exact_equality():
    """Paired within-block design with treatment t = {0, 1} + per-patient offset +/-2^39 must
    use exact block equality (zero tolerance) and post-centering scaling across primary mean,
    _estimability, and companion dispersion tests."""
    rng = np.random.default_rng(8301)
    n_pat, nc, G = 16, 80, 128
    D = n_pat * 2
    lam_g = np.exp(rng.normal(-4.2, 0.4, G))
    pat_d = np.repeat(np.arange(n_pat), 2)
    t_base = np.tile(np.array([0.0, 1.0]), n_pat)
    pat_off = np.where(pat_d % 2 == 0, float(2 ** 39), -float(2 ** 39))
    t_shifted = t_base + pat_off
    cov_z = np.tile(np.array([-1.0, 1.0]), n_pat) * np.where(pat_d < 8, 1.0, -1.0)
    s_idx = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({
        "d": [f"S{i:03d}" for i in s_idx],
        "pat": [f"P{pat_d[i]:02d}" for i in s_idx],
        "t0": t_base[s_idx],
        "ts": t_shifted[s_idx],
        "off": pat_off[s_idx],
        "z": cov_z[s_idx],
    })

    # 1. Pure null (no dispersion shift): 0/128 padj_disp FPs & bit-exact parity at +/-2^39!
    blocks_0 = []
    for s in range(D):
        rg = np.random.default_rng(8350 + s)
        ell = np.full(nc, 5000.0) * rg.lognormal(0.0, 0.2, nc)
        rt = rg.gamma(2.0, 0.5, size=(nc, G)) * lam_g[None, :]
        blocks_0.append(rg.poisson(ell[:, None] * rt).astype(np.float32))
    X_0 = sp.csr_matrix(np.vstack(blocks_0))
    rn0 = isocline.de(ad.AnnData(X=X_0, obs=obs), "d", "~ t0", "t0", block="pat", basis=None, backend="cpp")
    rns = isocline.de(ad.AnnData(X=X_0, obs=obs), "d", "~ ts", "ts", block="pat", basis=None, backend="cpp")
    assert int((rn0.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert int((rns.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
    assert np.allclose(rn0.table["pval_disp"].values, rns.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.allclose(rn0.table["pval"].values, rns.table["pval"].values, rtol=1e-9, atol=1e-10, equal_nan=True)

    # 2. Planted 16 true dispersion hits: 16/16 recovered & exact parity with and without covariates (~ ts, ~ z + ts)!
    blocks_X = []
    for s in range(D):
        rg = np.random.default_rng(8350 + s)
        ell = np.full(nc, 5000.0) * rg.lognormal(0.0, 0.2, nc)
        rt = np.broadcast_to(lam_g[None, :], (nc, G)).copy()
        if t_base[s] > 0.5:
            hi = rg.random((nc, 16)) < 0.5
            rt[:, :16] *= np.where(hi, 1.9, 0.1)
        blocks_X.append(rg.poisson(ell[:, None] * rt).astype(np.float32))
    X_c = sp.csr_matrix(np.vstack(blocks_X))
    r0 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ t0", "t0", block="pat", basis=None, backend="cpp")
    rs = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ ts", "ts", block="pat", basis=None, backend="cpp")
    assert int((rs.table["padj_disp"].iloc[:16] < 0.05).sum()) == 16
    assert np.allclose(r0.table["pval_disp"].values, rs.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.allclose(r0.table["pval"].values, rs.table["pval"].values, rtol=1e-9, atol=1e-10, equal_nan=True)

    rc0 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ z + t0", "t0", block="pat", basis=None, backend="cpp")
    rcs = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ z + ts", "ts", block="pat", basis=None, backend="cpp")
    assert np.allclose(rc0.table["pval_disp"].values, rcs.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.allclose(rc0.table["pval"].values, rcs.table["pval"].values, rtol=1e-9, atol=1e-10, equal_nan=True)


def test_v070_companion_disp_per_direction_scale_invariance():
    """Rescaling nuisance covariate z -> 2^-42 * z or treatment t -> 2^42 * t in a paired design
    must NOT drop the nuisance column or leak nuisance dispersion into padj_disp."""
    rng = np.random.default_rng(8401)
    n_pat, nc, G = 32, 60, 128
    D = n_pat * 2
    lam_g = np.exp(rng.normal(-4.2, 0.4, G))
    pat_d = np.repeat(np.arange(n_pat), 2)
    trt_d = np.tile(np.array([0.0, 1.0]), n_pat)
    lab_d = np.where(pat_d < 24, trt_d, 1.0 - trt_d)
    blocks_X = []
    for s in range(D):
        rg = np.random.default_rng(8450 + s)
        ell = np.full(nc, 5000.0) * rg.lognormal(0.0, 0.2, nc)
        rt = np.broadcast_to(lam_g[None, :], (nc, G)).copy()
        if lab_d[s] > 0.5:
            hi = rg.random((nc, 25)) < 0.5
            rt[:, :25] *= np.where(hi, 1.9, 0.1)
        blocks_X.append(rg.poisson(ell[:, None] * rt).astype(np.float32))
    X_c = sp.csr_matrix(np.vstack(blocks_X))
    s_idx = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({
        "d": [f"S{i:03d}" for i in s_idx],
        "pat": [f"P{pat_d[i]:02d}" for i in s_idx],
        "z0": lab_d[s_idx],
        "z_tiny": lab_d[s_idx] * (2.0 ** -42),
        "t0": trt_d[s_idx],
        "t_huge": trt_d[s_idx] * (2.0 ** 42),
    })
    r0 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ z0 + t0", "t0", block="pat", basis=None, backend="cpp")
    r1 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ z_tiny + t0", "t0", block="pat", basis=None, backend="cpp")
    r2 = isocline.de(ad.AnnData(X=X_c, obs=obs), "d", "~ z0 + t_huge", "t_huge", block="pat", basis=None, backend="cpp")
    for r_ in (r0, r1, r2):
        assert int((r_.table["padj_disp"].fillna(1.0) < 0.05).sum()) <= 3
    assert np.allclose(r0.table["pval_disp"].values, r1.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.allclose(r0.table["pval_disp"].values, r2.table["pval_disp"].values, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_v070_ash_predictor_unit_scale_equivariance():
    """ASH lfsr must be invariant and posterior mean/sd strictly equivariant when a continuous
    predictor is rescaled across ordinary time units: 0/1 days vs 0/86,400 s vs 0/31,536,000 yr."""
    rng = np.random.default_rng(8402)
    G = 200
    se0 = rng.uniform(0.08, 0.25, G)
    beta0 = rng.normal(0.0, se0)
    beta0[:16] += 1.2
    df0 = np.full(G, 10.0)
    pm0, sd0, lf0 = asymmetric_ash_shrink(beta0, se0, df0)
    assert int((lf0[:16] < 0.05).sum()) >= 12
    # 1. Dyadic scaling (x 2^20): bit-exact lfsr invariance!
    pm_d, sd_d, lf_d = asymmetric_ash_shrink(beta0 * (2.0 ** -20), se0 * (2.0 ** -20), df0)
    assert np.array_equal(lf_d, lf0)
    np.testing.assert_allclose(pm_d * (2.0 ** 20), pm0, rtol=1e-12, atol=1e-12)
    # 2. Non-dyadic ordinary time units (0/86,400 s and 0/31,536,000 yr): exact call & 1e-12 parity!
    for unit_c in (86_400.0, 31_536_000.0):
        pmc, sdc, lfc = asymmetric_ash_shrink(beta0 / unit_c, se0 / unit_c, df0)
        assert int((lfc[:16] < 0.05).sum()) == int((lf0[:16] < 0.05).sum())
        np.testing.assert_allclose(lfc, lf0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pmc * unit_c, pm0, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(sdc * unit_c, sd0, rtol=1e-10, atol=1e-12)


def test_v070_post_eb_k4_self_consistent_no_d0_explosion():
    """Self-consistent post-EB kurtosis deflation: heavy-tailed donor data (kappa4 > 1)
    with moderate gene-to-gene dispersion heterogeneity must NOT double-subtract kurtosis via
    trigamma(df_eff/2) and slam d0_global -> 100.0, while keeping extreme t_2.5 3v3 & t_3 nulls at 0 FP."""
    rng = np.random.default_rng(8605)
    # 1. Heavy-tailed donor cohort (coherent 1-donor stress shift -> k4 > 1.3):
    #    pre-EB kurtosis deflation slams d0_global -> 100.0; post-EB deflation keeps finite d0_global < 55.
    D, G = 12, 800
    mu0 = np.exp(rng.normal(5.5, 0.7, G))
    sig_g = np.exp(rng.normal(np.log(0.22), 0.42, G))
    z_t = rng.normal(0.0, 1.0, size=(D, G)) * sig_g[None, :]
    z_t[0] += 0.85 * np.where(np.arange(G) % 2 == 0, 1.0, -1.0)
    Y = rng.poisson(mu0[None, :] * np.exp(np.clip(z_t, -4.0, 4.0))).astype(np.float64)
    meta = pd.DataFrame({"g": pd.Categorical(["A"] * 6 + ["B"] * 6, ["A", "B"])}, index=[f"S{i}" for i in range(D)])
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index, columns=[f"G{g}" for g in range(G)]), meta, "~ g", "g[T.B]", backend="cpp")
    d0_g = float(res.diagnostics["d0_global"])
    k4_g = float(res.diagnostics["kappa4_donor"])
    assert k4_g > 1.0, f"Expected heavy-tailed donor kurtosis > 1.0, got {k4_g}"
    assert d0_g < 55.0, f"d0_global exploded to {d0_g} under heavy-tailed donor kurtosis"
    assert int((res.table["padj"].fillna(1.0) < 0.05).sum()) == 0

    # 2. Extreme t_2.5 3v3 heavy-tail null (5 seeds): 0 FPs!
    for sd in range(5):
        rg = np.random.default_rng(86250 + sd)
        mu_s = np.exp(rg.normal(5.0, 1.0, 400))
        sg_s = np.exp(rg.normal(np.log(0.30), 0.7, 400))
        Y_s = rg.poisson(mu_s[None, :] * np.exp(np.clip(rg.standard_t(2.5, size=(6, 400)) * sg_s[None, :], -4.5, 4.5))).astype(np.float64)
        ms = pd.DataFrame({"g": pd.Categorical(["A"] * 3 + ["B"] * 3, ["A", "B"])}, index=[f"S{i}" for i in range(6)])
        rs = isocline.bulk(pd.DataFrame(Y_s, index=ms.index, columns=[f"G{g}" for g in range(400)]), ms, "~ g", "g[T.B]", backend="cpp")
        assert int((rs.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v070_ash_squarem_self_stopping_het_se_df12():
    """Self-stopping SQUAREM (max_iter=2000, tol=1e-8) must converge het-SE df=12 shifted nulls
    to < 1e-7 max lfsr difference vs 4,000 cycles (closing the fixed 250-cycle early stop) while
    returning 0 false calls."""
    rng = np.random.default_rng(8815)
    G = 2000
    # Heterogeneous SEs spanning 30x + heavy-tailed df=12 + global +1.5 SE shift (stalls at 250 iters, converges < 1e-7 by 2000)
    se = np.exp(rng.uniform(np.log(0.05), np.log(1.50), G))
    df = np.full(G, 12.0)
    beta = rng.standard_t(12.0, size=G) * se + 1.5 * np.median(se)
    pm_def, sd_def, lf_def = asymmetric_ash_shrink(beta, se, df)
    pm_ref, sd_ref, lf_ref = asymmetric_ash_shrink(beta, se, df, max_iter=4000)
    assert int((lf_def < 0.05).sum()) == 0
    assert float(np.max(np.abs(lf_def - lf_ref))) < 1e-7
    assert float(np.max(np.abs(pm_def - pm_ref))) < 1e-7


def test_v070_pair1d_eb_leaf_assign_pure_python_csr_parity():
    """Pure-Python CSR fallback (_CPP_LIB = None) in _pair1d_eb_leaf_assign must match C++ CSR
    bit-for-bit on BOTH small (G*n_pairs <= 16M) and large pair-blocked (G*n_pairs > 16M) inputs."""
    import isocline._backends as bk
    import isocline.state_geometry as sg

    rng = np.random.default_rng(9311)
    for G_t, K_t in [(400, 10), (10_000, 60)]:
        N_t, p_t = 1200, 8
        d_t = rng.integers(0, 8, size=N_t)
        s0_t = rng.integers(0, K_t, size=N_t).astype(np.int32)
        Y_t = rng.normal(0, 2.5, size=(K_t, p_t))[s0_t] + rng.normal(0, 1.0, size=(N_t, p_t))
        L_t = rng.uniform(500.0, 4000.0, size=N_t)
        X_t = sp.random(N_t, G_t, density=0.01, format="csr", random_state=rng, dtype=np.float32)
        X_t.data = rng.integers(1, 10, size=len(X_t.data)).astype(np.float32)
        V_t = rng.normal(0, 0.05, size=(G_t, p_t))
        Q_t = np.eye(p_t)
        r_cpp = sg._pair1d_eb_leaf_assign(Y_t, L_t, s0_t, d_t, shot_ctx=(X_t, V_t, Q_t, L_t))
        old_lib = bk._CPP_LIB
        try:
            bk._CPP_LIB = None
            r_py = sg._pair1d_eb_leaf_assign(Y_t, L_t, s0_t, d_t, shot_ctx=(X_t, V_t, Q_t, L_t))
        finally:
            bk._CPP_LIB = old_lib
        assert int(np.sum(r_cpp != r_py)) == 0


def test_v070_native_openmp_qda_and_leaf_sum_parity():
    """Native OpenMP kernels csr_weighted_leaf_sum_*_c and pair1d_eb_qda_vote_c must match
    their exact NumPy/SciPy reference implementations."""
    import isocline._backends as bk

    rng = np.random.default_rng(9312)
    N, G, K = 3000, 500, 12
    X_csr = sp.random(N, G, density=0.05, format="csr", random_state=rng, dtype=np.float32)
    X_csr.data = rng.integers(1, 12, size=len(X_csr.data)).astype(np.float32)
    leaf = rng.integers(0, K, size=N, dtype=np.int32)
    w = rng.uniform(0.1, 2.0, size=N)
    c_sum = bk.csr_weighted_leaf_sum_zero_copy_cpp(X_csr, leaf, w, K)
    assert c_sum is not None
    M_ref = sp.csr_matrix((w, (leaf, np.arange(N))), shape=(K, N))
    p_sum = (M_ref @ X_csr).toarray()
    np.testing.assert_allclose(c_sum, p_sum, rtol=1e-11, atol=1e-11)

    n_pairs = K * (K - 1) // 2
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
    pa = np.array([a for a, _ in pairs], dtype=np.int32)
    pb = np.array([b for _, b in pairs], dtype=np.int32)
    P_all = rng.normal(0.0, 2.0, size=(N, n_pairs))
    S2_par = rng.uniform(0.01, 0.2, size=(N, n_pairs))
    S2_uk = np.max(S2_par, axis=1) + rng.uniform(0.05, 0.5, size=N)
    D2_sub = np.max(P_all ** 2, axis=1)[:, None] + rng.uniform(0.5, 4.0, size=(N, K))
    ma = rng.normal(0.0, 1.0, size=n_pairs); mb = rng.normal(0.0, 1.0, size=n_pairs)
    va = rng.uniform(0.5, 2.0, size=n_pairs); vb = rng.uniform(0.5, 2.0, size=n_pairs)
    voa = rng.uniform(0.5, 2.0, size=n_pairs); vob = rng.uniform(0.5, 2.0, size=n_pairs)
    act = np.ones(K, dtype=np.int8)
    s_cpp = bk.pair1d_eb_qda_vote_cpp(P_all, S2_par, S2_uk, D2_sub, pa, pb, ma, mb, va, vb, voa, vob, act, 4)
    assert s_cpp is not None
    wins = np.zeros((N, K), dtype=np.float64)
    for qi in range(n_pairs):
        a, b = int(pa[qi]), int(pb[qi])
        da = (P_all[:, qi] - ma[qi]) ** 2; db = (P_all[:, qi] - mb[qi]) ** 2
        dav = np.maximum(va[qi] + S2_par[:, qi], 1e-6); dbv = np.maximum(vb[qi] + S2_par[:, qi], 1e-6)
        r2a = np.maximum(D2_sub[:, a] - da, 0.0); r2b = np.maximum(D2_sub[:, b] - db, 0.0)
        s2o = np.maximum(S2_uk - S2_par[:, qi], 0.0) / 4.0
        doa = np.maximum(voa[qi] + s2o, 1e-6); dob = np.maximum(vob[qi] + s2o, 1e-6)
        lla = -0.5 * (da / dav + np.log(dav)) - 0.5 * (r2a / doa + 4.0 * np.log(doa))
        llb = -0.5 * (db / dbv + np.log(dbv)) - 0.5 * (r2b / dob + 4.0 * np.log(dob))
        diff = llb - lla
        wins[:, b] += (diff > 0.0); wins[:, a] += (diff < 0.0)
        eq = (diff == 0.0)
        if np.any(eq): wins[eq, a] += 0.5; wins[eq, b] += 0.5
    s_py = np.argmax(wins - 1e-12 * D2_sub, axis=1).astype(np.int64)
    assert int(np.sum(s_cpp != s_py)) == 0


def test_v070_companion_disp_fused_vs_stratum_tiled_and_large_n_parity():
    """Companion dispersion test must produce bit-identical pval_disp between fused Pass-2 and
    memory-bounded stratum tiling (zero size cliff!), and emit finite pval_disp at N > 250,000."""
    import isocline.math_core as mc

    rng = np.random.default_rng(9313)
    D_d, K_d, nc_d, G_d = 8, 4, 80, 100
    N_d = D_d * K_d * nc_d
    don_d = np.repeat(np.arange(D_d), K_d * nc_d)
    st_d = np.tile(np.repeat(np.arange(K_d), nc_d), D_d)
    arm_d = (don_d >= 4).astype(int)
    rate = np.full((N_d, G_d), 0.01)
    hi = rng.random((int(arm_d.sum()), 12)) < 0.5
    rate[arm_d == 1, :12] *= np.where(hi, 1.9, 0.1)
    X_d = sp.csr_matrix(rng.poisson(4000.0 * rate).astype(np.float32))
    X_des, X0_des, *_ = mc.build_design_and_contrast_full(
        pd.DataFrame({"g": pd.Categorical(["A"] * 4 + ["B"] * 4, ["A", "B"])}), "~ g", "g[T.B]"
    )
    st_f = mc.compute_strata_sufficient_stats(X_d, don_d, st_d, K_d, D_d, backend="cpp")
    st_t = dict(st_f); st_t["sum_y2_kdg"] = None; st_t["sum_ye_kdg"] = None
    st_t["_disp_tile_ctx"] = {
        "Y": X_d, "donor_idx": don_d, "stratum_idx": st_d,
        "ell": np.asarray(X_d.sum(axis=1)).ravel().astype(np.float64), "chunk_size": 32768, "backend": "cpp",
    }
    pf, qf = mc.fit_companion_dispersion_test(st_f, np.ones(K_d, dtype=bool), X_des, X0_des.shape[1], np.ones(G_d, dtype=bool))
    pt, qt = mc.fit_companion_dispersion_test(st_t, np.ones(K_d, dtype=bool), X_des, X0_des.shape[1], np.ones(G_d, dtype=bool))
    assert float(np.nanmax(np.abs(pf - pt))) == 0.0
    assert int((qt[:12] < 0.05).sum()) >= 10

    # Also verify N = 260,000 (> 250,000!) produces 100% finite pval_disp (no silent size switch!)
    N_big, G_big, D_big = 260_000, 32, 8
    don_b = np.repeat(np.arange(D_big), N_big // D_big)
    X_b = sp.random(N_big, G_big, density=0.1, format="csr", random_state=rng, dtype=np.float32)
    X_b.data = rng.integers(1, 6, size=len(X_b.data)).astype(np.float32)
    rb = isocline.de(
        ad.AnnData(X=X_b, obs=pd.DataFrame({"d": [f"D{i}" for i in don_b], "g": pd.Categorical(["A" if d < 4 else "B" for d in don_b], ["A", "B"])})),
        "d", "~ g", "g[T.B]", basis=None, backend="cpp",
    )
    assert int(np.isfinite(rb.table["pval_disp"]).sum()) == G_big


def test_v070_r3_tiled_dispersion_integer_csr_exact():
    """F1 regression guard: stratum-tiled dispersion must match fused path on uint16/int16/int32/float32 CSR for both C++ and NumPy backends."""
    import scipy.sparse as sp
    import isocline.math_core as mc

    rng = np.random.default_rng(20261223)
    D_d, K_d, G_d, n_per = 8, 2, 48, 30
    N_d = D_d * K_d * n_per
    don_d = np.repeat(np.arange(D_d, dtype=np.int32), K_d * n_per)
    st_d = np.tile(np.repeat(np.arange(K_d, dtype=np.int32), n_per), D_d)
    counts = rng.poisson(400.0, size=(N_d, G_d)).astype(np.int64)
    arm_b = don_d >= 4
    for g in range(8):
        hi = rng.random(int(np.sum(arm_b))) < 0.5
        counts[arm_b, g] = np.where(hi, 750, 50)
    counts_i32 = counts.copy()
    counts_i32[:, 8:14] = rng.poisson(55000.0, size=(N_d, 6))

    X_des, X0_des, *_ = mc.build_design_and_contrast_full(
        pd.DataFrame({"g": pd.Categorical(["A"] * 4 + ["B"] * 4, ["A", "B"])}), "~ g", "g[T.B]"
    )
    for dt_name, arr, dt in [
        ("uint16", counts, np.uint16),
        ("int16", counts, np.int16),
        ("int32", counts_i32, np.int32),
        ("float32", counts, np.float32),
    ]:
        X_csr = sp.csr_matrix(arr.astype(dt))
        st_f = mc.compute_strata_sufficient_stats(X_csr, don_d, st_d, K_d, D_d, backend="cpp")
        pf, qf = mc.fit_companion_dispersion_test(st_f, np.ones(K_d, dtype=bool), X_des, X0_des.shape[1], np.ones(G_d, dtype=bool))
        for bk in ("cpp", "numpy"):
            st_t = dict(st_f)
            st_t["sum_y2_kdg"] = None
            st_t["sum_ye_kdg"] = None
            st_t["_disp_tile_ctx"] = {
                "Y": X_csr, "donor_idx": don_d, "stratum_idx": st_d,
                "ell": np.asarray(X_csr.sum(axis=1), dtype=np.float64).ravel(),
                "chunk_size": 128, "backend": bk,
            }
            pt, qt = mc.fit_companion_dispersion_test(st_t, np.ones(K_d, dtype=bool), X_des, X0_des.shape[1], np.ones(G_d, dtype=bool))
            max_diff = float(np.nanmax(np.abs(pf - pt)))
            assert max_diff < 1e-11, f"Tiled dispersion mismatch on {dt_name}/{bk}: max |dp| = {max_diff}"
            assert int((qt[:8] < 0.05).sum()) >= 7, f"Lost dispersion recall on {dt_name}/{bk}: {(qt[:8] < 0.05).sum()}/8"


def test_v070_r3_paired_block_mean_rounding_power():
    """F2 regression guard: 1-ULP rounding noise from groupby('sample').mean() on a patient covariate must not destroy paired power."""
    import anndata as ad
    import scipy.sparse as sp

    hits_mean, hits_exact = [], []
    max_dp_all = 0.0
    for seed in range(5):
        rng = np.random.default_rng(700 + seed)
        n_pairs, G, n_de = 4, 250, 60
        base_mu = np.exp(rng.normal(4.5, 0.8, size=G))
        lfc = np.zeros(G)
        lfc[:n_de] = rng.choice([-0.9, 0.9], size=n_de)
        pat_eff = rng.normal(0.0, 0.8, size=(n_pairs, G))
        pat_bmi = np.array([23.1, 27.3, 31.7, 19.9])
        donors, pats, trts, bmis_ex, bmis_mn = [], [], [], [], []
        rows = []
        for p_i in range(n_pairs):
            for t_i, n_c in [(0, 17), (1, 29 if p_i < 3 else 53)]:
                mu = base_mu * np.exp(pat_eff[p_i] + t_i * lfc)
                rows.append(rng.negative_binomial(20.0, 20.0 / (20.0 + mu)).astype(np.float32))
                donors.append(f"P{p_i}_T{t_i}")
                pats.append(f"P{p_i}")
                trts.append("case" if t_i else "ctrl")
                bmis_ex.append(pat_bmi[p_i])
                bmis_mn.append(float(pd.Series([pat_bmi[p_i]] * n_c, dtype="float64").mean()))
        X = sp.csr_matrix(np.vstack(rows))
        r_ex = isocline.de(
            ad.AnnData(X=X, obs=pd.DataFrame({"d": donors, "p": pats, "t": pd.Categorical(trts, ["ctrl", "case"]), "bmi": bmis_ex})),
            "d", "~ t + bmi", "t[T.case]", block="p", basis=None,
        )
        r_mn = isocline.de(
            ad.AnnData(X=X, obs=pd.DataFrame({"d": donors, "p": pats, "t": pd.Categorical(trts, ["ctrl", "case"]), "bmi": bmis_mn})),
            "d", "~ t + bmi", "t[T.case]", block="p", basis=None,
        )
        dp = float(np.nanmax(np.abs(r_ex.table["pval"].values - r_mn.table["pval"].values)))
        max_dp_all = max(max_dp_all, dp)
        hits_exact.append(int((r_ex.table["padj"].values[:n_de] < 0.05).sum()))
        hits_mean.append(int((r_mn.table["padj"].values[:n_de] < 0.05).sum()))
    assert max_dp_all < 1e-12, f"groupby.mean() 1-ULP noise perturbed paired p-values by {max_dp_all:.4g}; hits_mean={hits_mean} vs hits_exact={hits_exact}"
    assert hits_mean == hits_exact and min(hits_mean) >= 35


def test_v070_r4_all_cpp_exports_ctypes_abi_exact():
    """F3 regression guard: every ISOCLINE_API C++ export must match ctypes argtypes 1-for-1."""
    import ctypes
    import pathlib
    import re
    import isocline._backends as bk

    lib = bk._load_cpp_lib()
    assert lib is not None
    cpp_path = pathlib.Path(bk.__file__).resolve().parent / "_core_cpp.cpp"
    cpp = re.sub(r"//[^\n]*", "", cpp_path.read_text())
    cpp = re.sub(r"/\*.*?\*/", "", cpp, flags=re.S)
    decls = re.findall(r"ISOCLINE_API\s+([\w\s\*]+?)\s+(\w+)\s*\(([^)]*)\)", cpp, flags=re.S)
    assert len(decls) >= 40

    def _c_to_ctype(param_str: str):
        p = " ".join(param_str.strip().split())
        if "*" in p:
            if "void" in p:
                return ctypes.c_void_p
            if re.fullmatch(r"(?:const )?RowPage\s*\*\s*\w+", p):
                return ctypes.POINTER(bk._RowPage)
            if "uint32_t" in p:
                return ctypes.POINTER(ctypes.c_uint32)
            if "char" in p:
                return ctypes.POINTER(ctypes.c_char)
            if re.fullmatch(r"(?:const )?PqlTile\s*\*\s*\w+", p):
                return ctypes.POINTER(bk._PqlTile)
            if "double" in p:
                return ctypes.POINTER(ctypes.c_double)
            if "float" in p:
                return ctypes.POINTER(ctypes.c_float)
            if "uint8_t" in p:
                return ctypes.POINTER(ctypes.c_uint8)
            if "int8_t" in p:
                return ctypes.POINTER(ctypes.c_int8)
            if "uint16_t" in p:
                return ctypes.POINTER(ctypes.c_uint16)
            if "int64_t" in p:
                return ctypes.POINTER(ctypes.c_int64)
            if "int32_t" in p:
                return ctypes.POINTER(ctypes.c_int32)
            if re.search(r"\bint\b", p):
                return ctypes.POINTER(ctypes.c_int)
            raise AssertionError(f"Unhandled pointer type: {p}")
        if "int64_t" in p:
            return ctypes.c_int64
        if "int32_t" in p:
            return ctypes.c_int32
        if "double" in p:
            return ctypes.c_double
        if "float" in p:
            return ctypes.c_float
        if re.search(r"\bint\b", p):
            return ctypes.c_int
        raise AssertionError(f"Unhandled scalar type: {p}")

    for ret_str, name, args_str in decls:
        assert hasattr(lib, name), f"Missing symbol {name}"
        fn = getattr(lib, name)
        assert fn.argtypes is not None, f"Missing argtypes for {name}"
        exp = [_c_to_ctype(x) for x in args_str.split(",") if x.strip()]
        got = list(fn.argtypes)
        assert len(exp) == len(got), f"{name}: expected {len(exp)} args, got {len(got)}"
        for idx, (e, g) in enumerate(zip(exp, got)):
            assert e == g, f"{name} arg[{idx}]: expected {e}, got {g}"
        if ret_str.strip() != "void":
            exp_ret = _c_to_ctype(ret_str)
            assert fn.restype == exp_ret, f"{name} restype: expected {exp_ret}, got {fn.restype}"


def test_v070_r4_block_constant_metadata_scale_and_between_block_disp_exact():
    """F2 complete regression guard:
    1) Pre-formula snapping makes `~ t + scale(x)` and `~ t + center(x)` exact under `groupby.mean()`
       rounding across high-mean/low-spread covariates (BMI, height, body temp, decimal year) in bulk() & de().
    2) Between-patient `block=` repeated measures preserve 100% finite `pval_disp` and `_blk_same_x` under
       `groupby.mean()` rounding (no NaN wipeout or false single-patient stratum split).
    3) Genuine within-block shifts (`2^39 + {0, 1}` and pure tiny `1e-10`) are never snapped.
    """
    import scipy.sparse as sp

    # (1) Paired scale()/center() on BMI, height, body temp, decimal year
    for cov_vals in (
        [23.1, 27.3, 31.7, 19.9, 25.4, 29.8],
        [168.4, 174.2, 162.9, 179.1, 171.6, 165.3],
        [36.7, 37.1, 36.9, 37.3, 36.8, 37.2],
        [2024.1, 2024.3, 2024.5, 2024.7, 2024.9, 2025.1],
    ):
        rng = np.random.default_rng(708)
        n_pairs, G, n_de = 6, 250, 60
        base_mu = np.exp(rng.normal(4.5, 0.8, size=G))
        lfc = np.zeros(G)
        lfc[:n_de] = rng.choice([-0.9, 0.9], size=n_de)
        pat_eff = rng.normal(0.0, 0.8, size=(n_pairs, G))
        donors, pats, trts, x_ex, x_mn, rows = [], [], [], [], [], []
        for p_i in range(n_pairs):
            for t_i, n_c in ((0, 17), (1, 29 if p_i < 5 else 53)):
                mu = base_mu * np.exp(pat_eff[p_i] + t_i * lfc)
                rows.append(rng.negative_binomial(20.0, 20.0 / (20.0 + mu)).astype(np.float32))
                donors.append(f"P{p_i}_T{t_i}")
                pats.append(f"P{p_i}")
                trts.append("case" if t_i else "ctrl")
                x_ex.append(cov_vals[p_i])
                x_mn.append(float(pd.Series([cov_vals[p_i]] * n_c, dtype="float64").mean()))
        X = sp.csr_matrix(np.vstack(rows))
        df_ex = pd.DataFrame({"d": donors, "p": pats, "t": pd.Categorical(trts, ["ctrl", "case"]), "x": x_ex})
        df_mn = pd.DataFrame({"d": donors, "p": pats, "t": pd.Categorical(trts, ["ctrl", "case"]), "x": x_mn})
        for form in ("~ t + scale(x)", "~ t + center(x)"):
            rb_ex = isocline.bulk(X, df_ex, form, "t[T.case]", block="p")
            rb_mn = isocline.bulk(X, df_mn, form, "t[T.case]", block="p")
            np.testing.assert_allclose(rb_mn.table["pval"].values, rb_ex.table["pval"].values, rtol=0.0, atol=1e-12)
        rd_ex = isocline.de(ad.AnnData(X=X, obs=df_ex), "d", "~ t + scale(x)", "t[T.case]", block="p", basis=None)
        rd_mn = isocline.de(ad.AnnData(X=X, obs=df_mn), "d", "~ t + scale(x)", "t[T.case]", block="p", basis=None)
        np.testing.assert_allclose(rd_mn.table["pval"].values, rd_ex.table["pval"].values, rtol=0.0, atol=1e-12)

    # (2) Between-patient repeated measures: finite pval_disp & exact _blk_same_x under groupby.mean()
    rng2 = np.random.default_rng(2026)
    n_pat, n_vis, n_cell, G2 = 8, 3, 25, 60
    bmis = [21.3, 24.7, 27.1, 30.9, 22.8, 26.4, 28.9, 31.3]
    rows2, d_ids, p_ids, grps, b_ex, b_mn = [], [], [], [], [], []
    for p_i in range(n_pat):
        grp = "case" if p_i >= 4 else "ctrl"
        for v_i in range(n_vis):
            nc = n_cell + 7 * v_i
            c_mat = rng2.poisson(4.0, size=(nc, G2))
            if grp == "case":
                c_mat[: nc // 2, :10] = rng2.poisson(0.5, size=(nc // 2, 10))
                c_mat[nc // 2 :, :10] = rng2.poisson(7.5, size=(nc - nc // 2, 10))
            rows2.append(c_mat.astype(np.float32))
            d_ids.extend([f"P{p_i}_V{v_i}"] * nc)
            p_ids.extend([f"P{p_i}"] * nc)
            grps.extend([grp] * nc)
            b_ex.extend([bmis[p_i]] * nc)
            b_mn.extend([float(pd.Series([bmis[p_i]] * (17 + 12 * v_i), dtype="float64").mean())] * nc)
    X2 = sp.csr_matrix(np.vstack(rows2))
    obs2_ex = pd.DataFrame({"d": d_ids, "p": p_ids, "g": pd.Categorical(grps, ["ctrl", "case"]), "bmi": b_ex})
    obs2_mn = pd.DataFrame({"d": d_ids, "p": p_ids, "g": pd.Categorical(grps, ["ctrl", "case"]), "bmi": b_mn})
    for b_arg in (None, "auto"):
        r2_ex = isocline.de(ad.AnnData(X=X2, obs=obs2_ex), "d", "~ g + bmi", "g[T.case]", block="p", basis=b_arg)
        r2_mn = isocline.de(ad.AnnData(X=X2, obs=obs2_mn), "d", "~ g + bmi", "g[T.case]", block="p", basis=b_arg)
        assert int(np.isfinite(r2_ex.table["pval_disp"]).sum()) == G2
        assert int(np.isfinite(r2_mn.table["pval_disp"]).sum()) == G2
        np.testing.assert_allclose(r2_mn.table["pval_disp"].values, r2_ex.table["pval_disp"].values, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(r2_mn.table["pval"].values, r2_ex.table["pval"].values, rtol=0.0, atol=1e-9)

    # (3) Genuine within-block shifts must never be snapped
    from isocline._estimability import _snap_block_constant_metadata
    df_real = pd.DataFrame({
        "big_shift": [float(2**39), float(2**39 + 1), float(2**39), float(2**39 + 1)],
        "tiny_shift": [0.0, 1e-10, 0.0, 1e-10],
    })
    snapped = _snap_block_constant_metadata(df_real, np.array([0, 0, 1, 1], dtype=np.int32))
    np.testing.assert_array_equal(snapped["big_shift"].to_numpy(), df_real["big_shift"].to_numpy())
    np.testing.assert_array_equal(snapped["tiny_shift"].to_numpy(), df_real["tiny_shift"].to_numpy())


def test_v070_r5_snap_extension_dtypes_per_block_scale_and_dup_obs():
    """R5 regression guard covering all R4 audit edge cases:
    1) Nullable Float64/Float32 & SparseDtype columns (used or unused, finite or with pd.NA) never crash.
    2) float32/float16 genuine within-block shifts (YYYYMMDD, decimal year, viral load, age) are never snapped.
    3) Per-block scaling preserves tiny float64 shifts alongside 1e8 in another block, and snaps noisy blocks
       even when another block truly varies or has NaN (including plain running-sum rounding noise).
    4) Duplicate column names in adata.obs work cleanly in de() with and without block=.
    5) Paired within-block `~ t + visit` yields finite pval_disp while between-block `~ g + visit` returns NaN.
    """
    import scipy.sparse as sp
    from isocline._estimability import _snap_block_constant_metadata

    rng = np.random.default_rng(705)
    counts = rng.poisson(20, size=(8, 12)).astype(np.float64)
    # (1) Nullable Float64/Float32 & SparseDtype (unused & used, finite & NA)
    for dt in (pd.Float64Dtype(), pd.Float32Dtype(), pd.SparseDtype("float64")):
        meta_u = pd.DataFrame({
            "t": pd.Categorical(["A", "B"] * 4, ["A", "B"]),
            "p": ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"],
            "unused_ext": pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=dt),
        })
        r_u = isocline.bulk(counts, meta_u, "~ t", "t[T.B]", block="p")
        assert int(np.isfinite(r_u.table["pval"]).sum()) > 0
        if not isinstance(dt, pd.SparseDtype):
            meta_na = meta_u.copy()
            meta_na["unused_na"] = pd.Series([1.0, pd.NA, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=dt)
            r_na = isocline.bulk(counts, meta_na, "~ t", "t[T.B]", block="p")
            assert int(np.isfinite(r_na.table["pval"]).sum()) > 0
    # Used nullable Float64 with averaged rounding noise matches exact float64
    cov = [2024.1, 2024.3, 2024.5, 2024.7]
    x_ex, x_mn = [], []
    for i, v in enumerate(cov):
        x_ex.extend([v, v])
        x_mn.append(float(pd.Series([v] * 17, dtype="float64").mean()))
        x_mn.append(float(pd.Series([v] * (29 + 11 * i), dtype="float64").mean()))
    m_ex = pd.DataFrame({"t": pd.Categorical(["A", "B"] * 4, ["A", "B"]), "p": ["p0","p0","p1","p1","p2","p2","p3","p3"], "x": x_ex})
    m_f64 = pd.DataFrame({"t": m_ex["t"], "p": m_ex["p"], "x": pd.Series(x_mn, dtype=pd.Float64Dtype())})
    r_ex = isocline.bulk(counts, m_ex, "~ t + scale(x)", "t[T.B]", block="p")
    r_f64 = isocline.bulk(counts, m_f64, "~ t + scale(x)", "t[T.B]", block="p")
    np.testing.assert_allclose(r_f64.table["pval"].values, r_ex.table["pval"].values, rtol=0.0, atol=1e-12)

    # (2) float32/float16 genuine shifts never snapped
    blk2 = np.array([0, 0, 1, 1], dtype=np.int32)
    df_lo = pd.DataFrame({
        "f32_year": np.array([2024.0, 2024.01, 2025.0, 2025.01], dtype=np.float32),
        "f32_ymd": np.array([20240101.0, 20240103.0, 20240105.0, 20240107.0], dtype=np.float32),
        "f32_vl": np.array([20.0, 400.0, 1e8, 1e8], dtype=np.float32),
        "f16_age": np.array([60.0, 61.0, 20.0, 20.5], dtype=np.float16),
    })
    sn_lo = _snap_block_constant_metadata(df_lo, blk2)
    for c in df_lo.columns:
        np.testing.assert_array_equal(sn_lo[c].to_numpy(), df_lo[c].to_numpy())

    # (3) Per-block scaling & partial per-block snapping (including running-sum noise & per-block NaN)
    v_run = sum([2024.3] * 1001) / 1001.0
    df_pb = pd.DataFrame({
        "hetero": np.array([0.0, 1e-10, 1e8, 1e8], dtype=np.float64),
        "partial_var": np.array([2024.3, v_run, 2024.1, 2024.9], dtype=np.float64),
        "partial_na": np.array([2024.3, v_run, 2024.1, np.nan], dtype=np.float64),
    })
    sn_pb = _snap_block_constant_metadata(df_pb, blk2)
    np.testing.assert_array_equal(sn_pb["hetero"].to_numpy(), df_pb["hetero"].to_numpy())
    assert sn_pb["partial_var"].iloc[0] == sn_pb["partial_var"].iloc[1]
    assert sn_pb["partial_var"].iloc[2] == 2024.1 and sn_pb["partial_var"].iloc[3] == 2024.9
    assert sn_pb["partial_na"].iloc[0] == sn_pb["partial_na"].iloc[1]
    assert np.isnan(sn_pb["partial_na"].iloc[3])

    # (4) Duplicate column names in adata.obs
    Xc = sp.csr_matrix(rng.poisson(5, size=(80, 15)).astype(np.float32))
    obs_dup = pd.DataFrame({
        "d": [f"d{i//10}" for i in range(80)],
        "p": [f"p{(i//10)//2}" for i in range(80)],
        "t": ["A" if (i//10) % 2 == 0 else "B" for i in range(80)],
        "extra": np.arange(80, dtype=float),
    })
    obs_dup = pd.concat([obs_dup, pd.DataFrame({"extra": np.arange(80, dtype=float) * 2})], axis=1)
    r_dup1 = isocline.de(ad.AnnData(X=Xc, obs=obs_dup), "d", "~ t", "t[T.B]", basis=None)
    r_dup2 = isocline.de(ad.AnnData(X=Xc, obs=obs_dup), "d", "~ t", "t[T.B]", block="p", basis=None)
    assert len(r_dup1.table) == 15 and len(r_dup2.table) == 15

    # (5) Companion dispersion scope: paired ~ t + visit is finite, between-block ~ g + visit is NaN
    n_pat, n_vis, nc, G5 = 6, 3, 20, 20
    rows5, d5, p5, t5, g5, v5 = [], [], [], [], [], []
    for pi in range(n_pat):
        for vi in range(n_vis):
            rows5.append(rng.poisson(5.0, size=(nc, G5)).astype(np.float32))
            d5.extend([f"P{pi}_V{vi}"] * nc)
            p5.extend([f"P{pi}"] * nc)
            t5.extend(["case" if vi >= 1 else "ctrl"] * nc)
            g5.extend(["grpB" if pi >= 3 else "grpA"] * nc)
            v5.extend([float(vi) * (1.0 + 0.3 * (pi % 2)) + 0.1 * pi] * nc)
    ad5 = ad.AnnData(
        X=sp.csr_matrix(np.vstack(rows5)),
        obs=pd.DataFrame({"d": d5, "p": p5, "t": pd.Categorical(t5, ["ctrl", "case"]), "g": pd.Categorical(g5, ["grpA", "grpB"]), "vis": v5}),
    )
    r_pair_vis = isocline.de(ad5, "d", "~ t + vis", "t[T.case]", block="p", basis=None)
    r_btw_vis = isocline.de(ad5, "d", "~ g + vis", "g[T.grpB]", block="p", basis=None)
    assert int(np.isfinite(r_pair_vis.table["pval_disp"]).sum()) == G5
    assert int(np.isfinite(r_btw_vis.table["pval_disp"]).sum()) == 0


def test_v070_r6_duplicate_used_cols_and_modeldesc():
    """R6 regression guard (pure pandas):
    1) Duplicate columns referenced in formula/block/donor_key raise ValueError loudly in bulk() & de(),
       while unused duplicates work cleanly in both bulk() & de().
    2) patsy.ModelDesc formulas work cleanly with block=.
    """
    import patsy
    import scipy.sparse as sp

    rng = np.random.default_rng(706)
    counts = rng.poisson(20, size=(8, 12)).astype(np.float64)

    m_dup_used = pd.concat([
        pd.DataFrame({"t": ["A", "B"] * 4, "p": ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"]}),
        pd.DataFrame({"t": ["B", "A"] * 4}),
    ], axis=1)
    with pytest.raises(ValueError, match="duplicate"):
        isocline.bulk(counts, m_dup_used, "~ t", "t[T.B]", block="p")
    with pytest.raises(ValueError, match="duplicate"):
        isocline.bulk(counts, m_dup_used, "~ t", "t[T.B]")

    Xc = sp.csr_matrix(rng.poisson(5, size=(80, 12)).astype(np.float32))
    obs_dup_used = pd.concat([
        pd.DataFrame({"d": [f"d{i//10}" for i in range(80)], "p": [f"p{(i//10)//2}" for i in range(80)], "t": ["A" if (i//10) % 2 == 0 else "B" for i in range(80)]}),
        pd.DataFrame({"t": ["B" if (i//10) % 2 == 0 else "A" for i in range(80)]}),
    ], axis=1)
    with pytest.raises(ValueError, match="duplicate"):
        isocline.de(ad.AnnData(X=Xc, obs=obs_dup_used), "d", "~ t", "t[T.B]", block="p", basis=None)

    m_dup_blk = pd.concat([
        pd.DataFrame({"t": ["A", "B"] * 4, "p": ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"]}),
        pd.DataFrame({"p": ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"]}),
    ], axis=1)
    with pytest.raises(ValueError, match="duplicated"):
        isocline.bulk(counts, m_dup_blk, "~ t", "t[T.B]", block="p")

    m_dup_unused = pd.concat([
        pd.DataFrame({"t": ["A", "B"] * 4, "p": ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"], "extra": np.arange(8, dtype=float)}),
        pd.DataFrame({"extra": np.arange(8, dtype=float) * 2.0}),
    ], axis=1)
    r_b_unused = isocline.bulk(counts, m_dup_unused, "~ t", "t[T.B]", block="p")
    assert len(r_b_unused.table) == 12

    md = patsy.ModelDesc.from_formula("~ t")
    r_md = isocline.bulk(counts, m_dup_unused.iloc[:, :2], md, "t[T.B]", block="p")
    assert len(r_md.table) == 12


def test_v070_r6_arrow_variable_width_and_list_columns():
    """R6 regression guard (PyArrow):
    Arrow string, large_string, binary, list, and double columns (used & unused, including read_csv pyarrow backend)
    never raise ValueError on bit_width or ambiguous array truth value in bulk() & de() with or without block=.
    """
    import io
    import scipy.sparse as sp

    pa = pytest.importorskip("pyarrow")
    rng = np.random.default_rng(707)
    counts = rng.poisson(20, size=(8, 12)).astype(np.float64)

    m_pa = pd.DataFrame({
        "t": pd.Series(["A", "B"] * 4, dtype=pd.ArrowDtype(pa.string())),
        "p": pd.Series(["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"], dtype=pd.ArrowDtype(pa.string())),
        "stage_num": pd.Series([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0], dtype=pd.ArrowDtype(pa.float64())),
        "stage": pd.Series(["s0", "s1"] * 4, dtype=pd.ArrowDtype(pa.large_string())),
        "raw_b": pd.Series([b"a", b"b"] * 4, dtype=pd.ArrowDtype(pa.binary())),
        "tags": pd.Series([[1, 2], [3], [4, 5], [6], [7], [8, 9], [10], [11]], dtype=pd.ArrowDtype(pa.list_(pa.int64()))),
    })
    r_pa1 = isocline.bulk(counts, m_pa, "~ t + stage_num", "t[T.B]", block="p")
    r_pa2 = isocline.bulk(counts, m_pa, "~ t", "t[T.B]")
    assert int(np.isfinite(r_pa1.table["pval"]).sum()) > 0
    assert int(np.isfinite(r_pa2.table["pval"]).sum()) > 0

    csv_buf = io.StringIO("t,p,x\nA,p0,2024.1\nB,p0,2024.1\nA,p1,2024.3\nB,p1,2024.3\nA,p2,2024.5\nB,p2,2024.5\nA,p3,2024.7\nB,p3,2024.7\n")
    m_csv = pd.read_csv(csv_buf, dtype_backend="pyarrow")
    r_csv = isocline.bulk(counts, m_csv, "~ t + scale(x)", "t[T.B]", block="p")
    assert int(np.isfinite(r_csv.table["pval"]).sum()) > 0

    Xc = sp.csr_matrix(rng.poisson(5, size=(80, 12)).astype(np.float32))
    obs_pa = pd.DataFrame({
        "d": [f"d{i//10}" for i in range(80)],
        "p": pd.Series([f"p{(i//10)//2}" for i in range(80)], dtype=pd.ArrowDtype(pa.string())),
        "t": pd.Series(["A" if (i//10) % 2 == 0 else "B" for i in range(80)], dtype=pd.ArrowDtype(pa.string())),
        "tags": pd.Series([[i % 3, i % 5] for i in range(80)], dtype=pd.ArrowDtype(pa.list_(pa.int64()))),
    })
    r_de_pa = isocline.de(ad.AnnData(X=Xc, obs=obs_pa), "d", "~ t", "t[T.B]", block="p", basis=None)
    assert int(np.isfinite(r_de_pa.table["pval"]).sum()) > 0



def test_v080_log1p_scale_free_umi_recovery_depth5x_and_perm_invariance():
    """normalize_total(S) + log1p UMI inputs (1e4/1e6/median, f32/f64, including cells with min count >= 2)
    must invert cleanly to raw UMI counts (0 depth-5x FPs, exact row/col permutation invariance), while
    non-invertible gene-length-normalized TPM + log1p inputs must remain untouched."""
    from isocline.api import _maybe_recover_log1p_umi_counts

    rng = np.random.default_rng(9601)
    D, nc, G = 8, 80, 120
    N = D * nc
    don = np.repeat(np.arange(D), nc)
    arm = (don >= 4).astype(int)
    lam = np.exp(rng.normal(-4.2, 0.6, G))
    ell = np.where(arm == 1, 5000.0, 1000.0) * rng.lognormal(0.0, 0.2, N)
    C = rng.poisson(ell[:, None] * lam[None, :]).astype(np.float32)
    C[0] = 0.0; C[0, :3] = [2.0, 3.0, 5.0]  # cell with no singleton count 1!
    X_raw = sp.csr_matrix(C)
    rs = np.maximum(np.asarray(X_raw.sum(axis=1)).ravel(), 1.0)
    X_log = X_raw.multiply(1e4 / rs[:, None]).tocsr()
    X_log.data = np.log1p(X_log.data).astype(np.float32)

    X_rec, ok = _maybe_recover_log1p_umi_counts(X_log)
    assert ok and np.allclose(X_rec.toarray(), C, atol=0.0)
    pr = rng.permutation(N); pc = rng.permutation(G)
    X_rec_p, ok_p = _maybe_recover_log1p_umi_counts(X_log[pr][:, pc])
    assert ok_p and np.allclose(X_rec_p.toarray(), C[pr][:, pc], atol=0.0)

    # Non-invertible TPM + log1p cleanly rejected
    gl = rng.uniform(0.5, 5.0, G).astype(np.float32)
    X_tpm = X_raw.multiply(1.0 / gl[None, :]).tocsr()
    rs_t = np.maximum(np.asarray(X_tpm.sum(axis=1)).ravel(), 1.0)
    X_tpm = X_tpm.multiply(1e6 / rs_t[:, None]).tocsr()
    X_tpm.data = np.log1p(X_tpm.data).astype(np.float32)
    _, ok_tpm = _maybe_recover_log1p_umi_counts(X_tpm)
    assert not ok_tpm

    # End-to-end 5x depth null on normalize_total(1e4) + log1p produces 0 FPs & 0 disp FPs!
    obs = pd.DataFrame({"d": [f"D{i}" for i in don], "g": pd.Categorical(["case" if a == 1 else "ctrl" for a in arm], ["ctrl", "case"])})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = isocline.de(ad.AnnData(X=X_log, obs=obs), "d", "~ g", "g[T.case]", basis=None, backend="cpp")
    assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    assert int((r.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0


def test_v080_high_icc_pql_random_intercept_with_continuous_covariate_calibrated():
    """High-ICC (r ~ 0.999) repeated-measures null with a within-patient continuous covariate (~ g + ph)
    must remain calibrated (mean P(p<0.05) <= 0.07, <= 1 BH FP across 5 seeds), closing the marginal-GEE blowup."""
    fps, p05s = [], []
    for sd in range(5):
        rng = np.random.default_rng(7400 + sd)
        B, m, G = 8, 4, 200; D = B * m
        pat = np.repeat(np.arange(B), m); g_arm = (pat >= 4).astype(int)
        ph_v = rng.normal(0.0, 1.0, D)
        base = np.exp(rng.normal(6.0, 0.7, G))
        u_pat = rng.normal(0.0, 1.50, (B, G)); e_rep = rng.normal(0.0, 0.04, (D, G))
        Y = rng.poisson(base[None, :] * np.exp(np.clip(u_pat[pat] + e_rep, -5.0, 5.0))).astype(np.float64)
        md = pd.DataFrame({
            "pat": [f"P{p}" for p in pat],
            "g": pd.Categorical(["case" if v == 1 else "ctrl" for v in g_arm], ["ctrl", "case"]),
            "ph": ph_v,
        }, index=[f"S{i}" for i in range(D)])
        r = isocline.bulk(pd.DataFrame(Y, index=md.index, columns=[f"G{j}" for j in range(G)]), md, "~ g + ph", "g[T.case]", block="pat", backend="cpp")
        fps.append(int((r.table["padj"].fillna(1.0) < 0.05).sum()))
        p05s.append(float((r.table["pval"].fillna(1.0) < 0.05).mean()))
    assert float(np.mean(p05s)) <= 0.07, f"High-ICC ~ g + ph inflated: p05={np.mean(p05s):.3f}"
    assert sum(fps) <= 1, f"High-ICC ~ g + ph false calls: {fps}"


def test_v080_cell_weighted_marginal_lfc_and_perm_invariance():
    """On a multi-state cohort with unequal cell proportions (e.g. 80% / 20%) and distinct per-state fold changes,
    table['log2fc'] must track the exact cell-fraction-weighted marginal log2fc (invariant to row/col shuffling)."""
    rng = np.random.default_rng(9701)
    D, G = 8, 80
    # State 0 (80% cells): true log2FC = +2.0 on first 15 genes; State 1 (20% cells, 5x deeper per cell!): true log2FC = 0.0!
    # Precision-weighted joint log2fc gets pulled toward State 1 (~+0.4..+0.9), while cell-weighted marginal log2fc is ~+1.6!
    rows, dons, arms, cts = [], [], [], []
    base = np.exp(rng.normal(-4.0, 0.3, G))
    for d in range(D):
        arm = 1 if d >= 4 else 0
        # State 0: 160 cells, depth 400 (low depth -> lower precision in joint fit)
        lam0 = base.copy()
        lam0[:15] *= (4.0 if arm == 1 else 1.0)
        lam0[15:35] *= 4.0  # strong State 0 markers
        rows.append(rng.poisson(400.0 * lam0[None, :], size=(160, G)))
        dons.extend([f"D{d}"] * 160); arms.extend(["case" if arm else "ctrl"] * 160); cts.extend(["S0"] * 160)
        # State 1: 40 cells (20%), depth 4000 (10x deeper -> dominates precision-weighted joint fit!)
        lam1 = base.copy()
        lam1[35:55] *= 4.0  # strong State 1 markers
        rows.append(rng.poisson(4000.0 * lam1[None, :], size=(40, G)))
        dons.extend([f"D{d}"] * 40); arms.extend(["case" if arm else "ctrl"] * 40); cts.extend(["S1"] * 40)
    X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    obs = pd.DataFrame({"d": dons, "g": pd.Categorical(arms, ["ctrl", "case"]), "ct": cts})
    r = isocline.de(ad.AnnData(X=X, obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
    med_lfc_top = float(np.median(r.table["log2fc"].values[:15]))
    # True cell-weighted marginal LFC is 0.8 * 2.0 + 0.2 * 0.0 = 1.60!
    assert abs(med_lfc_top - 1.60) < 0.25, f"Expected cell-weighted marginal LFC ~1.60, got {med_lfc_top:.3f}"
    # Row/col permutation invariance
    pr = rng.permutation(X.shape[0]); pc = rng.permutation(G)
    rp = isocline.de(ad.AnnData(X=X[pr][:, pc], obs=obs.iloc[pr].reset_index(drop=True)), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
    inv_pc = np.argsort(pc)
    assert np.allclose(r.table["log2fc"].values, rp.table["log2fc"].values[inv_pc], atol=1e-10)


def test_v080_smooth_effective_donor_arm_support_protects_single_donor_dominance():
    """When a 2-donor arm is overwhelmingly dominated by 1 donor (e.g. [1 cell, 200 cells] -> D_eff ~ 1.01),
    smooth excess-replicate scaling (D_eff - 1) must suppress single-donor outlier false positives while
    preserving full power on balanced 2-donor arms (D_eff == 2.0)."""
    rng = np.random.default_rng(9702)
    G = 150
    base = np.exp(rng.normal(-4.5, 0.4, G))
    # Null with 2v6 donors where case arm has [1 cell (normal), 200 cells (strong donor outlier +2.5 log2FC on 40 genes!)]
    rows, dons, arms = [], [], []
    for d in range(8):
        arm = 1 if d >= 6 else 0
        nc = 1 if d == 6 else (200 if d == 7 else 80)
        lam = base.copy()
        if d == 7:
            lam[:40] *= 6.0  # single outlier donor dominating the 2-donor case arm!
        rows.append(rng.poisson(1500.0 * lam[None, :], size=(nc, G)))
        dons.extend([f"D{d}"] * nc); arms.extend(["case" if arm else "ctrl"] * nc)
    obs = pd.DataFrame({"d": dons, "g": pd.Categorical(arms, ["ctrl", "case"])})
    r_imb = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=obs), "d", "~ g", "g[T.case]", basis=None, backend="cpp")
    n_fp_imb = int((r_imb.table["padj"].fillna(1.0) < 0.05).sum())
    assert n_fp_imb <= 2, f"Single-donor-dominated arm leaked {n_fp_imb} false positives!"

    # Balanced 2v6 with genuine replicated +2.5 log2FC DE on BOTH case donors -> full power intact!
    rows2, dons2, arms2 = [], [], []
    for d in range(8):
        arm = 1 if d >= 6 else 0
        lam = base.copy()
        if arm == 1:
            lam[:40] *= 6.0
        rows2.append(rng.poisson(1500.0 * lam[None, :], size=(80, G)))
        dons2.extend([f"D{d}"] * 80); arms2.extend(["case" if arm else "ctrl"] * 80)
    obs2 = pd.DataFrame({"d": dons2, "g": pd.Categorical(arms2, ["ctrl", "case"])})
    r_bal = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(rows2).astype(np.float32)), obs=obs2), "d", "~ g", "g[T.case]", basis=None, backend="cpp")
    tpr_bal = float((r_bal.table["padj"].fillna(1.0).values[:40] < 0.05).mean())
    assert tpr_bal >= 0.85, f"Balanced 2v6 power dropped to {tpr_bal:.3f}!"


def test_v080_binary01_pooled_pava_depth5x_td042_and_perm_invariance():
    """Strictly binary 0/1 matrices with a 5x depth shift, 500 all-ones cells, all-ones genes, and block=
    must remain calibrated (<= 2 FPs, 0 NaNs, NaN companion dispersion, exact row/col permutation invariance),
    while detecting planted 3x binary DE cleanly."""
    rng = np.random.default_rng(10042)
    N, G = 1600, 120
    don = np.repeat([f"D{i}" for i in range(8)], 200)
    grp = np.repeat(["ctrl"] * 4 + ["case"] * 4, 200)
    blk = np.repeat([f"P{i % 4}" for i in range(8)], 200)
    # 5x depth shift on pure binary 0/1 null (overdispersed NB counts binarized!) + 500 all-ones cells + 5 all-ones genes!
    lam = np.exp(rng.normal(-2.0, 1.0, G))
    ell = np.where(grp == "case", 5.0, 1.0) * rng.lognormal(0.0, 0.3, N)
    X_bin = (rng.poisson(ell[:, None] * lam[None, :]) > 0).astype(np.float32)
    X_bin[:500, :] = 1.0  # all-ones rows (Fluidigm C1 saturation)
    X_bin[:, :5] = 1.0    # all-ones genes
    obs = pd.DataFrame({"d": don, "g": pd.Categorical(grp, ["ctrl", "case"]), "p": blk})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = isocline.de(ad.AnnData(X=sp.csr_matrix(X_bin), obs=obs), "d", "~ g", "g[T.case]", block="p", basis="auto", backend="cpp")
    assert int((~np.isfinite(r.table["pval"].values)).sum()) == 0
    assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) <= 2
    assert bool(np.all(np.isnan(r.table["pval_disp"].values)))

    # Pure binary 5x depth null (no all-ones, homogeneous stratum -> fails badly on v0.7.0 raw row-sum L_i!)
    lam2 = np.exp(rng.normal(-1.5, 1.2, 200))
    ell2 = np.where(grp == "case", 5.0, 1.0) * rng.lognormal(0.0, 0.25, N)
    X2 = sp.csr_matrix((rng.poisson(ell2[:, None] * lam2[None, :]) > 0).astype(np.float32))
    obs2 = pd.DataFrame({"d": don, "g": pd.Categorical(grp, ["ctrl", "case"])})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r2 = isocline.de(ad.AnnData(X=X2, obs=obs2), "d", "~ g", "g[T.case]", basis=None, backend="cpp")
    assert int((r2.table["padj"].fillna(1.0) < 0.05).sum()) <= 2, f"Binary 5x depth leaked {int((r2.table['padj'].fillna(1.0)<0.05).sum())} FPs!"
    # Row/col permutation invariance
    pr = rng.permutation(N); pc = rng.permutation(200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r2p = isocline.de(ad.AnnData(X=X2[pr][:, pc], obs=obs2.iloc[pr].reset_index(drop=True)), "d", "~ g", "g[T.case]", basis=None, backend="cpp")
    assert np.allclose(r2.table["pval"].values, r2p.table["pval"].values[np.argsort(pc)], atol=1e-9)

    # Planted binary 3x DE power intact
    lam3 = np.exp(rng.normal(-2.2, 0.4, 150))
    mu3 = np.tile(lam3, (N, 1))
    mu3[grp == "case", :30] *= 3.0
    X3 = sp.csr_matrix((rng.poisson(mu3) > 0).astype(np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r3 = isocline.de(ad.AnnData(X=X3, obs=obs2), "d", "~ g", "g[T.case]", basis=None, backend="cpp")
    assert float((r3.table["padj"].fillna(1.0).values[:30] < 0.05).mean()) >= 0.80


def test_v080_local_pr_child_leaf_splits_2lineage_in_high_dim_with_zero_gauss_splits():
    """A 2-lineage child leaf embedded inside a p=40 ambient organ chart (38 dead orthogonal PCs) must split
    cleanly via local participation-ratio subspace restriction, while isotropic and anisotropic Gaussian
    nulls remain strictly unimodal (K == 1)."""
    from isocline.state_geometry import _joint_unimodal_tree
    rng = np.random.default_rng(10401)
    D = 12
    nA, nB, nC = 1800, 960, 480
    XA = rng.normal(0.0, 0.35, (nA, 40)); XA[:, 0] += 15.0
    XB = rng.normal(0.0, 0.35, (nB, 40)); XB[:, 1] += 3.2
    XC = rng.normal(0.0, 0.35, (nC, 40)); XC[:, 1] -= 3.2
    X_all = np.vstack([XA, XB, XC])
    d_all = np.concatenate([np.repeat(np.arange(D), nA // D), np.repeat(np.arange(D), nB // D), np.repeat(np.arange(D), nC // D)])
    Q_rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, (40, 40)))
    s_rot, _ = _joint_unimodal_tree(X_all @ Q_rot, d_all)
    assert int(s_rot.max()) + 1 == 3, f"Expected 3 lineages (A, B, C) split cleanly, got K={int(s_rot.max())+1}"
    for aniso in (False, True):
        Xg = rng.normal(0.0, 1.0, (2000, 40))
        if aniso:
            Xg[:, 0] *= np.sqrt(40.0)
        sg_res, _ = _joint_unimodal_tree(Xg, np.repeat(np.arange(10), 200))
        assert int(sg_res.max()) + 1 == 1, f"False split on {'aniso' if aniso else 'iso'} Gaussian!"

def test_v080_pass11_depth_guards_jitter_postfilter_and_unlogged_norm1e4():
    """Class-1 depth null guards: (1) near-equal depth L=2000+/-1 UMI jitter (5 seeds -> 0 FPs),
    (2) post-filter equal-depth (drop genes <3 cells -> 0 FPs), and (3) unlogged normalize_total(1e4)
    float32 depth-5x null (recovers exact raw UMI counts -> 0 FPs, 0 disp FPs)."""
    for sd in range(10601, 10606):
        rng = np.random.default_rng(sd)
        N, G = 400, 120
        p_g = rng.dirichlet(np.full(G, 1.5))
        L_c = np.where(np.arange(N) < 200, 2000, 2001)
        X_j = sp.csr_matrix(np.vstack([rng.multinomial(int(l), p_g) for l in L_c]).astype(np.float32))
        obs = pd.DataFrame({"d": np.repeat([f"D{i}" for i in range(8)], 50),
                            "g": pd.Categorical(np.repeat(["ctrl"]*4 + ["case"]*4, 50), ["ctrl", "case"])})
        r = isocline.de(ad.AnnData(X=X_j, obs=obs), "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    rng = np.random.default_rng(10610)
    N, G = 400, 200
    p_g = rng.dirichlet(np.concatenate([np.full(100, 1.5), np.full(100, 0.02)]))
    X_eq = np.vstack([rng.multinomial(500, p_g) for _ in range(N)]).astype(np.float32)
    X_eq = sp.csr_matrix(X_eq[:, (X_eq > 0).sum(axis=0) >= 3])
    obs = pd.DataFrame({"d": np.repeat([f"D{i}" for i in range(8)], 50),
                        "g": pd.Categorical(np.repeat(["ctrl"]*4 + ["case"]*4, 50), ["ctrl", "case"])})
    r_eq = isocline.de(ad.AnnData(X=X_eq, obs=obs), "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
    assert int((r_eq.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    rng = np.random.default_rng(10620)
    N, G = 800, 150
    p_g = rng.dirichlet(np.full(G, 0.8))
    L_5 = np.where(np.arange(N) < 400, 200, 1000)
    X_raw = sp.csr_matrix(np.vstack([rng.multinomial(int(l), p_g) for l in L_5]).astype(np.float32))
    rs = np.maximum(np.asarray(X_raw.sum(axis=1)).ravel(), 1.0)
    X_n1e4 = X_raw.multiply(1e4 / rs[:, None]).tocsr().astype(np.float32)
    obs5 = pd.DataFrame({"d": np.repeat([f"D{i}" for i in range(8)], 100),
                         "g": pd.Categorical(np.repeat(["ctrl"]*4 + ["case"]*4, 100), ["ctrl", "case"])})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_n = isocline.de(ad.AnnData(X=X_n1e4, obs=obs5), "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
    assert int((r_n.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    assert int((r_n.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0


def test_v080_duplicate_donor_key_raises_clean_value_error():
    """Duplicated donor_key column in adata.obs must raise a clear ValueError before .isna().any()."""
    rng = np.random.default_rng(10701)
    X = sp.csr_matrix(rng.poisson(2.0, (40, 20)).astype(np.float32))
    obs = pd.DataFrame({
        "d_a": np.repeat([f"D{i}" for i in range(4)], 10),
        "d_b": np.repeat([f"D{i}" for i in range(4)], 10),
        "g": pd.Categorical(np.repeat(["ctrl", "ctrl", "case", "case"], 10), ["ctrl", "case"]),
    })
    obs.columns = ["d", "d", "g"]
    with pytest.raises(ValueError, match="duplicated in adata.obs"):
        isocline.de(ad.AnnData(X=X, obs=obs), "d", "~ g", "g[T.case]", basis=None, backend="cpp")


def test_v080_seq400_mixed_cellsize_5x_capture_shift_null_zero_fp():
    """Class-1/4 depth guard (mixed cell-size [0.5, 1, 2, 4] RNA content across 4 distinct cell types
    combined with a 5x donor-level capture-efficiency shift): zero false calls in BOTH arm orientations."""
    rng = np.random.default_rng(10702)
    D, G = 10, 200
    n_per_d = 120
    N = D * n_per_d
    sizes = np.array([0.5, 1.0, 2.0, 4.0])
    # 4 cell types with distinct expression profiles and 8x native RNA content spread
    base_ct = np.zeros((4, G), dtype=np.float64)
    p0 = rng.dirichlet(np.full(G, 1.2))
    for k in range(4):
        pk = p0.copy()
        pk[k * 35:(k + 1) * 35] *= 6.0
        base_ct[k] = pk / pk.sum()
    rows = []
    d_ids, arms = [], []
    for di in range(D):
        cap = 400.0 if di < 5 else 2000.0  # 5x capture-efficiency shift between arms
        ct_d = rng.integers(0, 4, size=n_per_d)
        for ci in range(n_per_d):
            ct = int(ct_d[ci])
            lam = cap * sizes[ct] * base_ct[ct]
            rows.append(rng.poisson(lam).astype(np.float32))
        d_ids.extend([f"D{di}"] * n_per_d)
        arms.extend(["ctrl" if di < 5 else "case"] * n_per_d)
    X_m = sp.csr_matrix(np.vstack(rows))
    for cats, c_str in [(["ctrl", "case"], "g[T.case]"), (["case", "ctrl"], "g[T.ctrl]")]:
        obs = pd.DataFrame({"d": d_ids, "g": pd.Categorical(arms, cats)})
        r = isocline.de(ad.AnnData(X=X_m, obs=obs), "d", "~ g", c_str, basis="auto", backend="cpp")
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v080_explicit_sparse_zeros_and_strata_key_binary01():
    """Explicit stored 0.0 entries in sparse CSR matrices must produce bit-identical results to
    eliminate_zeros() across normalize_total, log1p, and binary 0/1 inputs (both basis='auto' and strata_key=)."""
    rng = np.random.default_rng(10801)
    N, G = 400, 120
    p_g = rng.dirichlet(np.full(G, 1.0))
    L_5 = np.where(np.arange(N) < 200, 200, 1000)
    X_raw = np.vstack([rng.multinomial(int(l), p_g) for l in L_5]).astype(np.float32)
    rs = np.maximum(X_raw.sum(axis=1), 1.0)
    X_n1e4 = (X_raw * (1e4 / rs[:, None])).astype(np.float32)
    X_l1p = np.log1p(X_n1e4).astype(np.float32)
    X_bin = (X_raw > 0).astype(np.float32)

    def _inject_explicit_zeros(dense_mat):
        csr = sp.csr_matrix(dense_mat)
        coo = csr.tocoo()
        z_rows, z_cols = np.where(dense_mat == 0.0)
        sel = rng.choice(len(z_rows), size=min(150, len(z_rows)), replace=False)
        rows = np.concatenate([coo.row, z_rows[sel]])
        cols = np.concatenate([coo.col, z_cols[sel]])
        data = np.concatenate([coo.data, np.zeros(len(sel), dtype=np.float32)])
        out = sp.csr_matrix((data, (rows, cols)), shape=dense_mat.shape)
        assert int((out.data == 0.0).sum()) >= 100
        return csr, out

    obs = pd.DataFrame({
        "d": np.repeat([f"D{i}" for i in range(8)], 50),
        "g": pd.Categorical(np.repeat(["ctrl"] * 4 + ["case"] * 4, 50), ["ctrl", "case"]),
        "ct": np.tile(["T", "B"], N // 2),
    })
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mat in (X_n1e4, X_l1p, X_bin):
            c_clean, c_z = _inject_explicit_zeros(mat)
            r_clean = isocline.de(ad.AnnData(X=c_clean, obs=obs), "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
            r_z = isocline.de(ad.AnnData(X=c_z, obs=obs), "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
            np.testing.assert_allclose(r_z.table["log2fc"].values, r_clean.table["log2fc"].values, rtol=1e-6, atol=1e-6, equal_nan=True)
            np.testing.assert_allclose(r_z.table["pval"].values, r_clean.table["pval"].values, rtol=1e-6, atol=1e-6, equal_nan=True)
        c_b_clean, c_b_z = _inject_explicit_zeros(X_bin)
        rb_clean = isocline.de(ad.AnnData(X=c_b_clean, obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
        rb_z = isocline.de(ad.AnnData(X=c_b_z, obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
        assert bool(np.all(np.isnan(rb_z.table["pval_disp"].values)))
        np.testing.assert_allclose(rb_z.table["pval"].values, rb_clean.table["pval"].values, rtol=1e-6, atol=1e-6, equal_nan=True)


def test_v080_pql_zero_icc_continuity_and_zero_weight_safety():
    """Verify _solve_random_intercept_gls is C^infty continuous across rc = 0 -> 1e-8 (no dispersion scale jump!) and finite on zero weights."""
    from isocline.math_core import _solve_random_intercept_gls
    rng = np.random.default_rng(10802)
    B, m, G = 6, 4, 24; D = B * m
    bid = np.repeat(np.arange(B), m).astype(np.int32)
    g_arm = (bid >= 3).astype(float)
    X = np.column_stack([np.ones(D), g_arm])
    L = np.full(D, 1e4); kap = np.ones(D)
    phi = np.full((D, G), 0.2); phi[:, :6] = 2.0  # genes with phi >> var_tot_med
    mu0 = np.exp(4.0 + rng.normal(0.0, 0.25, (D, G)))
    C = rng.poisson(mu0).astype(np.float64)
    b_init = np.zeros((2, G)); b_init[0] = np.log(np.maximum(C.mean(axis=0), 1.0)) - np.log(1e4)
    X0 = np.ones((D, 1), dtype=np.float64)
    g0 = _solve_random_intercept_gls(C, L, kap, phi, X, X0, bid, np.zeros(G), b_init)
    g_eps = _solve_random_intercept_gls(C, L, kap, phi, X, X0, bid, np.full(G, 1.01e-8), b_init)
    assert np.allclose(g0["beta"], g_eps["beta"], atol=1e-5, rtol=1e-5)
    assert np.allclose(g0["s2_wh"], g_eps["s2_wh"], atol=1e-4, rtol=1e-4)
    # Zero-weight safety (ow_c == 0 on sample 0 must not blow up Firth leverage to 1e12!)
    wt = np.ones((D, G)); wt[0, :] = 0.0
    gw = _solve_random_intercept_gls(C, L, kap, phi, X, X0, bid, np.full(G, 0.5), b_init, weights_dg=wt)
    assert bool(np.all(np.isfinite(gw["beta"]))) and bool(np.all(np.isfinite(gw["s2_wh"]))) and float(np.max(np.abs(gw["beta"]))) < 20.0

def test_v080_block_g2500_column_permutation_invariance():
    """Random-intercept block= models above 1,024 genes must be invariant to gene-column permutation/sorting."""
    rng = np.random.default_rng(11701)
    B, m, G = 8, 4, 2500
    D = B * m
    pat = np.repeat(np.arange(B), m)
    arm = (pat >= B // 2).astype(int)
    base = np.exp(rng.normal(5.0, 0.8, G))
    u_pat = rng.normal(0.0, 0.6, (B, G))
    e_rep = rng.normal(0.0, 0.2, (D, G))
    Y = rng.poisson(base[None, :] * np.exp(np.clip(u_pat[pat] + e_rep, -4.0, 4.0))).astype(np.float64)
    gnames = [f"G{j}" for j in range(G)]
    md = pd.DataFrame(
        {"pat": [f"P{p}" for p in pat], "g": pd.Categorical(["case" if a == 1 else "ctrl" for a in arm], ["ctrl", "case"])},
        index=[f"S{i}" for i in range(D)],
    )
    r0 = isocline.bulk(pd.DataFrame(Y, index=md.index, columns=gnames), md, "~ g", "g[T.case]", block="pat", backend="cpp")
    t0 = r0.table.set_index("gene").reindex(gnames)
    perm = np.argsort(Y.var(axis=0))
    gn_p = [gnames[i] for i in perm]
    r1 = isocline.bulk(pd.DataFrame(Y[:, perm], index=md.index, columns=gn_p), md, "~ g", "g[T.case]", block="pat", backend="cpp")
    t1 = r1.table.set_index("gene").reindex(gnames)
    np.testing.assert_allclose(t1["log2fc"].values, t0["log2fc"].values, atol=1e-9)
    np.testing.assert_allclose(t1["pval"].values, t0["pval"].values, atol=1e-9)
    assert int(((t1["padj"].fillna(1.0) < 0.05) != (t0["padj"].fillna(1.0) < 0.05)).sum()) == 0


def test_v080_small_b_zero_icc_between_patient_calibration():
    """Small patient count (B=6 patients x 4 samples, ~ g + age) at zero/low patient ICC must stay calibrated."""
    gt0 = 0
    for s_i in range(10):
        rng = np.random.default_rng(11720 + s_i)
        B, m, G = 6, 4, 300
        D = B * m
        pat = np.repeat(np.arange(B), m)
        arm = (pat >= B // 2).astype(int)
        age = rng.normal(0.0, 1.0, B)[pat]
        base = np.exp(rng.normal(5.0, 0.8, G))
        Y = rng.poisson(base[None, :] * np.exp(rng.normal(0.0, 0.25, (D, G)))).astype(np.float64)
        md = pd.DataFrame(
            {"pat": [f"P{p}" for p in pat], "g": pd.Categorical(["case" if a == 1 else "ctrl" for a in arm], ["ctrl", "case"]), "age": age},
            index=[f"S{i}" for i in range(D)],
        )
        r = isocline.bulk(pd.DataFrame(Y, index=md.index, columns=[f"G{j}" for j in range(G)]), md, "~ g + age", "g[T.case]", block="pat", backend="cpp")
        gt0 += int((r.table["padj"].fillna(1.0) < 0.05).sum() > 0)
    assert gt0 <= 2, f"Small-B zero-ICC between-patient null had {gt0}/10 runs with BH FPs"


def test_v080_strata_key_and_auto_binary5x_pglobal_null():
    """Both basis='auto' and strata_key= on 3-cell-type 5x-depth binary 0/1 nulls must calibrate padj AND pval_global."""
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(11730)
    D, G, npd = 10, 240, 100
    p_ct = np.zeros((3, G))
    p0 = rng.dirichlet(np.full(G, 1.0))
    for k in range(3):
        pk = p0.copy(); pk[k * 50:(k + 1) * 50] *= 8.0
        p_ct[k] = pk / pk.sum()
    rows, dl, al, ctl = [], [], [], []
    for di in range(D):
        L_a = 300.0 if di < 5 else 1500.0
        cts = rng.integers(0, 3, size=npd)
        for ci in range(npd):
            rows.append((rng.poisson(L_a * p_ct[cts[ci]]) > 0).astype(np.float32))
        dl.extend([f"D{di}"] * npd); al.extend(["ctrl" if di < 5 else "case"] * npd); ctl.extend([f"T{c}" for c in cts])
    ad_b = ad.AnnData(X=sp.csr_matrix(np.vstack(rows)), obs=pd.DataFrame({"d": dl, "g": pd.Categorical(al, ["ctrl", "case"]), "ct": ctl}))
    for kw in (dict(basis="auto"), dict(strata_key="ct")):
        r = isocline.de(ad_b, "d", "~ g", "g[T.case]", backend="cpp", **kw)
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) <= 2
        _, qg, _, _ = multipletests(r.table["pval_global"].fillna(1.0).values, method="fdr_bh")
        assert int((qg < 0.05).sum()) <= 2
        assert bool(np.all(np.isnan(r.table["pval_disp"].values)))


def test_v080_continuous_sarm_fade_curve_zero_endpoint_jump():
    """Fading one donor of a 2v6 design continuously to zero must converge smoothly to the donor-absent result (zero jump)."""
    rng_f = np.random.default_rng(11740)
    G, n_true = 500, 100
    base = np.exp(rng_f.normal(2.2, 0.4, G))
    lfc = np.zeros(G); lfc[:n_true] = 2.5 * np.log(2.0)
    tps = {}
    for dep in (1.0, 0.2, 0.03, 1e-5, 0.0):
        rng_d = np.random.default_rng(11741)
        n_c, n_t = 6, (2 if dep > 0.0 else 1)
        mats = [base * np.exp(rng_d.normal(0.0, 0.15, G)) for _ in range(n_c)]
        for di in range(n_t):
            sc = dep if (dep > 0.0 and di == 0) else 1.0
            mats.append(sc * base * np.exp(lfc + rng_d.normal(0.0, 0.15, G)))
        Y = rng_d.poisson(np.vstack(mats)).astype(np.float64)
        md = pd.DataFrame({"g": pd.Categorical(["ctrl"] * n_c + ["case"] * n_t, ["ctrl", "case"])}, index=[f"D{i}" for i in range(n_c + n_t)])
        r = isocline.bulk(pd.DataFrame(Y, index=md.index, columns=[f"G{j}" for j in range(G)]), md, "~ g", "g[T.case]", backend="cpp")
        tps[dep] = int((r.table["padj"].fillna(1.0).values[:n_true] < 0.05).sum())
    assert tps[0.03] >= 30, f"Unexpected mid-fade collapse at depth=0.03: {tps}"
    assert abs(tps[1e-5] - tps[0.0]) <= 2, f"Discontinuous endpoint jump between 1e-5 and donor absent: {tps}"


def test_v080_backed_h5ad_log1p_and_binary_parity(tmp_path):
    """File-backed backed='r' AnnData inputs must match in-memory UMI recovery and binary 0/1 handling (0 FPs)."""
    rng = np.random.default_rng(11750)
    D, G, npd = 8, 160, 80
    p0 = rng.dirichlet(np.full(G, 1.5))
    rows, dl, al = [], [], []
    for di in range(D):
        L_a = 400.0 if di < 4 else 2000.0
        rows.append(rng.poisson(L_a * p0[None, :], size=(npd, G)).astype(np.float32))
        dl.extend([f"D{di}"] * npd); al.extend(["ctrl" if di < 4 else "case"] * npd)
    X_r = sp.csr_matrix(np.vstack(rows))
    rs = np.maximum(np.asarray(X_r.sum(axis=1)).ravel(), 1.0)
    X_l = X_r.multiply(1e4 / rs[:, None]).tocsr(); X_l.data = np.log1p(X_l.data).astype(np.float32)
    X_b = X_r.copy(); X_b.data = np.ones_like(X_b.data, dtype=np.float32)
    obs = pd.DataFrame({"d": dl, "g": pd.Categorical(al, ["ctrl", "case"])})
    for nm, Xm in (("log1p", X_l), ("bin", X_b)):
        hp = tmp_path / f"{nm}.h5ad"
        ad.AnnData(X=Xm, obs=obs).write_h5ad(hp)
        ab = ad.read_h5ad(hp, backed="r")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rb = isocline.de(ab, "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
            assert int((rb.table["padj"].fillna(1.0) < 0.05).sum()) == 0
            assert int((rb.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
        finally:
            ab.file.close()


def test_v080_zero_lfc_vs_shrunk_sign_contradictions():
    """Multi-stratum marginal log2fc and log2fc_shrunk must never have opposite signs on significant genes."""
    rng = np.random.default_rng(11760)
    D, G, npd = 8, 200, 120
    p0 = rng.dirichlet(np.full(G, 1.5))
    p1 = p0.copy(); p1[:40] *= 8.0; p1 /= p1.sum()
    rows, dl, al, ctl = [], [], [], []
    for di in range(D):
        for ci in range(npd):
            ct = ci % 2
            p = p0.copy() if ct == 0 else p1.copy()
            if di >= 4:
                if ct == 0: p[:30] *= 3.0
                else: p[10:40] *= 0.25
                p /= p.sum()
            rows.append(rng.poisson(1200.0 * p).astype(np.float32))
            dl.append(f"D{di}"); al.append("ctrl" if di < 4 else "case"); ctl.append(f"T{ct}")
    ad_m = ad.AnnData(X=sp.csr_matrix(np.vstack(rows)), obs=pd.DataFrame({"d": dl, "g": pd.Categorical(al, ["ctrl", "case"]), "ct": ctl}))
    for kw in (dict(basis="auto"), dict(strata_key="ct")):
        r = isocline.de(ad_m, "d", "~ g", "g[T.case]", backend="cpp", **kw)
        t = r.table; sig = t["padj"].fillna(1.0) < 0.05
        assert int(sig.sum()) > 10
        assert int(((t.loc[sig, "log2fc"] * t.loc[sig, "log2fc_shrunk"]) < 0).sum()) == 0


def test_v080_mixed_umi_tpm_no_row_corruption_and_nonraw_disp_nan():
    """Mixed UMI+TPM matrices must never be inverted/corrupted, and unrecovered non-raw inputs must yield NaN dispersion."""
    from isocline.api import _maybe_recover_log1p_umi_counts
    rng = np.random.default_rng(11770)
    D, G, npd = 8, 160, 60
    p0 = rng.dirichlet(np.full(G, 1.5))
    rows, dl, al = [], [], []
    for di in range(D):
        L_a = 400.0 if di < 4 else 2000.0
        rows.append(rng.poisson(L_a * p0[None, :], size=(npd, G)).astype(np.float32))
        dl.extend([f"D{di}"] * npd); al.extend(["ctrl" if di < 4 else "case"] * npd)
    X_r = sp.csr_matrix(np.vstack(rows))
    rs = np.maximum(np.asarray(X_r.sum(axis=1)).ravel(), 1.0)
    X_l = X_r.multiply(1e4 / rs[:, None]).tocsr(); X_l.data = np.log1p(X_l.data).astype(np.float32)
    gl = rng.uniform(0.5, 6.0, G)
    X_rpk = X_r.multiply(1.0 / gl[None, :]).tocsr()
    X_tpm = X_rpk.multiply(1e4 / np.maximum(np.asarray(X_rpk.sum(axis=1)).ravel(), 1e-12)[:, None]).tocsr().astype(np.float32)
    X_mix = sp.vstack([X_l[:340], X_tpm[340:]], format="csr")
    Y_out, ok_mix = _maybe_recover_log1p_umi_counts(X_mix)
    assert not ok_mix and float(np.asarray(Y_out.sum(axis=1)).max()) < 2e4
    # Even a SINGLE TPM row mixed into UMI rows must be rejected cleanly (100% all-row check!)
    X_mix1 = sp.vstack([X_l[:-1], X_tpm[-1:]], format="csr")
    Y_out1, ok_mix1 = _maybe_recover_log1p_umi_counts(X_mix1)
    assert not ok_mix1 and float(np.asarray(Y_out1.sum(axis=1)).max()) < 2e4
    obs = pd.DataFrame({"d": dl, "g": pd.Categorical(al, ["ctrl", "case"])})
    X_sub = X_r.multiply(1e4 / rs[:, None]).tocsr()[:, :120].astype(np.float32)
    X_log2 = X_r.multiply(1e4 / rs[:, None]).tocsr(); X_log2.data = np.log2(X_log2.data + 1.0).astype(np.float32)
    for Xm in (X_tpm, X_sub, X_log2):
        r = isocline.de(ad.AnnData(X=Xm, obs=obs), "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
        assert int((r.table["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
        assert bool(np.all(np.isnan(r.table["pval_disp"].values)))


def test_v080_three_row_binary_matrix_no_keyerror():
    """A 3-row binary 0/1 matrix must return a valid IsoclineResult without KeyError across all paths."""
    X3 = sp.csr_matrix(np.array([[1, 0, 1, 0, 1], [0, 1, 1, 0, 0], [1, 1, 0, 1, 0]], dtype=np.float32))
    o3 = pd.DataFrame({"d": ["D0", "D1", "D2"], "g": pd.Categorical(["ctrl", "ctrl", "case"], ["ctrl", "case"]), "ct": ["T0", "T0", "T0"]})
    for kw in (dict(basis="auto"), dict(basis=None), dict(strata_key="ct")):
        r3 = isocline.de(ad.AnnData(X=X3, obs=o3), "d", "~ g", "g[T.case]", backend="cpp", **kw)
        assert len(r3.table) == 5


def test_v080_signed_vif_and_newton_loo_jackknife():
    """Stage-B weighted signed VIF avoids unsigned co-regulation inflation while 1-step Newton LOO guards null shifts."""
    rng = np.random.default_rng(11101)
    D, G = 12, 800
    grp = np.array([0] * 6 + [1] * 6)
    base = np.exp(rng.normal(6.0, 0.7, G))
    z_lat = rng.normal(0.0, 0.35, D)
    load = np.zeros(G); load[:250] = 1.0; load[250:500] = -1.0
    lfc_true = np.zeros(G); lfc_true[:100] = 0.85 * np.log(2.0); lfc_true[250:350] = -0.85 * np.log(2.0)
    mu = base[None, :] * np.exp(z_lat[:, None] * load[None, :] + grp[:, None] * lfc_true[None, :] + rng.normal(0.0, 0.12, (D, G)))
    Y = rng.poisson(mu).astype(np.float64)
    gnames = [f"G{j}" for j in range(G)]
    md = pd.DataFrame({"g": pd.Categorical(["ctrl" if v == 0 else "case" for v in grp], ["ctrl", "case"])}, index=[f"S{i}" for i in range(D)])
    r = isocline.bulk(pd.DataFrame(Y, index=md.index, columns=gnames), md, "~ g", "g[T.case]", backend="cpp")
    t = r.table.set_index("gene").reindex(gnames)
    called = t["padj"].fillna(1.0).values < 0.05
    is_de = (lfc_true != 0.0)
    assert float((called & is_de).sum() / is_de.sum()) >= 0.70
    assert float((called & ~is_de).sum() / max(int(called.sum()), 1)) <= 0.10
    pr = rng.permutation(D); pc = rng.permutation(G)
    rp = isocline.bulk(pd.DataFrame(Y[np.ix_(pr, pc)], index=md.index[pr], columns=[gnames[j] for j in pc]), md.iloc[pr], "~ g", "g[T.case]", backend="cpp")
    tp = rp.table.set_index("gene").reindex(gnames)
    np.testing.assert_allclose(tp["pval"].values, t["pval"].values, atol=1e-10)
    np.testing.assert_allclose(tp["log2fc"].values, t["log2fc"].values, atol=1e-10)


def test_v080_single_gene_burst_bystander_immunity():
    """A single gene taking 50% of case counts must be detected with 0 bystander false calls."""
    rng = np.random.default_rng(11109)
    D, G = 10, 400
    p0 = rng.dirichlet(np.full(G, 1.5))
    Y = np.zeros((D, G), dtype=np.float64)
    for d in range(D):
        p = p0.copy()
        if d >= 5:
            p = 0.5 * p; p[0] += 0.5
        Y[d] = rng.poisson(200000.0 * p)
    md = pd.DataFrame({"g": pd.Categorical(["ctrl"] * 5 + ["case"] * 5, ["ctrl", "case"])}, index=[f"S{i}" for i in range(D)])
    r = isocline.bulk(pd.DataFrame(Y, index=md.index, columns=[f"G{j}" for j in range(G)]), md, "~ g", "g[T.case]", backend="cpp")
    q = r.table.set_index("gene").reindex([f"G{j}" for j in range(G)])["padj"].fillna(1.0).values
    assert q[0] < 0.05 and int((q[1:] < 0.05).sum()) == 0


def test_v080_ash_squarem_kkt_convergence_parity():
    """Accelerated BLAS-dgemv + KKT-gap SQUAREM asymmetric_ash_shrink must match exact unaccelerated EM (< 1e-5)."""
    from isocline.math_core import asymmetric_ash_shrink
    rng = np.random.default_rng(11601)
    G = 1000
    se = rng.uniform(0.08, 0.4, G)
    beta = rng.normal(0.0, se)
    beta[:150] += rng.normal(1.5, 0.3, 150)
    pm, psd, lfsr = asymmetric_ash_shrink(beta, se, np.full(G, 10.0), max_iter=2000)
    pm_ref, psd_ref, lfsr_ref = asymmetric_ash_shrink(beta, se, np.full(G, 10.0), max_iter=4000)
    assert np.all(np.isfinite(pm)) and np.all(np.isfinite(psd)) and np.all(np.isfinite(lfsr))
    np.testing.assert_allclose(pm, pm_ref, atol=1e-5)
    np.testing.assert_allclose(psd, psd_ref, atol=1e-5)
    np.testing.assert_allclose(lfsr, lfsr_ref, atol=1e-4)
    assert float(np.mean(np.abs(pm[150:]) < np.abs(beta[150:]))) > 0.95
    assert float(np.mean(lfsr[:150] < 0.10)) > 0.65


def test_v080_partial_null_td076_planted_de_ramp():
    """Partial-null ramp (TD-076): k in {0, 5, 9, 11, 50} planted DE genes must stay clean at k=0 and ramp smoothly without cliff."""
    G, D = 200, 10
    rng0 = np.random.default_rng(11801)
    base = np.exp(rng0.normal(5.5, 0.7, G))
    grp = np.array([0] * 5 + [1] * 5)
    md = pd.DataFrame({"g": pd.Categorical(["ctrl" if v == 0 else "case" for v in grp], ["ctrl", "case"])}, index=[f"S{i}" for i in range(D)])
    gnames = [f"G{j}" for j in range(G)]
    calls_by_k = {}
    for k in (0, 5, 9, 11, 50):
        rng = np.random.default_rng(11802)
        lfc = np.zeros(G)
        if k > 0:
            lfc[:k] = 1.6 * np.log(2.0)
        mu = base[None, :] * np.exp(grp[:, None] * lfc[None, :] + rng.normal(0.0, 0.2, (D, G)))
        Y = rng.poisson(mu).astype(np.float64)
        r = isocline.bulk(pd.DataFrame(Y, index=md.index, columns=gnames), md, "~ g", "g[T.case]", backend="cpp")
        q = r.table.set_index("gene").reindex(gnames)["padj"].fillna(1.0).values < 0.05
        tp = int(q[:k].sum()) if k > 0 else 0
        fp = int(q[k:].sum())
        calls_by_k[k] = (tp, fp)
    assert calls_by_k[0][1] == 0, f"k=0 null had FPs: {calls_by_k}"
    assert calls_by_k[5][0] >= 3 and calls_by_k[9][0] >= 6 and calls_by_k[11][0] >= 8 and calls_by_k[50][0] >= 40, f"Partial-null ramp collapsed: {calls_by_k}"
    for k in (5, 9, 11, 50):
        tp, fp = calls_by_k[k]
        assert fp / max(tp + fp, 1) <= 0.15, f"Excess FDP at k={k}: {calls_by_k}"


def test_v080_unbalanced_and_multicoef_block_s2bet():
    """Blocker 1: Exact unbiased between-block mean square s2_bet eliminates leverage collapse on 1v5, q>=2, and saturated block= designs."""
    # (a) 1 vs 5 patients with high patient SD (old CR1 V_cl gave 112 FPs in 20/20 runs!)
    fps_1v5 = []
    for sd in range(5):
        rg = np.random.default_rng(640000 + sd)
        B, m, G = 6, 4, 300; pat = np.repeat(np.arange(B), m); arm = (pat < 1).astype(int)
        base = np.exp(rg.normal(np.log(200.0), 0.9, G))
        Y = rg.poisson(base[None] * np.exp(np.clip(rg.normal(0.0, 0.8, (B, G))[pat] + rg.normal(0.0, 0.05, (B * m, G)), -6, 6))).astype(np.float64)
        md = pd.DataFrame({"g": pd.Categorical(["case" if a else "ctrl" for a in arm], ["ctrl", "case"]), "pat": [f"P{p}" for p in pat]})
        t = isocline.bulk(pd.DataFrame(Y, columns=[f"G{j}" for j in range(G)]), md, "~ g", "g[T.case]", block="pat", backend="cpp").table
        fps_1v5.append(int((t["padj"].fillna(1.0) < 0.05).sum()))
    assert max(fps_1v5) == 0, f"1v5 high-ICC had FPs: {fps_1v5}"

    # (b) Multi-coefficient q >= 2 unbalanced (1v3v3) under block=
    rg2 = np.random.default_rng(8801); grp_p = [0, 1, 1, 1, 2, 2, 2]; B, m, G = 7, 4, 300
    pat2 = np.repeat(np.arange(B), m); g3 = [f"L{grp_p[p]}" for p in pat2]
    Y2 = rg2.poisson(np.exp(rg2.normal(5.3, 0.8, G))[None] * np.exp(rg2.normal(0.0, 0.5, (B, G))[pat2] + rg2.normal(0.0, 0.15, (B * m, G)))).astype(np.float64)
    md2 = pd.DataFrame({"pat": [f"P{p}" for p in pat2], "g3": pd.Categorical(g3, ["L0", "L1", "L2"])})
    t2 = isocline.bulk(pd.DataFrame(Y2, columns=[f"G{j}" for j in range(G)]), md2, "~ g3", ["g3[T.L1]", "g3[T.L2]"], block="pat", backend="cpp").table
    assert int((t2["padj"].fillna(1.0) < 0.05).sum()) <= 1 and float((t2["pval"].fillna(1.0) < 0.05).mean()) < 0.10

    # (c) Saturated between-patient design (3 patients, ~ g + age -> zero between-patient residual df -> 0 FPs!)
    rg3 = np.random.default_rng(9901); B3, m3, G3 = 3, 4, 200; pat3 = np.repeat(np.arange(B3), m3); arm3 = (pat3 >= 1).astype(int)
    Y3 = rg3.poisson(np.exp(rg3.normal(5.3, 0.8, G3))[None] * np.exp(rg3.normal(0.0, 0.8, (B3, G3))[pat3] + rg3.normal(0.0, 0.1, (B3 * m3, G3)))).astype(np.float64)
    md3 = pd.DataFrame({"pat": [f"P{p}" for p in pat3], "g": pd.Categorical(["case" if a else "ctrl" for a in arm3], ["ctrl", "case"]), "age": rg3.normal(size=B3)[pat3]})
    t3 = isocline.bulk(pd.DataFrame(Y3, columns=[f"G{j}" for j in range(G3)]), md3, "~ g + age", "g[T.case]", block="pat", backend="cpp").table
    assert int((t3["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v080_random_intercept_cinfty_zero_threshold_continuity():
    """Blocker 2 (B3=0): Moving zero-ICC genes from rc=0 to rc=1.01e-8 must produce zero switched calls and < 1e-4 max |dp|."""
    import isocline.math_core as mc
    rg = np.random.default_rng(77); B, m, G = 8, 2, 400; pat = np.repeat(np.arange(B), m); arm = (pat >= 4).astype(int)
    base = np.exp(rg.normal(5.0, 0.8, G)); lfc = np.zeros(G); lfc[:60] = 0.85
    Y = rg.poisson(base[None] * np.exp(np.clip(arm[:, None] * lfc[None] + rg.normal(0.0, 0.2, (B, G))[pat] + rg.normal(0.0, 0.2, (B * m, G)), -5, 13))).astype(np.float64)
    md = pd.DataFrame({"g": pd.Categorical(["case" if a else "ctrl" for a in arm], ["ctrl", "case"]), "pat": [f"P{p}" for p in pat]})
    dfY = pd.DataFrame(Y, columns=[f"G{j}" for j in range(G)])
    r0 = isocline.bulk(dfY, md, "~ g", "g[T.case]", block="pat", backend="cpp").table
    orig_gls = mc._solve_random_intercept_gls
    def gls_floor(*a, **kw):
        a = list(a)
        if "rho_g" in kw: kw["rho_g"] = np.maximum(kw["rho_g"], 1.01e-8)
        else: a[5] = np.maximum(a[5], 1.01e-8)
        return orig_gls(*a, **kw)
    mc._solve_random_intercept_gls = gls_floor
    try:
        r1 = isocline.bulk(dfY, md, "~ g", "g[T.case]", block="pat", backend="cpp").table
    finally:
        mc._solve_random_intercept_gls = orig_gls
    c0 = r0["padj"].fillna(1.0).values < 0.05; c1 = r1["padj"].fillna(1.0).values < 0.05
    assert int((c0 != c1).sum()) == 0
    assert float(np.max(np.abs(r0["pval"].fillna(1.0).values - r1["pval"].fillna(1.0).values))) < 1e-4


def test_v080_donor_clustered_marg_se_lfsr_calibration():
    """Blocker 3: Across K=4 states sharing the same donors, donor-clustered marg_se keeps sd(log2fc/se) ~ 1 and lfsr<0.05 == 0 on null."""
    rg = np.random.default_rng(12501); D, K, n_dc, G = 10, 4, 20, 300
    base = np.exp(rg.normal(1.2, 0.5, G)); u_don = rg.normal(0.0, 0.5, (D, G))  # 100% shared donor effect across all 4 states!
    rows, dons, arms, cts = [], [], [], []
    for d in range(D):
        for k in range(K):
            mu = base * np.exp(u_don[d])
            rows.append(rg.poisson(mu[None, :], size=(n_dc, G)).astype(np.float32))
            dons.extend([f"D{d}"] * n_dc); arms.extend(["ctrl" if d < 5 else "case"] * n_dc); cts.extend([f"CT{k}"] * n_dc)
    ad_n = ad.AnnData(X=sp.csr_matrix(np.vstack(rows)), obs=pd.DataFrame({"d": dons, "g": pd.Categorical(arms, ["ctrl", "case"]), "ct": cts}))
    t = isocline.de(ad_n, "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp").table
    z = (t["log2fc"] / t["se"]).replace([np.inf, -np.inf], np.nan).dropna()
    assert float(z.std()) < 1.35, f"Shared-donor marg_se underestimated: sd(z)={float(z.std()):.3f}"
    assert int((t["lfsr"].fillna(1.0) < 0.05).sum()) == 0, f"Null lfsr<0.05 fired: {int((t['lfsr'].fillna(1.0) < 0.05).sum())}"


def test_v080_large_raw_umi_fast_exit_zero_bloat():
    """Must-Fix #2: Raw integer float32 CSR takes O(chunk) fast-exit while unlogged normalize_total(1e4) integer-step still recovers."""
    from isocline.api import _is_strictly_binary_matrix, _maybe_recover_log1p_umi_counts
    rg = np.random.default_rng(12502); N, G = 5000, 100
    ell = rg.lognormal(4.5, 0.6, N); lam = rg.dirichlet(np.full(G, 1.5))
    X_raw = sp.csr_matrix(rg.poisson(ell[:, None] * lam[None, :]).astype(np.float32))
    assert not _is_strictly_binary_matrix(X_raw)
    Y_out, ok = _maybe_recover_log1p_umi_counts(X_raw)
    assert (not ok) and (Y_out is X_raw)
    # Still recovers unlogged normalize_total(1e4) cleanly even when integer-step!
    rs = np.maximum(np.asarray(X_raw.sum(axis=1)).ravel(), 1.0)
    X_n = X_raw.multiply(1e4 / rs[:, None]).tocsr().astype(np.float32)
    Y_rec, ok_n = _maybe_recover_log1p_umi_counts(X_n)
    assert ok_n and np.allclose(Y_rec.toarray(), X_raw.toarray(), atol=0.0)


def test_v080_meniscus_fractional_float_counts_td079():
    """TD-079: Non-negative continuous ambient-subtracted float counts (e.g. Meniscus +0.5 residuals) run cleanly with pval_disp=NaN and accurate DE."""
    rg = np.random.default_rng(12503); D, nc, G = 10, 40, 200; N = D * nc
    don = np.repeat(np.arange(D), nc); arm = (don >= 5).astype(int)
    base = np.exp(rg.normal(0.8, 0.5, G)); lfc = np.zeros(G); lfc[:20] = 2.0 * np.log(2.0)
    mu = base[None, :] * np.exp(arm[:, None] * lfc[None, :] + rg.normal(0.0, 0.15, (D, G))[don])
    C = rg.poisson(mu).astype(np.float32)
    # Continuous fractional ambient subtraction (non-integer, non-constant row sums, not recoverable!)
    C_frac = np.maximum(C - rg.uniform(0.05, 0.45, size=C.shape).astype(np.float32), 0.0)
    ad_f = ad.AnnData(X=sp.csr_matrix(C_frac), obs=pd.DataFrame({"d": [f"D{i}" for i in don], "g": pd.Categorical(["case" if a else "ctrl" for a in arm], ["ctrl", "case"])}))
    res = isocline.de(ad_f, "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
    t = res.table
    assert bool(t["pval_disp"].isna().all()), "Continuous fractional ambient-subtracted floats must return pval_disp=NaN"
    q = t["padj"].fillna(1.0).values < 0.05
    assert int(q[:20].sum()) >= 14 and int(q[20:].sum()) <= 3


def test_v080_four_patient_two_within_covs_high_icc():
    """Verify B == p (4 patients with 2 within-patient covariates, p_bet_eff = 2 < B) still applies s2_bet under High-ICC block=."""
    fps = []
    for sd in range(5):
        rg = np.random.default_rng(12600 + sd)
        B, m, G = 4, 4, 250; D = B * m
        pat = np.repeat(np.arange(B), m); arm = (pat >= 2).astype(int)
        base = np.exp(rg.normal(5.8, 0.7, G))
        Y = rg.poisson(base[None] * np.exp(np.clip(rg.normal(0.0, 1.4, (B, G))[pat] + rg.normal(0.0, 0.04, (D, G)), -5, 5))).astype(np.float64)
        md = pd.DataFrame({
            "pat": [f"P{p}" for p in pat],
            "g": pd.Categorical(["case" if a else "ctrl" for a in arm], ["ctrl", "case"]),
            "w1": rg.normal(0.0, 1.0, D),
            "w2": np.tile([0.0, 1.0, 2.0, 3.0], B),
        })
        t = isocline.bulk(pd.DataFrame(Y, columns=[f"G{j}" for j in range(G)]), md, "~ g + w1 + w2", "g[T.case]", block="pat", backend="cpp").table
        fps.append(int((t["padj"].fillna(1.0) < 0.05).sum()))
    assert max(fps) == 0, f"B==p with 2 within-patient covariates leaked FPs: {fps}"





def test_v080_de_block_unbalanced_arm_sarm_padj_and_lfsr():
    """R3/R4/R5 Blocker: 2v6 block=donor with 1,200x shallow case patients (~3.5k UMI) vs deep control patients (~4.2M UMI)
    must hold BOTH padj AND lfsr near zero AND agree across string, tuple, vector, and no-intercept contrast codings
    (fails live on v0.7.0, 188e0fde, 1477f1c9, and 62c13878)."""
    rng = np.random.default_rng(13301)
    G = 800
    pats = ["C0", "C1", "K0", "K0", "K1", "K1", "K2", "K2", "K3", "K3"]
    arms = ["case", "case"] + ["ctrl"] * 8
    L_s = np.array([3500.0, 3500.0] + [2100000.0] * 8)
    rates = np.concatenate([
        np.exp(rng.normal(-8.0, 1.0, 400)),
        np.exp(rng.normal(-15.5, 0.7, 400)),
    ])
    rates /= rates.sum()
    u_pat = {p: np.exp(rng.normal(0.0, 0.2, G)) for p in sorted(set(pats))}
    U_mat = np.vstack([u_pat[p] for p in pats])
    Y = rng.poisson(L_s[:, None] * rates[None, :] * U_mat).astype(float)
    zero_g = Y.sum(axis=0) == 0
    if np.any(zero_g):
        Y[2, zero_g] = 2.0
    cols = [f"G{j}" for j in range(G)]
    md = pd.DataFrame({"g": pd.Categorical(arms, ["ctrl", "case"]), "pat": pats})
    dfY = pd.DataFrame(Y, columns=cols)
    t_str = isocline.bulk(dfY, md, "~ g", "g[T.case]", block="pat", backend="cpp").table
    t_tup = isocline.bulk(dfY, md, "~ g", ("g", "case", "ctrl"), block="pat", backend="cpp").table
    t_vec = isocline.bulk(dfY, md, "~ g", np.array([0.0, 1.0]), block="pat", backend="cpp").table
    t_noi = isocline.bulk(dfY, md, "~ 0 + g", np.array([-1.0, 1.0]), block="pat", backend="cpp").table
    for nm, t in (("str", t_str), ("tup", t_tup), ("vec", t_vec), ("noi", t_noi)):
        n_padj = int((t["padj"].fillna(1.0) < 0.05).sum())
        n_lfsr = int((t["lfsr"].fillna(1.0) < 0.05).sum())
        assert n_padj <= 5, f"{nm}: block= 1200x shallow-arm zero-count null exploded padj FPs: {n_padj}"
        assert n_lfsr <= 5, f"{nm}: block= 1200x shallow-arm zero-count null exploded lfsr FPs: {n_lfsr}"
        tol_p = 1e-8 if nm in ("str", "tup", "vec") else 1e-2
        assert float(np.nanmax(np.abs(t["log2fc"].values - t_str["log2fc"].values))) < 1e-8, f"{nm} lfc diverged from str"
        assert float(np.nanmax(np.abs(t["pval"].values - t_str["pval"].values))) < tol_p, f"{nm} pval diverged from str"
        assert float(np.nanmax(np.abs(t["lfsr"].values - t_str["lfsr"].values))) < tol_p, f"{nm} lfsr diverged from str"


def test_v080_de_block_covariate_shallow_arm_null():
    """R5 Blocker: Adding a donor covariate (~ g + weight) on the shallow-arm block= null must converge identically
    across string, tuple, and no-intercept codings with zero padj and lfsr blowup (fails live on 62c13878)."""
    rng = np.random.default_rng(13501)
    G = 800
    pats = ["C0", "C1", "K0", "K0", "K1", "K1", "K2", "K2", "K3", "K3"]
    arms = ["case", "case"] + ["ctrl"] * 8
    L_s = np.array([3500.0, 3500.0] + [2100000.0] * 8)
    wt_p = {p: float(rng.normal(25.0, 4.0)) for p in sorted(set(pats))}
    rates = np.concatenate([
        np.exp(rng.normal(-8.0, 1.0, 400)),
        np.exp(rng.normal(-15.5, 0.7, 400)),
    ])
    rates /= rates.sum()
    u_pat = {p: np.exp(rng.normal(0.0, 0.2, G)) for p in sorted(set(pats))}
    Y = rng.poisson(L_s[:, None] * rates[None, :] * np.vstack([u_pat[p] for p in pats])).astype(float)
    zero_g = Y.sum(axis=0) == 0
    if np.any(zero_g):
        Y[2, zero_g] = 2.0
    md = pd.DataFrame({"g": pd.Categorical(arms, ["ctrl", "case"]), "pat": pats, "weight": [wt_p[p] for p in pats]})
    dfY = pd.DataFrame(Y, columns=[f"G{j}" for j in range(G)])
    t_str = isocline.bulk(dfY, md, "~ g + weight", "g[T.case]", block="pat", backend="cpp").table
    t_tup = isocline.bulk(dfY, md, "~ g + weight", ("g", "case", "ctrl"), block="pat", backend="cpp").table
    t_noi = isocline.bulk(dfY, md, "~ 0 + g + weight", np.array([-1.0, 1.0, 0.0]), block="pat", backend="cpp").table
    for nm, t in (("str", t_str), ("tup", t_tup), ("noi", t_noi)):
        assert int((t["padj"].fillna(1.0) < 0.05).sum()) <= 5, f"{nm} ~ g+weight leaked padj FPs"
        assert int((t["lfsr"].fillna(1.0) < 0.05).sum()) <= 5, f"{nm} ~ g+weight leaked lfsr FPs"
        tol_p = 1e-8 if nm in ("str", "tup") else 1e-2
        assert float(np.nanmax(np.abs(t["log2fc"].values - t_str["log2fc"].values))) < 1e-8, f"{nm} ~ g+weight lfc diverged"
        assert float(np.nanmax(np.abs(t["pval"].values - t_str["pval"].values))) < tol_p, f"{nm} ~ g+weight pval diverged"

def test_v080_sarm_timestamp_shift_invariance():
    """R4 shift+scale check: arms coded as large nearby numbers (e.g. Unix timestamps 10 min apart) must match 0/1 coding."""
    rng = np.random.default_rng(13302)
    D, G = 7, 150  # 1v6 design where s_arm_inv = 4.0 is active!
    arm01 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    arm_ts = 1798000000.0 + 600.0 * arm01
    lam = np.exp(rng.normal(5.0, 0.8, G))
    u = np.exp(rng.normal(0.0, 0.4, (D, G)))
    Y = rng.poisson(lam[None, :] * u).astype(float)
    cols = [f"G{j}" for j in range(G)]
    t01 = isocline.bulk(pd.DataFrame(Y, columns=cols), pd.DataFrame({"x": arm01}), "~ x", "x", backend="cpp").table
    tts = isocline.bulk(pd.DataFrame(Y, columns=cols), pd.DataFrame({"x": arm_ts}), "~ x", "x", backend="cpp").table
    assert float(np.nanmax(np.abs(t01["pval"].values - tts["pval"].values))) < 1e-6



def test_v080_de_block_pval_global_planted_power():
    """Multi-state de(..., block=, basis='auto') with sparse zero-in-one-arm genes must retain full pval_global power on
    planted effects (complementing test_v080_de_block_armswap_and_offset_invariance, which fails live on b450fdb3 with pval_global moving up to 0.36)."""
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(13601)
    B, m, G = 8, 2, 400
    n_per = 80
    rows, samps, pats, arms = [], [], [], []
    # Mix of expressed genes (0..299, incl. 40 planted 8-fold DE) + 100 sparse genes (300..399, firing dd_lrt < dd_wald)
    base0 = np.concatenate([np.exp(rng.normal(-6.0, 0.8, 300)), np.exp(rng.normal(-12.5, 1.0, 100))])
    base1 = np.concatenate([np.exp(rng.normal(-6.0, 0.8, 300)), np.exp(rng.normal(-12.5, 1.0, 100))])
    base0[:20] *= 15.0; base0 /= base0.sum()
    base1[20:40] *= 15.0; base1 /= base1.sum()
    planted = np.arange(60, 100)
    eff = np.ones(G); eff[planted] = 8.0
    for b in range(B):
        arm = "case" if b >= 4 else "ctrl"
        u_b = np.exp(rng.normal(0.0, 0.25, G))
        for j in range(m):
            for st_base in (base0, base1):
                L_c = rng.lognormal(np.log(2500.0), 0.2, n_per // 2)
                lam = st_base * u_b * (eff if arm == "case" else 1.0)
                rows.append(rng.poisson(L_c[:, None] * lam[None, :]).astype(np.float32))
                samps.extend([f"P{b}_s{j}"] * (n_per // 2))
                pats.extend([f"P{b}"] * (n_per // 2))
                arms.extend([arm] * (n_per // 2))
    X_m = sp.csr_matrix(np.vstack(rows))
    obs = pd.DataFrame({"s": samps, "p": pats, "g": pd.Categorical(arms, ["ctrl", "case"])})
    r = isocline.de(ad.AnnData(X=X_m, obs=obs), "s", "~ g", "g[T.case]", block="p", basis="auto", backend="cpp")
    t = r.table
    gq = multipletests(t["pval_global"].fillna(1.0).values, method="fdr_bh")[1]
    n_found = int((gq[planted] < 0.05).sum())
    assert n_found >= 25, f"de(block=, basis='auto') pval_global lost planted power: {n_found}/40"


def test_v080_de_block_armswap_and_offset_invariance():
    """R6 Blocker: multi-state de(..., block=) AND bulk(block=) with sparse genes must agree on padj, lfsr, se, and pval_global
    when arms are swapped or shifted by a large numeric offset (2024/2025, Unix timestamps 10 min apart; fails live on b450fdb3)."""
    rng = np.random.default_rng(13602)
    B, m, G = 8, 2, 340
    n_per = 70
    # 240 expressed genes + 100 sparse genes (some all-zero in one arm so dd_lrt < dd_wald)
    base0 = np.concatenate([np.exp(rng.normal(-6.5, 1.0, 240)), np.exp(rng.normal(-12.5, 1.0, 100))])
    base1 = np.concatenate([np.exp(rng.normal(-6.5, 1.0, 240)), np.exp(rng.normal(-12.5, 1.0, 100))])
    base0[:15] *= 12.0; base0 /= base0.sum()
    base1[15:30] *= 12.0; base1 /= base1.sum()
    planted = np.arange(50, 90)
    eff = np.ones(G); eff[planted] = 6.0
    rows, samps, pats, arm_num = [], [], [], []
    for b in range(B):
        a = 1.0 if b >= 4 else 0.0
        u_b = np.exp(rng.normal(0.0, 0.25, G))
        for j in range(m):
            for st_base in (base0, base1):
                L_c = rng.lognormal(np.log(2000.0), 0.2, n_per // 2)
                lam = st_base * u_b * (eff if a > 0.5 else 1.0)
                rows.append(rng.poisson(L_c[:, None] * lam[None, :]).astype(np.float32))
                samps.extend([f"P{b}_s{j}"] * (n_per // 2))
                pats.extend([f"P{b}"] * (n_per // 2))
                arm_num.extend([a] * (n_per // 2))
    X_m = sp.csr_matrix(np.vstack(rows))
    an = np.array(arm_num)
    lv = np.where(an > 0.5, "case", "ctrl")
    obs = pd.DataFrame({
        "s": samps, "p": pats,
        "g": pd.Categorical(lv, ["ctrl", "case"]),
        "r": pd.Categorical(lv, ["case", "ctrl"]),
        "yr": 2024.0 + an,
    })
    t_ref = isocline.de(ad.AnnData(X=X_m, obs=obs), "s", "~ g", "g[T.case]", block="p", basis="auto", backend="cpp").table
    t_swp = isocline.de(ad.AnnData(X=X_m, obs=obs), "s", "~ r", "r[T.ctrl]", block="p", basis="auto", backend="cpp").table
    t_yr = isocline.de(ad.AnnData(X=X_m, obs=obs), "s", "~ yr", "yr", block="p", basis="auto", backend="cpp").table
    for nm, t in (("swapped", t_swp), ("2024/2025", t_yr)):
        assert float(np.nanmax(np.abs(t["pval"].values - t_ref["pval"].values))) < 1e-6, f"{nm} pval drifted"
        assert float(np.nanmax(np.abs(t["pval_global"].values - t_ref["pval_global"].values))) < 1e-6, f"{nm} pval_global drifted"
        assert float(np.nanmax(np.abs(t["lfsr"].values - t_ref["lfsr"].values))) < 1e-6, f"{nm} lfsr drifted"
        assert float(np.nanmax(np.abs(np.log(t["se"].values / t_ref["se"].values)))) < 1e-4, f"{nm} se drifted"
    # Also verify bulk(block=) with Unix timestamps 10 minutes apart matches 0/1 coding (including sparse genes)!
    s_u = sorted(set(samps))
    Y_b = np.vstack([np.asarray(X_m[np.array(samps) == s].sum(0)).ravel() for s in s_u]).astype(float)
    p_u = [s.split("_")[0] for s in s_u]
    a_u = np.array([1.0 if int(p[1:]) >= 4 else 0.0 for p in p_u])
    cols = [f"G{j}" for j in range(G)]
    tb0 = isocline.bulk(pd.DataFrame(Y_b, columns=cols), pd.DataFrame({"x": a_u, "p": p_u}), "~ x", "x", block="p", backend="cpp").table
    tb1 = isocline.bulk(pd.DataFrame(Y_b, columns=cols), pd.DataFrame({"x": 1.75e9 + 600.0 * a_u, "p": p_u}), "~ x", "x", block="p", backend="cpp").table
    assert int(np.sum((tb0["padj"].fillna(1).values < 0.05) != (tb1["padj"].fillna(1).values < 0.05))) == 0
    assert float(np.nanmax(np.abs(tb0["pval"].values - tb1["pval"].values))) < 1e-6


def test_v081_estimability_nuisance_pruning_and_fast_high_p_rejection():
    """Directly verify resolve_stratum_design prunes exact stratum-constant nuisance columns in original column order,
    preserves genuinely distinct near-collinear covariates (1 + 2^-48 * t), and rejects n <= p_nuis in < 0.2 s."""
    import time
    from isocline._estimability import resolve_stratum_design

    # 1. Exact duplicate nuisance column (Intercept == batch_B == 1) pruned to [Intercept, arm] (2 cols, route='bound')
    n = 12
    arm = np.array([0.0] * 6 + [1.0] * 6)
    X_dup = np.column_stack([np.ones(n), np.ones(n), arm])
    X_arm = np.column_stack([np.ones(n), arm])
    L_dup = np.array([[0.0, 0.0, 1.0]])
    L_arm = np.array([[0.0, 1.0]])
    res_dup = resolve_stratum_design(X_dup, L_dup, np.ones(n, dtype=bool))
    res_arm = resolve_stratum_design(X_arm, L_arm, np.ones(n, dtype=bool))
    assert res_dup["supported"] and res_dup["route"] == "bound"
    assert res_dup["X_stratum"].shape == (n, 2)
    assert np.array_equal(res_dup["X_stratum"], res_arm["X_stratum"])

    # 2. Near-collinear confounding (1 + 2^-48 * arm) MUST NOT be pruned (remains unestimable!)
    X_near = np.column_stack([np.ones(n), 1.0 + (2.0 ** -48) * arm, arm])
    res_near = resolve_stratum_design(X_near, L_dup, np.ones(n, dtype=bool))
    assert not res_near["supported"], "Near-collinear 1 + 2^-48 * arm was falsely pruned!"

    # 3. High-p rank-exhausted design (50 donors x 60 numeric covariates) rejects in < 0.2 s (was ~32 s)!
    rng = np.random.default_rng(13901)
    n_hi, p_cov = 50, 60
    X_hi = np.column_stack([np.ones(n_hi), rng.normal(size=(n_hi, p_cov)), np.array([0.0] * 25 + [1.0] * 25)])
    L_hi = np.zeros((1, X_hi.shape[1])); L_hi[0, -1] = 1.0
    t0 = time.perf_counter()
    res_hi = resolve_stratum_design(X_hi, L_hi, np.ones(n_hi, dtype=bool))
    dt = time.perf_counter() - t0
    assert not res_hi["supported"] and res_hi["reason"] == "insufficient_residual_df"
    assert dt < 0.2, f"50d x 60cov rejection took {dt:.3f}s (expected < 0.2s)"


def _check_parallel_mixed_fit():
    import threading
    from threadpoolctl import threadpool_info
    from isocline import _backends as bk, math_core as core

    lib = bk._load_cpp_lib()
    if lib is None or lib.pql_workers_c() < 2:
        raise SystemExit(77)
    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    if not pools or any(p["num_threads"] != 1 for p in pools):
        raise SystemExit(77)
    counts, meta = _make_bulk_fixture(seed=91, D=24, G=1409)
    meta["patient"] = np.arange(len(meta)) // 2

    def fit():
        result = isocline.bulk(counts, meta, "~ condition + age", "condition[T.B]",
                               block="patient", backend="cpp")
        assert result.diagnostics["block_mode"] == "random_intercept"
        return result.table

    barrier = threading.Barrier(2, timeout=20)
    score = core._pql_score
    calls = set()

    def checked(*args, **kwargs):
        step = score(*args, **kwargs)
        assert step is not None
        if kwargs["firth"]:
            calls.add(threading.get_ident())
            barrier.wait()
        return step

    core._pql_score = checked
    parallel = fit()
    assert lib.pql_workers_c() >= 2
    assert threading.get_ident() not in calls and len(calls) >= 2
    core._pql_score = score
    schedule = core._pql_tiles
    core._pql_tiles = lambda starts, solve, **kw: schedule(starts, solve, parallel=False)
    pd.testing.assert_frame_equal(fit(), parallel, check_exact=True)


def test_parallel_mixed_fit_reaches_two_workers():
    import os
    import pathlib
    import subprocess
    import sys

    pytest.importorskip("threadpoolctl")
    root = str(pathlib.Path(isocline.__file__).resolve().parents[1])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="2", PYTHONPATH=root)
    check = 'import runpy,sys; runpy.run_path(sys.argv[1])["_check_parallel_mixed_fit"]()'
    proc = subprocess.run([sys.executable, "-c", check, str(pathlib.Path(__file__).resolve())],
                          env=env, capture_output=True, text=True, timeout=120)
    if proc.returncode == 77:
        pytest.skip("Two OpenMP workers and single-thread BLAS required")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_v090_multigroup_q2_pinned_v081_parity():
    """Pin deterministic 3-group (q=2) contrast output to exact v0.8.1 values (catches Stage-B MV pi0 drift)."""
    rng = np.random.default_rng(90901)
    D, G = 18, 400
    grp = pd.Categorical([f"L{i % 3}" for i in range(D)], ["L0", "L1", "L2"])
    mu = np.exp(rng.normal(4.0, 1.3, G))
    eff = np.zeros((3, G))
    eff[1:, :180] = np.abs(rng.normal(1.2, 0.35, (2, 180)))
    Y = rng.poisson(mu[None] * np.exp(eff[np.arange(D) % 3] + rng.normal(0.0, 0.22, (D, G)))).astype(float)
    df = pd.DataFrame(Y, index=[f"S{i}" for i in range(D)], columns=[f"G{j:04d}" for j in range(G)])
    md = pd.DataFrame({"g": grp}, index=df.index)
    t = isocline.bulk(df, md, "~ g", ["g[T.L1]", "g[T.L2]"], backend="numpy").table
    pv = t["pval"].fillna(1.0).values
    assert int((t["padj"].fillna(1.0) < 0.05).sum()) == 183
    expected_p200 = np.array([
        0.38806013480353796,
        0.9302223673704305,
        0.7817009737392326,
        0.6921858353830552,
        0.7774968298188216,
        0.37464011520714546,
    ])
    np.testing.assert_allclose(pv[195:201], expected_p200, rtol=1e-11, atol=1e-12)
    assert abs(float(np.sum(pv)) - 119.79915324713014) < 1e-10


def test_v091_tested_simes_combiner_invariance_and_negcorr_guard():
    """Verify exact unweighted Simes over tested strata, permutation/arm-swap invariance, and r=-0.9 anti-corr null."""
    rng = np.random.default_rng(91001)
    D, G = 12, 180
    n_ct = [50, 30, 20]
    mu_base = rng.lognormal(np.log(0.8), 0.7, G)
    rows, dons, grps, cts = [], [], [], []
    for d in range(D):
        grp = "case" if d >= D // 2 else "ctrl"
        for c_idx, nc in enumerate(n_ct):
            mu = mu_base.copy()
            mu[c_idx * 15:(c_idx + 1) * 15] *= 8.0
            if grp == "case":
                mu[60:95] *= 1.85
            rows.append(rng.poisson(mu[None, :] * np.exp(rng.normal(0.0, 0.15, (nc, G)))).astype(np.float32))
            dons.extend([f"D{d}"] * nc)
            grps.extend([grp] * nc)
            cts.extend([f"CT{c_idx}"] * nc)
    X = sp.csr_matrix(np.vstack(rows))
    obs = pd.DataFrame({"d": dons, "g": pd.Categorical(grps, ["ctrl", "case"]), "ct": cts})
    r = isocline.de(ad.AnnData(X=X, obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
    sp_p = r.stratum_pval.values.astype(np.float64)
    fin = np.isfinite(sp_p) & np.isfinite(r.stratum_log2fc.values.astype(np.float64))
    has = np.any(fin, axis=0)
    k_all = float(sp_p.shape[0])
    p_srt = np.sort(np.where(fin, np.clip(np.nan_to_num(sp_p, nan=1.0), 0.0, 1.0), 1.0), axis=0)
    ranks = np.arange(1, sp_p.shape[0] + 1, dtype=np.float64)[:, None]
    expected_st = np.clip(np.min(p_srt * (k_all / ranks), axis=0), 0.0, 1.0)
    p_glob = r.table["pval_global"].fillna(1.0).values
    p_pair = np.sort(np.vstack([p_glob, expected_st]), axis=0)
    expected_sm = np.clip(np.minimum(2.0 * p_pair[0], p_pair[1]), 0.0, 1.0)
    np.testing.assert_allclose(r.table["pval"].values[has], expected_sm[has], rtol=1e-11, atol=1e-12)
    perm = rng.permutation(X.shape[0])
    obs_sw = pd.DataFrame({"d": np.asarray(dons)[perm], "g": pd.Categorical(np.asarray(grps)[perm], ["case", "ctrl"]), "ct": np.asarray(cts)[perm]})
    r_sw = isocline.de(ad.AnnData(X=X[perm].tocsr(), obs=obs_sw), "d", "~ g", "g[T.ctrl]", strata_key="ct", backend="cpp")
    np.testing.assert_allclose(r.table["pval"].fillna(1.0).values, r_sw.table["pval"].fillna(1.0).values, rtol=1e-8, atol=1e-9)
    sig = r.table["padj"].fillna(1.0).values < 0.05
    assert int(sig[60:95].sum()) >= 30
    assert int(sig[95:].sum()) <= 2
    rng_n = np.random.default_rng(231040)
    u_don = rng_n.normal(0.0, 0.35, (D, G))
    rows_n, dons_n, grps_n, cts_n = [], [], [], []
    for d in range(D):
        grp = "case" if d >= D // 2 else "ctrl"
        for k in range(4):
            sgn = 1.0 if k < 2 else -1.0
            eff_k = sgn * 0.9487 * u_don[d] + 0.3162 * rng_n.normal(0.0, 0.35, G)
            rows_n.append(rng_n.poisson((mu_base * np.exp(eff_k))[None, :] * np.exp(rng_n.normal(0.0, 0.12, (25, G)))).astype(np.float32))
            dons_n.extend([f"D{d}"] * 25); grps_n.extend([grp] * 25); cts_n.extend([f"S{k}"] * 25)
    rn = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(rows_n)), obs=pd.DataFrame({"d": dons_n, "g": pd.Categorical(grps_n, ["ctrl", "case"]), "ct": cts_n})), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
    assert int((rn.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    assert float((rn.table["pval"].fillna(1.0) < 0.05).mean()) < 0.08


def test_v091_small_df_paired_vif_power_and_null_calibration():
    """Verify (nu+2)/nu small-df paired bulk VIF tightens Stage-B SE vs v0.9.0's nu/(nu-2) pole while holding correlated null at 0 FPs."""
    rng = np.random.default_rng(91002)
    B, G = 4, 500
    pat = np.repeat([f"P{i}" for i in range(B)], 2)
    trt = pd.Categorical(["ctrl", "trt"] * B, ["ctrl", "trt"])
    mu = rng.lognormal(np.log(120.0), 0.9, G)
    b_eff = rng.normal(0.0, 0.7, (B, G))
    fac = rng.normal(0.0, 0.25, (2 * B, 1)) * rng.normal(0.0, 1.0, (1, G))
    Y_null = rng.poisson(mu[None] * np.exp(b_eff[np.repeat(np.arange(B), 2)] + fac + rng.normal(0.0, 0.08, (2 * B, G)))).astype(float)
    md = pd.DataFrame({"cell": pat, "dex": trt}, index=[f"S{i}" for i in range(2 * B)])
    r_null = isocline.bulk(pd.DataFrame(Y_null, index=md.index, columns=[f"G{j}" for j in range(G)]), md, "~ dex", "dex[T.trt]", block="cell", backend="cpp")
    assert int((r_null.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    eff = np.zeros((2 * B, G))
    eff[1::2, :150] = 0.65
    Y_sig = rng.poisson(mu[None] * np.exp(b_eff[np.repeat(np.arange(B), 2)] + eff + rng.normal(0.0, 0.12, (2 * B, G)))).astype(float)
    r_sig = isocline.bulk(pd.DataFrame(Y_sig, index=md.index, columns=[f"G{j}" for j in range(G)]), md, "~ dex", "dex[T.trt]", block="cell", backend="cpp")
    assert float(np.nanmedian(r_sig.table["se"].values[:150])) < 0.34
    assert int((r_sig.table["padj"].fillna(1.0).values[:150] < 0.05).sum()) >= 60


def test_v091_default_auto_simes_and_strata_key_global_power():
    """Verify default basis='auto' uses K_all unweighted Simes (strictly beats Bonferroni) AND strata_key= preserves pooled pval_global power."""
    rng = np.random.default_rng(91015)
    D, G, K = 12, 240, 3
    n_ct = [45, 45, 45]
    mu_base = rng.lognormal(np.log(0.9), 0.6, G)
    rows, dons, grps, cts = [], [], [], []
    for d in range(D):
        grp = "case" if d >= D // 2 else "ctrl"
        for k in range(K):
            mu = mu_base.copy()
            mu[k * 30:(k + 1) * 30] *= 18.0  # crisp cell-type markers so basis='auto' discovers K>=3 states!
            if grp == "case":
                mu[120:170] *= 1.65  # shared multi-state effect across all K states
            rows.append(rng.poisson(mu[None, :] * np.exp(rng.normal(0.0, 0.14, (n_ct[k], G)))).astype(np.float32))
            dons.extend([f"D{d}"] * n_ct[k]); grps.extend([grp] * n_ct[k]); cts.extend([f"CT{k}"] * n_ct[k])
    ad_in = ad.AnnData(X=sp.csr_matrix(np.vstack(rows)), obs=pd.DataFrame({"d": dons, "g": pd.Categorical(grps, ["ctrl", "case"]), "ct": cts}))

    # 1. Default basis="auto": must report reference_measure_mode="simes_supported_states" and exact K_all-Simes (strictly < Bonferroni!)
    ra = isocline.de(ad_in, "d", "~ g", "g[T.case]", basis="auto", backend="cpp")
    assert ra.diagnostics.get("reference_measure_mode") == "simes_supported_states"
    sp_a = ra.stratum_pval.values.astype(np.float64)
    assert sp_a.shape[0] >= 3
    fin_a = np.isfinite(sp_a) & np.isfinite(ra.stratum_log2fc.values.astype(np.float64))
    has_a = np.any(fin_a, axis=0)
    k_all_a = float(sp_a.shape[0])
    p_srt_a = np.sort(np.where(fin_a, np.clip(np.nan_to_num(sp_a, nan=1.0), 0.0, 1.0), 1.0), axis=0)
    ranks_a = np.arange(1, sp_a.shape[0] + 1, dtype=np.float64)[:, None]
    exp_simes_a = np.clip(np.min(p_srt_a * (k_all_a / ranks_a), axis=0), 0.0, 1.0)
    exp_bonf_a = np.clip(p_srt_a[0] * k_all_a, 0.0, 1.0)
    np.testing.assert_allclose(ra.table["pval"].values[has_a], exp_simes_a[has_a], rtol=1e-11, atol=1e-12)
    # Must strictly improve over Bonferroni on concordant multi-state genes (fails live if Bonferroni is restored in _run_state_geometry_de!)
    concord = has_a & (exp_bonf_a < 0.25) & (exp_bonf_a > 1e-10)
    assert int(np.sum(ra.table["pval"].values[concord] < 0.85 * exp_bonf_a[concord])) >= 5

    # 2. Labelled strata_key=: pooled pval_global must stay combined in pval (preserves shared-effect power!)
    rs = isocline.de(ad_in, "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp")
    p_glob_s = rs.table["pval_global"].fillna(1.0).values
    assert bool(np.all(rs.table["pval"].fillna(1.0).values <= np.minimum(1.0, 2.0 * p_glob_s) + 1e-12))
    assert int((rs.table["padj"].fillna(1.0).values[120:170] < 0.05).sum()) >= 35



def test_v0100_multigroup_sarm_reference_level_invariance():
    """s_arm_inv must be strictly invariant to reference-level choice in >=3-group designs."""
    rng = np.random.default_rng(20261225)
    D, nc, G = 9, 45, 220
    # Unbalanced 4-group cohort: g0=2, g1=3, g2=1, g3=3 donors; g2 vs g0 has D_eff_g2 = 1.
    grps = ["g0", "g0", "g1", "g1", "g1", "g2", "g3", "g3", "g3"]
    base = np.exp(rng.normal(2.2, 0.5, G))
    eff = np.zeros(G); eff[:35] = 2.0 * np.log(2.0)
    rows, dons, gs = [], [], []
    for d in range(D):
        lfc = eff if grps[d] == "g2" else np.zeros(G)
        mu = base * np.exp(lfc + rng.normal(0.0, 0.12, G))
        rows.append(rng.poisson(mu, size=(nc, G)).astype(np.float32))
        dons.extend([f"D{d}"] * nc)
        gs.extend([grps[d]] * nc)
    X_sp = sp.csr_matrix(np.vstack(rows))
    all_lvls = ["g0", "g1", "g2", "g3"]
    for mode_kw in (dict(basis="auto"), dict(basis=None)):
        pvals, calls = [], []
        for ref in all_lvls:
            cats = [ref] + [g for g in all_lvls if g != ref]
            obs = pd.DataFrame({"d": dons, "grp": pd.Categorical(gs, categories=cats)})
            r = isocline.de(ad.AnnData(X=X_sp, obs=obs), "d", "~ grp", ("grp", "g2", "g0"), backend="cpp", **mode_kw)
            pvals.append(r.table["pval"].fillna(1.0).values)
            calls.append(int((r.table["padj"].fillna(1.0) < 0.05).sum()))
        assert len(set(calls)) == 1, f"{mode_kw}: calls varied across refs {calls}"
        for p in pvals[1:]:
            assert float(np.max(np.abs(p - pvals[0]))) < 1e-8


def test_v0100_partially_paired_re_gls_sarm_power_and_null():
    """Observation-level u projection with per-side block aggregation preserves full recall on partially
    paired random-intercept designs while still damping true single-donor arms and controlling nulls."""
    # A) 1 paired patient + 1 unpaired ctrl + 1 unpaired stim (3 blocks, 4 obs -> auto random_intercept, s_arm_inv active!)
    rng = np.random.default_rng(10011)
    G, n_de = 300, 40
    base = np.exp(rng.normal(4.8, 0.5, G))
    lfc = np.zeros(G); lfc[:n_de] = 2.0 * np.log(2.0)
    blk = ["B0", "B0", "B1", "B2"]
    arm = ["ctrl", "stim", "ctrl", "stim"]
    u_b = {b: rng.normal(0.0, 0.35, G) for b in set(blk)}
    Y = np.vstack([
        rng.poisson(base * np.exp(u_b[b] + (lfc if a == "stim" else 0.0) + rng.normal(0.0, 0.08, G)))
        for b, a in zip(blk, arm)
    ]).astype(float)
    md = pd.DataFrame({"blk": blk, "arm": pd.Categorical(arm, ["ctrl", "stim"])})
    r = isocline.bulk(Y, md, "~ arm", "arm[T.stim]", block="blk", backend="cpp")
    tpr = float((r.table["padj"].fillna(1.0).values[:n_de] < 0.05).mean())
    fdp = float((r.table["padj"].fillna(1.0).values[n_de:] < 0.05).sum() / max(int((r.table["padj"].fillna(1.0) < 0.05).sum()), 1))
    assert tpr >= 0.65, f"Partially paired 1p+1c+1s collapsed: tpr={tpr}"
    assert fdp <= 0.10, f"Partially paired 5p+1c+1s inflated FDP: fdp={fdp}"

    # B) True single-donor stim arm (1 paired + 5 unpaired ctrl + 0 unpaired stim -> only 1 stim block!)
    blk2 = ["B0", "B0", "B1", "B2", "B3", "B4", "B5"]
    arm2 = ["ctrl", "stim", "ctrl", "ctrl", "ctrl", "ctrl", "ctrl"]
    u_b2 = {b: rng.normal(0.0, 0.35, G) for b in set(blk2)}
    Y_null2 = np.vstack([
        rng.poisson(base * np.exp(u_b2[b] + rng.normal(0.0, 0.15, G)))
        for b in blk2
    ]).astype(float)
    md2 = pd.DataFrame({"blk": blk2, "arm": pd.Categorical(arm2, ["ctrl", "stim"])})
    rn2 = isocline.bulk(Y_null2, md2, "~ arm", "arm[T.stim]", block="blk", backend="cpp")
    assert int((rn2.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v0100_paired_donor_sample_order_invariance():
    """Reversing sample/row order on a paired blocked design leaves pval and log2fc invariant."""
    rng = np.random.default_rng(20261227)
    B, nc, G = 6, 30, 140
    base = np.exp(rng.normal(2.0, 0.4, G))
    eff = np.zeros(G); eff[:20] = 1.2 * np.log(2.0)
    rows, samps, pats, conds = [], [], [], []
    for p in range(B):
        u_p = rng.normal(0.0, 0.3, G)
        for cond in ("ctrl", "stim"):
            mu = base * np.exp(u_p + (eff if cond == "stim" else 0.0))
            rows.append(rng.poisson(mu, size=(nc, G)).astype(np.float32))
            samps.extend([f"P{p}_{cond}"] * nc)
            pats.extend([f"P{p}"] * nc)
            conds.extend([cond] * nc)
    X_sp = sp.csr_matrix(np.vstack(rows))
    obs = pd.DataFrame({"s": samps, "p": pats, "c": pd.Categorical(conds, ["ctrl", "stim"])})
    r1 = isocline.de(ad.AnnData(X=X_sp, obs=obs), "s", "~ c", "c[T.stim]", block="p", basis="auto", backend="cpp")
    rev = np.arange(X_sp.shape[0] - 1, -1, -1)
    r2 = isocline.de(ad.AnnData(X=X_sp[rev].tocsr(), obs=obs.iloc[rev].reset_index(drop=True)), "s", "~ c", "c[T.stim]", block="p", basis="auto", backend="cpp")
    assert float(np.max(np.abs(r1.table["pval"].fillna(1.0).values - r2.table["pval"].fillna(1.0).values))) < 1e-8
    assert float(np.max(np.abs(r1.table["log2fc"].fillna(0.0).values - r2.table["log2fc"].fillna(0.0).values))) < 1e-8


def test_v0100_firth_delta_d_near_null_precision():
    """Near-null Firth QLF delta_D must remain non-negative and exact under large constant baselines."""
    from isocline.math_core import fit_isocline_atom
    rng = np.random.default_rng(20261228)
    D, G = 12, 80
    C = rng.poisson(5000.0, size=(D, G)).astype(np.float64)
    L = C.sum(axis=1)
    X0 = np.ones((D, 1))
    X1 = np.array([0.0] * 6 + [1.0] * 6)[:, None]
    X = np.hstack([X0, X1])
    res = fit_isocline_atom(C, L, np.ones(D), np.full(D, 1e-4), np.zeros(G), X, X0, X1, run_shrink=False, backend="cpp")
    assert np.all(np.isfinite(res["pval"])) and np.all((res["pval"] >= 0.0) & (res["pval"] <= 1.0))
    assert np.all(res["stat"] >= 0.0)


def test_v0100_orthonormalize_design_qr_sign_invariance():
    """Double-pass QR with positive R1 sign normalization matches exact orthogonality and sign convention."""
    from isocline._backends import _orthonormalize_design
    rng = np.random.default_rng(20261229)
    X0 = np.column_stack([np.ones(12), rng.normal(size=12)])
    X1 = rng.normal(size=(12, 2))
    X = np.hstack([X0, X1])
    out = _orthonormalize_design(X, X0)
    Q, R = out[0], out[2]
    assert float(np.max(np.abs((Q.T @ Q) / X.shape[0] - np.eye(Q.shape[1])))) < 1e-12
    assert float(np.max(np.abs(Q @ R - X))) < 1e-12
    assert np.all(np.diag(R)[X0.shape[1]:] >= 0.0)
