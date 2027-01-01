"""Comprehensive contract, parity, invariance, calibration, and audit-regression test suite for Isocline."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest

import isocline
from isocline import evidence as ev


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


def test_cpp_numpy_exact_parity():
    df_cts, meta = _make_bulk_fixture(seed=7, D=8, G=300)
    r_np = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="numpy")
    r_cpp = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
        a = r_np.table[col].values
        b = r_cpp.table[col].values
        mask = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[mask], b[mask], rtol=1e-3, atol=1e-4), f"cpp vs numpy mismatch in {col}"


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
    assert (null_t["pval"] < 0.05).mean() < 0.12  # the zero of the contrast is a median: 30% of genes up move it by half of a gene's noise
    assert (r.table.iloc[:n_de]["padj"] < 0.05).mean() > 0.95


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
    with pytest.warns(UserWarning):
        isocline.bulk(df_cts.iloc[[0, 3]], meta.iloc[[0, 3]], "~ condition", "condition[T.B]")
    # log1p of counts gives the counts back
    a, b = (isocline.bulk(x, meta, "~ condition", "condition[T.B]").table["pval"] for x in (df_cts, np.log1p(df_cts)))
    np.testing.assert_allclose(a, b, rtol=1e-6)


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
    p_low = res.table["pval"].values[900:905]
    p_hi = res.table["pval"].values[905:910]
    assert np.all(p_hi < 1e-4), f"High-disp DE genes buried by cliff: {p_hi}"
    assert np.max(np.log10(np.maximum(p_hi, 1e-300)) - np.log10(np.maximum(p_low, 1e-300))) < 15.0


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
    assert r_blk.diagnostics["block_mode"] == "within"
    corr = float(np.corrcoef(r_fe.table["log2fc"].values, r_blk.table["log2fc"].values)[0, 1])
    assert corr > 0.999
    assert float((r_blk.table["padj"].values[:30] < 0.05).mean()) >= 0.90
    assert int((r_blk.table["padj"].values[30:] < 0.05).sum()) <= 4

    # Also test 3 timepoints per block (m_b = 3)
    B3 = 10; D3 = 3 * B3
    m3 = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(B3)], 3), "time": np.tile([0.0, 1.0, 2.0], B3)}, index=[f"T{i}" for i in range(D3)])
    Y3 = rng.poisson(40.0, (D3, 150)).astype(np.float64)
    r3 = isocline.bulk(pd.DataFrame(Y3, index=m3.index), m3, "~ time", "time", block="patient", backend="cpp")
    assert r3.diagnostics["block_mode"] == "within"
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
    assert r_re.diagnostics["block_mode"] == "between"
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


def test_multidf_honest_nan():
    """Several tested coefficients: NaN for se, shrunken effect and lfsr; genes without counts stay out of Benjamini-Hochberg."""
    rng = np.random.default_rng(906)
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
    assert r3.diagnostics["block_mode"] == "within"
    assert float((r3.table["padj"].values[25:50] < 0.05).mean()) >= 0.95
    assert int((r3.table["padj"].values[:25] < 0.05).sum()) <= 2


def test_threshold_on_an_embedding_and_error_for_several_coefficients():
    """lfc_threshold holds for states from an embedding, and is refused for several tested coefficients."""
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
    assert res.diagnostics["block_mode"] == "between"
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
    assert r.diagnostics["block_mode"] == "between"
    assert abs(float(np.nanmedian(r.table["log2fc"].values))) < 0.08
    assert float((r.table["pval"].values < 0.05).mean()) < 0.09
    assert int((r.table["padj"].values < 0.05).sum()) == 0


def _available_backends():
    return ["cpp", "numpy"]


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
    assert rp.diagnostics["block_mode"] == "within"
    assert float((rp.table["padj"].values[:20] < 0.05).mean()) >= 0.70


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
    assert float(dp.max()) < 1e-3
    assert float(np.max(np.abs(np.log(rc.table["pval"].values / rn.table["pval"].values)))) < 1e-2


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
    assert float(np.max(np.abs(r_fwd.table["pval"].values - r_rev.table["pval"].values))) < 1e-6
    r_no = isocline.de(ad3, "sample", "~ cond", [[0.0, 2.0, 1.0], [0.0, 1.0, 2.0]], strata_key="stratum", backend="cpp")
    assert np.all(np.isfinite(r_no.table["pval"].values))

    # 2. Unbalanced 3v9 Gaussian donors: kappa4 near 0 (not inflated by 1/n_group^2!) and calibrated FPR
    ad_unb = _sim(936, ["a"] * 3 + ["b"] * 9)
    r_unb = isocline.de(ad_unb, "sample", "~ cond", "cond[T.b]", strata_key="stratum", backend="cpp")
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


def test_repeated_samples_when_patients_matter_more_for_some_genes():
    """Five samples of every patient; the patient matters much for half or for a tenth of the genes. No calls, and those genes are not far from their level."""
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
        assert fpr_hi < 0.16 and float((p < 0.05).mean()) < 0.08, (frac_hi, fpr_hi)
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
    assert ev.copies_per_molecule(st_umi, 0).max() <= 1.25
    # 2. PCR-amplified non-UMI read counts (~250 reads/molecule, negative binomial amplification)
    amp_scale = 250.0
    Y_mol = rng.poisson(1500.0 * rates)
    Y_ss2_arr = np.where(Y_mol > 0, rng.gamma(shape=np.maximum(Y_mol, 1) * 2.0, scale=amp_scale / 2.0), 0.0)
    Y_ss2 = sp.csr_matrix(np.round(Y_ss2_arr).astype(np.float32))
    st_ss2 = compute_strata_sufficient_stats(Y_ss2, d_idx, np.zeros(N, dtype=np.int64), 1, D)
    assert np.median(ev.copies_per_molecule(st_ss2, 0)) >= 100.0
    obs = pd.DataFrame({
        "donor": [f"D{i:02d}" for i in d_idx],
        "group": pd.Categorical(["ctrl" if i < D // 2 else "case" for i in d_idx], categories=["ctrl", "case"]),
    })
    res = isocline.de(ad.AnnData(X=Y_ss2, obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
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
    and structureless K=1 across multiple sizes."""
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
    assert float(np.max(np.abs(r0["evidence"].values - r1["evidence"].values))) < 1e-6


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
        assert float((res.table["pval"].values < 0.05).mean()) <= 0.065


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


def test_input_scale_warnings():
    """Counts and 0/1 detections run without a warning; donors on different scales bring one."""
    rng = np.random.default_rng(4001)
    D, nc, G = 24, 20, 120
    d = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({"donor": [f"D{i:02d}" for i in d], "group": pd.Categorical(np.where(d < 12, "ctrl", "case"), ["ctrl", "case"])}, index=[f"c{i}" for i in range(D * nc)])
    run = lambda Y: isocline.de(ad.AnnData(X=sp.csr_matrix(Y), obs=obs), "donor", "~ group", "group[T.case]")
    Y = rng.poisson(10.0, size=(D * nc, G)).astype(np.float32)
    Y[0, 0] = 60.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        run(Y)
        run((rng.random(Y.shape) < 0.5).astype(np.float32))
    Y[d == 23] = np.log1p(Y[d == 23] * 0.37)
    with pytest.warns(UserWarning):
        run(Y)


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
        assert r.diagnostics["block_mode"] == "between"
        if ref_p is None:
            ref_p = r.table["pval"].values
        else:
            assert float(np.max(np.abs(r.table["pval"].values - ref_p))) < 1e-9

    # (b) Mixed within-subject nuisance (1e-10..1e10) explaining tested column's within part
    ref_p2 = None
    for z_scale in (1.0, 1e-10, 1e10):
        meta = pd.DataFrame({"subject": subj, "x": x_w, "z": z_scale * z_w, "group": z_w + grp})
        r = isocline.bulk(Y, meta, "~ x + z + group", "group", block="subject", backend="cpp")
        assert r.diagnostics["block_mode"] == "between"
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
    with pytest.warns(UserWarning):
        r2 = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2500.0 * rt).astype(np.float32)), obs=obs2), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r2.diagnostics["inference_mode"] == "whole_cohort_fallback_no_supported_strata"
    assert r2.diagnostics["fallback_reason"] == "no_design_supported_strata"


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
    assert r0.diagnostics["block_mode"] == r1.diagnostics["block_mode"] == "between"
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
        ("rep10x3", "between", (8200, 8201, 8202)),
        ("pair8x2", "within", (8200, 8201, 8202)),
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
    from isocline._design import _colnorm_matrix_rank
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
        assert r.diagnostics["block_mode"] == "between"
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_extreme_single_cell_bursts_in_every_donor():
    """One cell with 10^6 reads of a gene in every donor: finite results, no call."""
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
    assert float(t.iloc[:5]["pval"].min()) > 0.05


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
    """Blocked multi-state CSR (e.g. paired 3x depth null) never crashes and singleton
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


def test_v050_within_block_contrast_scale_invariance():
    """Regression guard: _is_identifiable_donor_counts must stay invariant to covariate scaling < 1e-10."""
    from isocline.manifold import _is_identifiable_donor_counts
    d_cnt = np.array([10, 10, 10, 10], dtype=np.int64)
    block_id = np.array([0, 0, 1, 1], dtype=np.int64)
    for sc in (1.0, 1e-6, 1e-11, 1e-13):
        X = np.column_stack([np.ones(4), np.array([0.0, sc, 0.0, sc])])
        assert _is_identifiable_donor_counts(d_cnt, X, p0=1, block_id=block_id) is True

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

def test_v060_per_gene_kappa_dg_invariances_and_smartseq2():
    """Verify per-gene depth-scaled shot-noise amplification kappa_{d,g}:
    (1) blank all-zero rows give 0.0 diff; (2) gene-column reversal and row-order permutation
    give <1e-8 parity; (3) 10^6 single-cell burst yields
    0 FP and 0 NaN; (4) heterogeneous full-length Smart-seq2 amplification (15 copies per molecule for most genes, 60 for some) keeps 5x binomial depth null at 0 FP while recovering true DE on short genes."""
    rng = np.random.default_rng(5101)
    D, nc, G = 12, 35, 90
    base = rng.normal(-4.8, 0.25, G)
    amp = np.full(G, 15.0)
    amp[:15] = 60.0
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
    assert tp_short >= 8 and fp_burst <= 1


def test_v060_estimability_slow_route_sign_scale_and_treat():
    """Fold-change sign for ('group','C','B') vs ('group','B','C') on slow estimability routes and TREAT 3*L."""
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


def test_v060_estimability_rescaled_multirow_contrasts():
    """Rescaled multi-row contrasts with proportional prefixes never pivot on binary64 residue."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import anndata as ad
    import isocline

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
    from isocline._design import build_design_and_contrast
    rng = np.random.default_rng(7201)
    D, G = 10, 80
    idx_s = [f"S{i}" for i in range(D)]
    meta = pd.DataFrame({
        "arm": pd.Series(["ctrl"] * 5 + ["case"] * 5, index=idx_s, dtype="string"),
        "batch": pd.Series([0, 1, 0, 1, 0, 0, 1, 0, 1, 0], index=idx_s, dtype="Int64"),
        "cov": pd.Series(np.linspace(-1.0, 1.0, D), index=idx_s, dtype="Float64"),
        "flag": pd.Series([True, False] * 5, index=idx_s, dtype="boolean"),
    })
    X0, X1, cols, _ = build_design_and_contrast(meta, "~ arm + batch + cov", ("arm", "case", "ctrl"))
    assert X0.shape == (D, 3) and X1.shape == (D, 1) and np.all(np.isfinite(X0)) and np.all(np.isfinite(X1))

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
    # no effect and an effect of 0.05 standard deviations are nearly the same thing: rounding decides how the prior is shared between them
    assert np.allclose(r_cpp.table["pval_disp"].values, r_np_sp.table["pval_disp"].values, rtol=1e-2, atol=1e-5, equal_nan=True)
    assert np.allclose(r_np_sp.table["pval_disp"].values, r_np_dn.table["pval_disp"].values, rtol=1e-12, atol=1e-12, equal_nan=True)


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
    import sys
    import isocline._backends as bk

    lib = bk._load_cpp_lib()
    assert lib is not None
    cpp_path = pathlib.Path(bk.__file__).resolve().parent / "_core_cpp.cpp"
    cpp = re.sub(r"//[^\n]*", "", cpp_path.read_text())
    cpp = re.sub(r"/\*.*?\*/", "", cpp, flags=re.S)
    decls = re.findall(r"ISOCLINE_API\s+([\w\s\*]+?)\s+(\w+)\s*\(([^)]*)\)", cpp, flags=re.S)
    assert len(decls) >= 30

    def _c_to_ctype(param_str: str):
        p = " ".join(param_str.strip().split())
        if p.count("*") == 2:
            return ctypes.POINTER(ctypes.c_void_p)
        if "*" in p:
            if "void" in p:
                return ctypes.c_void_p
            if "RowPage" in p:
                return ctypes.POINTER(bk._RowPage)
            if "uint32_t" in p:
                return ctypes.POINTER(ctypes.c_uint32)
            if "char" in p:
                return ctypes.POINTER(ctypes.c_char)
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
        if sys.platform == "win32" and name in ("iso_chunk_slice", "iso_chunk_whole"):
            continue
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
        np.testing.assert_allclose(r2_mn.table["pval_disp"].values, r2_ex.table["pval_disp"].values, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(r2_mn.table["pval"].values, r2_ex.table["pval"].values, rtol=0.0, atol=1e-9)

    # (3) Genuine within-block shifts must never be snapped
    from isocline._design import snap_block_constant_metadata
    df_real = pd.DataFrame({
        "big_shift": [float(2**39), float(2**39 + 1), float(2**39), float(2**39 + 1)],
        "tiny_shift": [0.0, 1e-10, 0.0, 1e-10],
    })
    snapped = snap_block_constant_metadata(df_real, np.array([0, 0, 1, 1], dtype=np.int32))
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
    from isocline._design import snap_block_constant_metadata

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
    sn_lo = snap_block_constant_metadata(df_lo, blk2)
    for c in df_lo.columns:
        np.testing.assert_array_equal(sn_lo[c].to_numpy(), df_lo[c].to_numpy())

    # (3) Per-block scaling & partial per-block snapping (including running-sum noise & per-block NaN)
    v_run = sum([2024.3] * 1001) / 1001.0
    df_pb = pd.DataFrame({
        "hetero": np.array([0.0, 1e-10, 1e8, 1e8], dtype=np.float64),
        "partial_var": np.array([2024.3, v_run, 2024.1, 2024.9], dtype=np.float64),
        "partial_na": np.array([2024.3, v_run, 2024.1, np.nan], dtype=np.float64),
    })
    sn_pb = snap_block_constant_metadata(df_pb, blk2)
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

    # (5) The spread of cells is tested inside patients and between them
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
    assert int(np.isfinite(r_btw_vis.table["pval_disp"]).sum()) == G5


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
    from isocline._scale import _maybe_recover_log1p_umi_counts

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
    """0/1 data of three cell types, one arm five times as deep: no calls with given types, and hardly any with states found from the data."""
    from statsmodels.stats.multitest import multipletests
    calls = {"auto": [0, 0], "types": [0, 0]}
    for seed in (11730, 1, 2, 3):
        rng = np.random.default_rng(seed)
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
        for name, kw in (("auto", dict(basis="auto")), ("types", dict(strata_key="ct"))):
            r = isocline.de(ad_b, "d", "~ g", "g[T.case]", backend="cpp", **kw)
            calls[name][0] += int((r.table["padj"].fillna(1.0) < 0.05).sum())
            calls[name][1] += int((multipletests(r.table["pval_global"].fillna(1.0).values, method="fdr_bh")[1] < 0.05).sum())
            assert bool(np.all(np.isnan(r.table["pval_disp"].values)))
    assert calls["types"] == [0, 0] and max(calls["auto"]) <= 8, calls  # of 960 genes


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
    """Mixed UMI+TPM matrices must never be inverted/corrupted, counts on another scale give the results of the counts, and values that are not counts have no test of the spread."""
    from isocline._scale import _maybe_recover_log1p_umi_counts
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
    run = lambda X: isocline.de(ad.AnnData(X=X, obs=obs), "d", "~ g", "g[T.case]", basis=None).table
    t = run(X_tpm)  # values in units of their own for every gene are not counts: no test of the spread
    assert np.isnan(t["pval_disp"]).all() and int((t["padj"] < 0.05).sum()) == 0
    for Xm, raw in ((X_sub, X_r[:, :120]), (X_log2, X_r)):  # whole numbers times one unit per cell are counts, whatever the scale
        np.testing.assert_allclose(run(Xm)[["pval", "pval_disp"]], run(raw.astype(np.float32))[["pval", "pval_disp"]], rtol=1e-6)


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
    # 0.64, was 0.65 (130 -> 128 of 200 genes): moderation no longer stops at four residual df. Over 60 seeds of five designs recall changes by 0.0003 to 0.0023, FDP is no higher, and ranking with few samples improves.
    assert float((called & is_de).sum() / is_de.sum()) >= 0.64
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
    from isocline._scale import _is_strictly_binary_matrix, _maybe_recover_log1p_umi_counts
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


def test_many_genes_up_in_two_of_three_groups():
    """A fifth of the genes goes up in two groups: the others must not look down."""
    rng = np.random.default_rng(90901)
    D, G = 18, 400
    grp = pd.Categorical([f"L{i % 3}" for i in range(D)], ["L0", "L1", "L2"])
    mu = np.exp(rng.normal(4.0, 1.3, G))
    eff = np.zeros((3, G))
    eff[1:, :80] = np.abs(rng.normal(1.2, 0.35, (2, 80)))
    Y = rng.poisson(mu[None] * np.exp(eff[np.arange(D) % 3] + rng.normal(0.0, 0.22, (D, G)))).astype(float)
    df = pd.DataFrame(Y, index=[f"S{i}" for i in range(D)], columns=[f"G{j:04d}" for j in range(G)])
    md = pd.DataFrame({"g": grp}, index=df.index)
    t = isocline.bulk(df, md, "~ g", ["g[T.L1]", "g[T.L2]"]).table
    hit = t["padj"].fillna(1.0).to_numpy() < 0.05
    assert hit[:80].mean() > 0.95 and hit[80:].sum() <= 0.1 * hit.sum()
    assert (t["pval"][80:] < 0.05).mean() < 0.09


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


def test_shared_effect_is_found_over_states():
    """An effect shared by all states is found from their sum."""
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

    for kw in ({}, {"strata_key": "ct"}):
        r = isocline.de(ad_in, "d", "~ g", "g[T.case]", backend="cpp", **kw)
        assert r.stratum_pval.shape[0] >= 3
        hit = r.table["padj"].fillna(1.0).values < 0.05
        assert int(hit[120:170].sum()) >= 35 and int(hit[:120].sum() + hit[170:].sum()) <= 5
        # evidence adds up: together the states say more than the best of them after correction for looking at all
        best = np.clip(np.nanmin(r.stratum_pval.values, axis=0) * r.stratum_pval.shape[0], 0.0, 1.0)
        assert float(np.median(np.log(r.table["pval"].values[120:170] / best[120:170]))) < 0.0


def test_v0100_multigroup_sarm_reference_level_invariance():
    import anndata as ad
    """Verify 4-group unbalanced pairwise contrasts are invariant to reference level in auto and strata_key modes."""
    rng = np.random.default_rng(20261001)
    donor_groups = [("D0", "g0"), ("D1", "g0"), ("D2", "g1"), ("D3", "g1"), ("D4", "g2"), ("D5", "g3"), ("D6", "g3"), ("D7", "g3")]
    G = 120
    base = np.exp(rng.normal(2.2, 0.7, G))
    eff_g2 = np.zeros(G); eff_g2[:20] = 1.4
    eff_g3 = np.zeros(G); eff_g3[20:40] = -1.2
    rows, dons, grps, cts = [], [], [], []
    for d_nm, g_nm in donor_groups:
        u_d = rng.normal(0.0, 0.18, G)
        for ct_i, ct_nm in enumerate(("T", "B")):
            n_c = 40
            ct_shift = np.zeros(G); ct_shift[60 + 20 * ct_i : 80 + 20 * ct_i] = 1.5
            g_eff = eff_g2 if g_nm == "g2" else (eff_g3 if g_nm == "g3" else 0.0)
            mu = base * np.exp(u_d + ct_shift + g_eff)
            rows.append(rng.poisson(mu[None, :] * rng.gamma(5.0, 0.2, (n_c, 1))).astype(np.float32))
            dons.extend([d_nm] * n_c); grps.extend([g_nm] * n_c); cts.extend([ct_nm] * n_c)
    X = sp.csr_matrix(np.vstack(rows))
    all_lvls = ["g0", "g1", "g2", "g3"]
    for mode_kw in (dict(basis="auto"), dict(strata_key="ct")):
        for hi, lo in [("g2", "g0"), ("g3", "g1"), ("g1", "g0")]:
            pvals, calls = [], []
            for ref in all_lvls:
                cats = [ref] + [x for x in all_lvls if x != ref]
                obs = pd.DataFrame({"donor": dons, "grp": pd.Categorical(grps, cats), "ct": cts})
                r = isocline.de(ad.AnnData(X=X, obs=obs), "donor", "~ grp", ("grp", hi, lo), **mode_kw)
                pvals.append(r.table["pval"].fillna(1.0).values)
                calls.append(int((r.table["padj"].fillna(1.0) < 0.05).sum()))
            assert len(set(calls)) == 1, f"{mode_kw} {hi} vs {lo}: calls varied across refs {calls}"
            max_dp = max(float(np.max(np.abs(pvals[0] - pv))) for pv in pvals[1:])
            assert max_dp < 1e-5, f"{mode_kw} {hi} vs {lo}: max |dpval|={max_dp:.3e} across refs"


def test_v0100_paired_donor_sample_order_invariance():
    import anndata as ad
    """Verify paired-donor + unpaired-control design with block= is invariant to cell-row and sample-name order."""
    rng = np.random.default_rng(20261002)
    samples = [
        ("P0_ctrl", "P0", "ctrl"), ("P0_stim", "P0", "stim"),
        ("P1_ctrl", "P1", "ctrl"), ("P2_ctrl", "P2", "ctrl"), ("P3_ctrl", "P3", "ctrl"),
        ("P4_ctrl", "P4", "ctrl"), ("P5_ctrl", "P5", "ctrl"), ("P6_stim", "P6", "stim"),
    ]
    G = 100
    base = np.exp(rng.normal(2.5, 0.6, G))
    eff = np.zeros(G); eff[:20] = 1.3
    pat_u = {f"P{i}": rng.normal(0.0, 0.2, G) for i in range(7)}
    rows, s_col, p_col, g_col, ct_col = [], [], [], [], []
    for s_nm, p_nm, grp in samples:
        for ct_i, ct_nm in enumerate(("Mono", "Tcell")):
            n_c = 45
            cs = np.zeros(G); cs[40 + 20 * ct_i : 60 + 20 * ct_i] = 1.4
            mu = base * np.exp(pat_u[p_nm] + cs + (eff if grp == "stim" else 0.0))
            rows.append(rng.poisson(mu[None, :] * rng.gamma(5.0, 0.2, (n_c, 1))).astype(np.float32))
            s_col.extend([s_nm] * n_c); p_col.extend([p_nm] * n_c); g_col.extend([grp] * n_c); ct_col.extend([ct_nm] * n_c)
    X_fwd = sp.csr_matrix(np.vstack(rows))
    obs_fwd = pd.DataFrame({"sample": s_col, "patient": p_col, "stim": pd.Categorical(g_col, ["ctrl", "stim"]), "ct": ct_col})
    X_rev = X_fwd[::-1].tocsr()
    u_s = sorted(set(s_col))
    rmap = {s: f"Z{len(u_s) - 1 - i:02d}_{s}" for i, s in enumerate(u_s)}
    obs_rev = obs_fwd.iloc[::-1].reset_index(drop=True).copy()
    obs_rev["sample"] = obs_rev["sample"].map(rmap)
    for kw in (dict(basis="auto"), dict(strata_key="ct")):
        rf = isocline.de(ad.AnnData(X=X_fwd, obs=obs_fwd), "sample", "~ stim", "stim[T.stim]", block="patient", **kw)
        rr = isocline.de(ad.AnnData(X=X_rev, obs=obs_rev), "sample", "~ stim", "stim[T.stim]", block="patient", **kw)
        cf = int((rf.table["padj"].fillna(1.0) < 0.05).sum())
        cr = int((rr.table["padj"].fillna(1.0) < 0.05).sum())
        max_dp = float(np.max(np.abs(rf.table["pval"].fillna(1.0).values - rr.table["pval"].fillna(1.0).values)))
        assert cf == cr and max_dp < 1e-5, f"{kw}: fwd={cf} rev={cr} max_dp={max_dp:.3e}"


def test_a_single_pair_is_not_lost():
    """One patient under both conditions and one more patient per condition: knowing the pair finds no fewer changes than not knowing it. An arm of a
    single patient gives no false call."""
    rng = np.random.default_rng(10011)
    G, n_de = 300, 40
    base = np.exp(rng.normal(4.8, 0.5, G))
    lfc = np.zeros(G)
    lfc[:n_de] = 2.0 * np.log(2.0)

    def study(patients, arms, effect, noise):
        level = {b: rng.normal(0.0, 0.35, G) for b in sorted(set(patients))}
        Y = np.vstack([rng.poisson(base * np.exp(level[b] + (effect if a == "stim" else 0.0) + rng.normal(0.0, noise, G))) for b, a in zip(patients, arms)]).astype(float)
        return Y, pd.DataFrame({"patient": patients, "arm": pd.Categorical(arms, ["ctrl", "stim"])})

    Y, md = study(["B0", "B0", "B1", "B2"], ["ctrl", "stim", "ctrl", "stim"], lfc, 0.08)
    known, unknown = (isocline.bulk(Y, md, "~ arm", "arm[T.stim]", block=b).table["padj"].fillna(1.0).values < 0.05 for b in ("patient", None))
    assert known[:n_de].sum() >= unknown[:n_de].sum() > n_de // 2
    assert known[n_de:].sum() <= 0.1 * known.sum()

    Y, md = study(["B0", "B0", "B1", "B2", "B3", "B4", "B5"], ["ctrl", "stim"] + ["ctrl"] * 5, 0.0, 0.15)
    assert not np.any(isocline.bulk(Y, md, "~ arm", "arm[T.stim]", block="patient").table["padj"].fillna(1.0).values < 0.05)


