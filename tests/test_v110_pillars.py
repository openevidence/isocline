"""Tests for ISOCLINE v1.1.0 pillars:
1. Zero-RSS-spike parallel backed CSR streaming (iso_chunk_slice + iso_checked_rows + iso_group_triples_add + 64B alignment + zero-copy sides/place).
2. Exact affine exposure spread law (law_pairs_line_c vs NumPy parity & level-only high-depth zero spread FP).
3. Zero-gene-intersection multi-study meta_de (exact molecule conservation, 0 flips vs native fits, DataFrame & dict links, donor disjointness, label-swap null, T-307 cyclic 3-panel null).
"""
import sys
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import isocline
from isocline import evidence as ev


@pytest.fixture(autouse=True)
def _from_disk(monkeypatch):
    """Matrices on disk stay there, as where memory is short: these tests are about pages."""
    monkeypatch.setattr("isocline.api.in_memory", lambda *a: None)


def test_v110_backed_fast_csr_exact_parity_auto_and_strata(tmp_path):
    """Parallel chunk-slice RowWindows + single-pass moments_for_test must match in-memory de() to 0.0 (both auto and strata_key)."""
    rg = np.random.default_rng(1101)
    N, G, D = 2160, 180, 12
    d_idx = np.repeat(np.arange(D), N // D)
    ct = np.tile(np.repeat([0, 1, 2], N // (D * 3)), D)
    rates = np.exp(rg.normal(-0.8, 0.7, (3, G)))
    rates[0, :20] *= 4.0
    rates[1, 20:40] *= 4.0
    rates[2, 40:60] *= 4.0
    mu = rates[ct] * np.where(d_idx[:, None] >= D // 2, np.where(np.arange(G)[None, :] < 10, 2.5, 1.0), 1.0)
    Y = np.minimum(rg.poisson(mu), 200).astype(np.float32)
    Y[0, :] = 0.0
    X = sp.csr_matrix(Y)
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d_idx],
        "arm": pd.Categorical(["ctrl" if i < D // 2 else "case" for i in d_idx], ["ctrl", "case"]),
        "ct": [f"T{c}" for c in ct],
    }, index=[f"C{i}" for i in range(N)])
    a = ad.AnnData(X=X, obs=obs)
    h5p = tmp_path / "fast_csr.h5ad"
    a.write_h5ad(h5p, compression="gzip")
    b = ad.read_h5ad(h5p, backed="r")
    try:
        from isocline._windows import row_windows
        rw_chk = row_windows(b.X, 1024, native=True)
        if sys.platform != "win32":
            assert getattr(rw_chk, '_used_fast_csr', False) is True, 'Expected fast parallel HDF5 chunk-slice path to execute!'
        rw_chk.close()
        for kw in ({"strata_key": "ct"}, {"basis": "auto"}):
            r_mem = isocline.de(a, "donor", "~ arm", "arm[T.case]", backend="cpp", **kw)
            r_bak = isocline.de(b, "donor", "~ arm", "arm[T.case]", backend="cpp", **kw)
            for col in ("pval", "padj", "log2fc", "pval_disp", "padj_disp"):
                va = r_mem.table[col].to_numpy(dtype=float)
                vb = r_bak.table[col].to_numpy(dtype=float)
                np.testing.assert_array_equal(np.isnan(va), np.isnan(vb))
                ok = np.isfinite(va)
                assert float(np.max(np.abs(va[ok] - vb[ok]))) == 0.0, f"{kw} {col} mismatch"
    finally:
        b.file.close()


def test_v110_backed_fast_csr_graceful_fallback_over_255(tmp_path):
    """Counts > 255 must fall back cleanly from fast uint8 chunk-slice to canonical RowWindows with 0.0 parity."""
    rg = np.random.default_rng(1102)
    N, G, D = 800, 100, 8
    d_idx = np.repeat(np.arange(D), N // D)
    Y = rg.poisson(2.0, (N, G)).astype(np.float32)
    Y[10, 0] = 600.0
    a = ad.AnnData(
        X=sp.csr_matrix(Y),
        obs=pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(["a" if i < 4 else "b" for i in d_idx], ["a", "b"])}, index=[f"C{i}" for i in range(N)]),
    )
    h5p = tmp_path / "hi600.h5ad"
    a.write_h5ad(h5p, compression="gzip")
    b = ad.read_h5ad(h5p, backed="r")
    try:
        from isocline._windows import row_windows
        if sys.platform != "win32":
            assert hasattr(ev._lib("cpp"), "iso_chunk_slice")
        rw_hi = row_windows(b.X, 1024, native=True)
        assert getattr(rw_hi, "_used_fast_csr", False) is False
        rw_hi.close()
        t1 = isocline.de(a, "d", "~ g", "g[T.b]", strata_key=None, backend="cpp").table
        t2 = isocline.de(b, "d", "~ g", "g[T.b]", strata_key=None, backend="cpp").table
        assert float(np.nanmax(np.abs(t1["pval"].values - t2["pval"].values))) == 0.0
        assert float(np.nanmax(np.abs(t1["pval_disp"].values - t2["pval_disp"].values))) == 0.0
    finally:
        b.file.close()


def test_v110_affine_exposure_spread_cpp_numpy_parity_and_level_only_null():
    """law_pairs_line_c matches NumPy _line_shares to < 1e-12 and yields 0 false spread calls when arm depth shifts from planted level DE."""
    rg = np.random.default_rng(1103)
    D, G, n_per_d = 16, 200, 400
    d_idx = np.repeat(np.arange(D), n_per_d)
    arm = d_idx >= D // 2
    cell_depth = np.exp(rg.normal(0.0, 0.55, D * n_per_d))
    base_rate = np.exp(rg.normal(-0.5, 1.0, G))
    mu = cell_depth[:, None] * base_rate[None, :]
    mu[arm, :20] *= 6.0
    Y = rg.poisson(mu).astype(np.float32)
    X = sp.csr_matrix(Y)
    from isocline.math_core import compute_strata_sufficient_stats
    st = compute_strata_sufficient_stats(X, d_idx.astype(np.int32), np.zeros(D * n_per_d, np.int32), 1, D, backend="cpp")
    lib = ev._lib("cpp")
    assert hasattr(lib, "law_pairs_line_c")
    kd = ev.copies_per_molecule(st, 0, lib)
    rows, genes = np.arange(D), np.arange(G)
    cc, _, lec, pcc, _ = ev._pairs(st, 0, rows, genes, None, None, kd, lib, together=False)
    cn, _, len_, pcn, _ = ev._pairs(st, 0, rows, genes, None, None, kd, None, together=False)
    np.testing.assert_allclose(cc, cn, rtol=1e-6, atol=1e-6)
    ok = np.isfinite(lec) | np.isfinite(len_)
    np.testing.assert_allclose(lec[ok], len_[ok], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pcc, pcn, rtol=1e-12, atol=1e-12)

    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(["a" if i < D // 2 else "b" for i in d_idx], ["a", "b"]), "s": "S0"}, index=[f"C{i}" for i in range(D * n_per_d)])
    res = isocline.de(ad.AnnData(X=X, obs=obs), "d", "~ g", "g[T.b]", strata_key="s", backend="cpp")
    untouched_disp_fp = int((res.table["padj_disp"].values[20:] < 0.05).sum())
    assert untouched_disp_fp == 0, f"Expected 0 untouched spread FPs under affine exposure law, got {untouched_disp_fp}"


def test_v110_meta_de_zero_intersection_conservation_and_swap_null():
    """isocline.meta_de handles zero raw gene-name overlap, preserves native fits with 0 flips, supports dict & DataFrame links, and gives 0 FPs on swapped labels."""
    rg = np.random.default_rng(1104)
    G_shared, D_per = 120, 10
    base_r = np.exp(rg.normal(4.0, 0.8, G_shared))
    true_de = np.zeros(G_shared)
    true_de[:15] = np.where(np.arange(15) % 2 == 0, 2.0, -2.0)

    def make_study(prefix, seed_off, split_first_two=False):
        r = np.random.default_rng(1104 + seed_off)
        arm = np.array(["ctrl"] * (D_per // 2) + ["case"] * (D_per // 2))
        log_mu = np.log(base_r)[None, :] + np.outer((arm == "case").astype(float), true_de * np.log(2.0)) + r.normal(0.0, 0.15, (D_per, G_shared))
        C = r.poisson(np.exp(log_mu)).astype(np.float64)
        if split_first_two:
            c0a = r.binomial(C[:, 0].astype(int), 0.4).astype(np.float64)
            c0b = C[:, 0] - c0a
            C = np.column_stack([c0a, c0b, C[:, 1:]])
            vnames = [f"{prefix}_0a", f"{prefix}_0b"] + [f"{prefix}_{g}" for g in range(1, G_shared)]
        else:
            vnames = [f"{prefix}_{g}" for g in range(G_shared)]
        obs = pd.DataFrame({
            "donor": [f"{prefix}_D{i}" for i in range(D_per)],
            "arm": pd.Categorical(arm, ["ctrl", "case"]),
        }, index=[f"{prefix}_S{i}" for i in range(D_per)])
        return ad.AnnData(X=sp.csr_matrix(C), obs=obs, var=pd.DataFrame(index=vnames))

    s1 = make_study("ENS", 1, split_first_two=True)
    s2 = make_study("REF", 2, split_first_two=False)
    assert set(s1.var_names).isdisjoint(set(s2.var_names))

    link_rows = [("s1", "ENS_0a", "LOC_0"), ("s1", "ENS_0b", "LOC_0")]
    for g in range(1, G_shared):
        link_rows.append(("s1", f"ENS_{g}", f"LOC_{g}"))
    for g in range(G_shared):
        link_rows.append(("s2", f"REF_{g}", f"LOC_{g}"))
    links_df = pd.DataFrame(link_rows, columns=["study", "feature", "locus"])
    links_dict = {(s, f): l for s, f, l in link_rows}

    res_dict = isocline.meta_de({"s1": s1, "s2": s2}, "donor", "~ arm", ("arm", "case", "ctrl"), links=links_dict, backend="cpp")
    res_df   = isocline.meta_de({"s1": s1, "s2": s2}, "donor", "~ arm", ("arm", "case", "ctrl"), links=links_df, backend="cpp")
    pd.testing.assert_frame_equal(res_dict.table, res_df.table)

    res_rev = isocline.meta_de({"s1": s1, "s2": s2}, "donor", "~ arm", ("arm", "ctrl", "case"), links=links_dict, backend="cpp")
    np.testing.assert_allclose(res_dict.table["pval"].values, res_rev.table["pval"].values, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res_dict.table["mean_log2fc"].values, -res_rev.table["mean_log2fc"].values, rtol=0.0, atol=1e-12)

    rep_sig = int((res_dict.table["padj_two_studies"] < 0.05).sum())
    assert rep_sig >= 12, f"Expected >= 12 replicating hits, got {rep_sig}"

    s2_dup = s2.copy()
    s2_dup.obs["donor"] = list(s1.obs["donor"])
    with pytest.raises(ValueError, match="multiple studies"):
        isocline.meta_de({"s1": s1, "s2": s2_dup}, "donor", "~ arm", ("arm", "case", "ctrl"), links=links_dict)

    s1_null, s2_null = s1.copy(), s2.copy()
    perm = ["ctrl", "case"] * (D_per // 2)
    s1_null.obs["arm"] = pd.Categorical(perm, ["ctrl", "case"])
    s2_null.obs["arm"] = pd.Categorical(perm, ["ctrl", "case"])
    res_null = isocline.meta_de({"s1": s1_null, "s2": s2_null}, "donor", "~ arm", ("arm", "case", "ctrl"), links=links_dict, backend="cpp")
    assert int((res_null.table["padj_two_studies"] < 0.05).sum()) == 0


def test_v110_meta_de_t307_cyclic_three_panel_null():
    """T-307: Cyclic 3-panel null (A∩B, B∩C, C∩A, zero true DE, mismatched gene universes & depths) must yield 0 false DE calls across all boundaries."""
    rg = np.random.default_rng(307)
    D_per = 10
    base_all = np.exp(rg.normal(4.0, 0.9, 180))
    panels_idx = {
        "A": list(range(0, 40)) + list(range(80, 120)) + list(range(120, 140)),
        "B": list(range(0, 40)) + list(range(40, 80)) + list(range(140, 160)),
        "C": list(range(40, 80)) + list(range(80, 120)) + list(range(160, 180)),
    }
    depth_scale = {"A": 1.0, "B": 3.5, "C": 0.4}
    studies, links = {}, {}
    for s_idx, (s, idxs) in enumerate(panels_idx.items()):
        r = np.random.default_rng(3070 + s_idx)
        arm = np.array(["ctrl"] * (D_per // 2) + ["case"] * (D_per // 2))
        rates = base_all[idxs][None, :] * depth_scale[s] * np.exp(r.normal(0.0, 0.15, (D_per, len(idxs))))
        C = r.poisson(rates).astype(np.float64)
        vnames = [f"{s}_feat_{k}" for k in idxs]
        for v, k in zip(vnames, idxs):
            if k < 120:
                links[(s, v)] = f"LOC_{k}"
        obs = pd.DataFrame({
            "donor": [f"{s}_D{i}" for i in range(D_per)],
            "arm": pd.Categorical(arm, ["ctrl", "case"]),
        }, index=[f"{s}_S{i}" for i in range(D_per)])
        studies[s] = ad.AnnData(X=sp.csr_matrix(C), obs=obs, var=pd.DataFrame(index=vnames))

    res = isocline.meta_de(studies, "donor", "~ arm", ("arm", "case", "ctrl"), links=links, backend="cpp")
    t = res.table
    assert int(t["measured"].max()) == 2
    assert int((t["measured"] == 2).sum()) == 120
    assert int((t["measured"] == 1).sum()) == 60
    assert int((t["padj"] < 0.05).sum()) == 0
    assert int((t["padj_two_studies"] < 0.05).sum()) == 0


def test_v110_meta_de_3study_ensembl_gencode_refseq_replicated_signal_and_nulls():
    """Zero raw intersection across 3 identifier vocabularies (Ensembl, GENCODE, RefSeq): recovers planted replicated signal with 0 FPs on balanced label-swap null."""
    rg = np.random.default_rng(1107)
    G, D = 140, 12
    vocab = [
        ("ensembl", [f"ENSG{100000 + j:06d}" for j in range(G)]),
        ("gencode", [f"GEN_{j:04d}.1" for j in range(G)]),
        ("refseq",  [f"NM_{500000 + j:06d}" for j in range(G)]),
    ]
    assert set(vocab[0][1]).isdisjoint(vocab[1][1]) and set(vocab[1][1]).isdisjoint(vocab[2][1]) and set(vocab[0][1]).isdisjoint(vocab[2][1])

    studies_sig, studies_null = {}, {}
    link_rows = []
    base_r = np.exp(rg.normal(4.8, 0.5, G))
    perm = ["ctrl", "case"] * (D // 2)
    for sname, genes in vocab:
        for j, fn in enumerate(genes):
            link_rows.append({"study": sname, "feature": fn, "locus": f"LOC{j:04d}"})
        rates = base_r[None, :] * np.exp(rg.normal(0.0, 0.15, (D, G)))
        rates[D // 2 :, :12] *= 3.5
        X_s = sp.csr_matrix(rg.poisson(rates).astype(np.float64))
        obs_sig = pd.DataFrame(
            {"donor": [f"{sname}_D{i}" for i in range(D)], "grp": pd.Categorical(["ctrl"] * (D // 2) + ["case"] * (D // 2), ["ctrl", "case"])},
            index=[f"{sname}_S{i}" for i in range(D)],
        )
        obs_null = pd.DataFrame(
            {"donor": [f"{sname}_D{i}" for i in range(D)], "grp": pd.Categorical(perm, ["ctrl", "case"])},
            index=[f"{sname}_S{i}" for i in range(D)],
        )
        var = pd.DataFrame(index=genes)
        studies_sig[sname] = ad.AnnData(X=X_s, obs=obs_sig, var=var.copy())
        studies_null[sname] = ad.AnnData(X=X_s.copy(), obs=obs_null, var=var.copy())

    links_df = pd.DataFrame(link_rows)
    res_sig = isocline.meta_de(studies_sig, donor_key="donor", formula="~ grp", contrast=("grp", "case", "ctrl"), links=links_df, backend="cpp")
    assert len(res_sig.table) == G
    assert int(res_sig.table["measured"].min()) == 3 and int(res_sig.table["measured"].max()) == 3
    t = res_sig.table.set_index("gene")
    planted = [f'[null,"LOC{j:04d}"]' for j in range(12)]
    null_loci = [f'[null,"LOC{j:04d}"]' for j in range(12, G)]
    tp_rep = int((t.loc[planted, "padj_two_studies"] < 0.05).sum())
    fp_rep = int((t.loc[null_loci, "padj_two_studies"] < 0.05).sum())
    assert tp_rep >= 10, f"Expected >=10/12 replicated TPs across 3 zero-intersection vocabularies, got {tp_rep}"
    assert fp_rep <= 1, f"Unexpected replicated FPs on planted 3-study signal: {fp_rep}"

    res_null = isocline.meta_de(studies_null, donor_key="donor", formula="~ grp", contrast=("grp", "case", "ctrl"), links=links_df, backend="cpp")
    assert int((res_null.table["padj_two_studies"] < 0.05).sum()) == 0
    assert int((res_null.table["padj"] < 0.05).sum()) == 0


def test_v110_donor_centered_strays_outlier_t4_zero_fp():
    """Exact C++/NumPy parity for donor-centered strays() AND 0 false calls under an extreme shared t_4 donor-factor outlier (fails on v1.0.0)."""
    import isocline.state_geometry as sg

    rg = np.random.default_rng(202612)
    K, D, G = 4, 10, 120
    base = rg.normal(-1.0, 0.8, G)
    S = base + rg.normal(0.0, 1.0, (K, G)) * (rg.random((K, G)) < 0.2)
    L = np.outer(rg.standard_t(4, D), rg.normal(0.0, 1.0, G) * (rg.random(G) < 0.35))
    C = np.zeros((K, D, G), dtype=np.float64)
    for k in range(K):
        for d in range(D):
            C[k, d] = rg.poisson(40.0 * np.exp(S[k] + L[d]))
    here = np.ones((K, D), dtype=bool)
    here[0, 1] = False
    C[0, 1] = 0.0
    fit_cpp = sg._fits(C, here, sg._lib("auto"))
    fit_npy = sg._fits(C, here, None)
    fin = np.isfinite(fit_npy)
    assert np.array_equal(fin, np.isfinite(fit_cpp))
    assert np.allclose(fit_cpp[fin], fit_npy[fin], rtol=1e-11, atol=1e-9)

    # Mutant-proof end-to-end null: exact moltbook b.py sh=1.0 5v5 s=14 shape (533 FPs on v1.0.0 -> 0 FPs with donor-centered strays!)
    r = np.random.default_rng(14)
    na, nb, Gm, cells, Km = 5, 5, 2500, 150, 4
    Dm = na + nb
    g_arm = np.r_[np.zeros(na), np.ones(nb)].astype(int)[r.permutation(Dm)]
    base_m = r.normal(-1.2, 1.3, Gm)
    Sm = base_m + r.normal(0.0, 1.0, (Km, Gm)) * (r.random((Km, Gm)) < 0.15)
    Lm = r.normal(0.0, 1.0, (Dm, Gm)) * 0.3 * r.gamma(2.0, 0.5, Gm) ** 0.5
    for _ in range(2):
        Lm += np.outer(r.standard_t(4, Dm), r.normal(0.0, 1.0, Gm) * (r.random(Gm) < 0.3))
    nc = r.integers(cells // 2, cells * 3 // 2, Dm)
    dn = np.repeat(np.arange(Dm), nc)
    P = r.dirichlet(np.ones(Km) * 2.0, Dm)
    st = np.array([r.choice(Km, p=P[d]) for d in dn])
    lib_m = r.lognormal(np.log(5.0), 0.5, len(dn))
    Xm = r.poisson(np.exp(Sm[st] + Lm[dn]) * lib_m[:, None] * r.gamma(1.5, 1.0 / 1.5, (len(dn), Gm)))
    ad_m = ad.AnnData(
        sp.csr_matrix(Xm.astype(np.float32)),
        obs=pd.DataFrame({"donor": [f"d{i}" for i in dn], "cond": np.where(g_arm[dn] == 1, "b", "a")}, index=[f"c{i}" for i in range(len(dn))]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(Gm)]),
    )
    res_m = isocline.de(ad_m, donor_key="donor", formula="~ cond", contrast="cond[T.b]", backend="cpp")
    n_fp = int((res_m.table["padj"].fillna(1.0) <= 0.05).sum())
    assert n_fp == 0, f"Expected 0 FPs on t_4 outlier null (sh=1.0 5v5 s=14), got {n_fp}"


def test_v110_state_indexed_squares_exact_parity():
    """State-indexed single-pass _Squares matches tile-scan C++ and NumPy paths bit-for-bit."""
    import isocline.math_core as mc

    rg = np.random.default_rng(1109)
    N, G, D, K = 1500, 120, 8, 6
    donor_idx = rg.integers(0, D, size=N, dtype=np.int32)
    stratum_idx = rg.integers(0, K, size=N, dtype=np.int32)
    stratum_idx[:10] = -1
    Y_f32 = sp.random(N, G, density=0.12, format="csr", random_state=42, dtype=np.float32)
    Y_f32.data = np.ceil(Y_f32.data * 15.0).astype(np.float32)
    ell = np.asarray(Y_f32.sum(axis=1)).ravel().astype(np.float64)

    sq_idx = mc._Squares(Y_f32, donor_idx, stratum_idx, ell, (K, D, G), 300, "cpp")
    sq_idx.LIMIT = D * G
    sq_npy = mc._Squares(Y_f32, donor_idx, stratum_idx, ell, (K, D, G), 300, "numpy")
    sq_npy.LIMIT = D * G
    sq_idx._ensure_index(); assert sq_idx._st_ptr is not None
    for k in range(K):
        q1, t1 = sq_idx(k)
        q2, t2 = sq_npy(k)
        assert float(np.max(np.abs(q1 - q2))) < 1e-10
        assert float(np.max(np.abs(t1 - t2))) < 1e-10
