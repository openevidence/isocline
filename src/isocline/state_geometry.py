"""Arm-blind donor-conditioned state geometry for Isocline v0.4.0.

All geometric steps use only (X, donor_idx) and are invariant to:
  - row and gene permutations (zero index-based tie-breaking),
  - arbitrary orthogonal rotations Q in O(p) of the state subspace, including
    exact repeated-eigenvalue degeneracies (resolved via O(m)-invariant 4th-moment
    directions seeded from the radial-norm farthest-point skeleton),
  - sign flips (-Z) and contrast/arm relabeling (arm-blind a = 0).
"""
from __future__ import annotations
import math
import numpy as np
from scipy import optimize, sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

UNIMODAL_BOUND_DENOM = 9.0
MAX_PROPOSAL_ITERS = 64


# ---------------------------------------------------------------------------
# 1. Exact BBP Frobenius-risk edge (theorem: 2*t*(1-c/t^2)/(1+c/t) = t+c+c/t)
# ---------------------------------------------------------------------------
def bbp_risk_boundary(c: float) -> tuple[float, float]:
    """Return (sample_edge, pop_spike) where including a sample spike lowers risk."""
    if c <= 0.0:
        return 0.0, 0.0
    lo = float(np.sqrt(c))

    def gain(t: float) -> float:
        return 2.0 * (t * t - c) / (t + c) - (t + c + c / t)

    hi = lo
    while gain(hi) <= 0.0:
        hi *= 2.0
    t = float(optimize.brentq(gain, lo, hi))
    return t + c + c / t, t


# ---------------------------------------------------------------------------
# 2. Pooled within-donor hollow correlation chart (matrix-free CSR)
# ---------------------------------------------------------------------------
def pooled_hollow_chart(Y, donor_idx: np.ndarray, D: int, chunk_size: int = 50_000) -> tuple[np.ndarray, dict]:
    """Matrix-free within-donor hollow correlation spectrum + BBP risk-edge projection.

    Supports dense ndarray, scipy.sparse, and backed AnnData h5ad views via chunked streaming.
    Uses only (Y, donor_idx). Automatically returns rank 0 on bulk (N == D) or structureless inputs.
    """
    from .math_core import canonicalize_sparse_checked, iter_row_chunks

    from ._windows import RowWindows
    Y = canonicalize_sparse_checked(Y)
    windows = isinstance(Y, RowWindows)
    n, p = Y.shape
    dense_cs = min(chunk_size, 1024) if not sp.issparse(Y) else chunk_size
    d = np.asarray(donor_idx, dtype=np.int64)
    if p < 2 or n < 2:
        return np.zeros((n, 0), dtype=np.float64), {
            "aspect": 0.0, "boundary": 0.0, "rank": 0, "eigen": np.empty(0), "omitted": 0.0, "nmv": 0,
        }

    # Pass 1: per-cell library sizes L (strictly zero-copy on CSR — avoids scipy's full-data float64 copy!)
    L = np.empty(n, dtype=np.float64)
    if windows and Y.lengths is not None:
        L[:]=Y.lengths
    elif sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array):
        ip, da = Y.indptr, Y.data
        for s in range(0, n, 4096):
            e = min(n, s + 4096)
            p0, p1 = int(ip[s]), int(ip[e])
            if p1 == p0:
                L[s:e] = 0.0
            else:
                lens = np.diff(ip[s:e + 1])
                nz_r = lens > 0
                L[s:e] = 0.0
                if np.any(nz_r):
                    offs = np.cumsum(lens[nz_r]) - lens[nz_r]
                    L[s:e][nz_r] = np.add.reduceat(da[p0:p1].astype(np.float64, copy=False), offs)
    else:
        for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
            if sp.issparse(blk):
                L[s:e] = np.asarray(blk.sum(axis=1, dtype=np.float64)).ravel()
            else:
                L[s:e] = np.asarray(blk, dtype=np.float64).sum(axis=1)

    N_pair = np.maximum(L - 1.0, 0.0)
    T = np.bincount(d, weights=N_pair, minlength=D)
    valid_d = T > 0.0
    D_act = int(np.sum(valid_d))
    if D_act < 1 or n <= D_act:
        return np.zeros((n, 0), dtype=np.float64), {
            "aspect": 0.0, "boundary": 0.0, "rank": 0, "eigen": np.empty(0), "omitted": 0.0, "nmv": 0,
        }

    d_map = np.full(D, -1, dtype=np.int64)
    d_map[valid_d] = np.arange(D_act, dtype=np.int64)
    row_ok = valid_d[d]
    T_ok = T[valid_d]
    w_all = np.where(row_ok, N_pair / np.where(row_ok, T[d], 1.0), 0.0)
    t_all = np.where(row_ok & (L > 1.0), (1.0 - w_all) / np.where(row_ok, T[d], 1.0), 0.0)
    inv_L_all = 1.0 / np.where(L > 0.0, L, 1.0)
    wt_sqrt_all = np.sqrt(np.maximum(w_all + t_all, 0.0)) * inv_L_all
    eff = float(np.dot(w_all, w_all)) / float(D_act * D_act)

    # Pass 2: streaming donor means mu, within-donor var, and hollow diagonal (zero-copy OpenMP for any sparse CSR size!)
    mu = np.zeros((D_act, p), dtype=np.float64)
    sq_w = np.zeros((D_act, p), dtype=np.float64)
    sq_wt = np.zeros((D_act, p), dtype=np.float64)
    use_fast_csr = sp.issparse(Y)
    zc_handles = None
    if use_fast_csr:
        from ._backends import csr_donor_moments_zero_copy_cpp
        Y_csr = Y if sp.isspmatrix_csr(Y) else Y.tocsr()
        d_map_row = np.where(row_ok, d_map[d], -1).astype(np.int32)
        wt_all = np.where(row_ok, w_all + t_all, 0.0)
        res_zc = csr_donor_moments_zero_copy_cpp(Y_csr, d_map_row, inv_L_all, np.where(row_ok, w_all, 0.0), wt_all, D_act)
        if res_zc is not None:
            mu, sq_w, sq_wt, zc_handles = res_zc
        else:
            use_fast_csr = False
    if windows:
        Y.moments(np.where(row_ok,d_map[d],-1),inv_L_all,w_all,w_all+t_all,mu,sq_w,sq_wt)
    elif not use_fast_csr:
        for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
            m_b = row_ok[s:e]
            if not np.any(m_b):
                continue
            loc = np.flatnonzero(m_b)
            d_b = d_map[d[s:e][loc]]
            w_b = w_all[s:e][loc]
            t_b = t_all[s:e][loc]
            inv_b = inv_L_all[s:e][loc]
            nb = len(loc)
            B = sp.csr_matrix((np.ones(nb, dtype=np.float64), (d_b, np.arange(nb))), shape=(D_act, nb))
            Bw = B.multiply(w_b[None, :]).tocsr()
            Bwt = B.multiply((w_b + t_b)[None, :]).tocsr()
            if sp.issparse(blk):
                Xb = blk[loc].tocsr().astype(np.float64, copy=True)
                Xb.data *= np.repeat(inv_b, np.diff(Xb.indptr))
                mu += np.asarray((Bw @ Xb).toarray(), dtype=np.float64)
                Xb.data *= Xb.data
                sq_w += np.asarray((Bw @ Xb).toarray(), dtype=np.float64)
                sq_wt += np.asarray((Bwt @ Xb).toarray(), dtype=np.float64)
            else:
                Xb = np.asarray(blk[loc], dtype=np.float64) * inv_b[:, None]
                mu += Bw @ Xb
                Xb *= Xb
                sq_w += Bw @ Xb
                sq_wt += Bwt @ Xb

    var = sq_w - mu * mu
    diag_mat = sq_wt - mu * mu
    norm = var.mean(axis=0)
    ix = norm > 0.0
    n_ix = int(np.sum(ix))
    if n_ix < 2 or eff <= 0.0:
        return np.zeros((n, 0), dtype=np.float64), {
            "aspect": 0.0, "boundary": 0.0, "rank": 0, "eigen": np.empty(0), "omitted": 0.0, "nmv": 0,
        }

    scale = np.where(ix, 1.0 / np.sqrt(np.where(ix, norm, 1.0)), 0.0)
    c = float(n_ix) * eff
    edge, _ = bbp_risk_boundary(c)
    diagonal = diag_mat.sum(axis=0)
    calls = [0]

    ata_work_buf = None

    def apply(v: np.ndarray) -> np.ndarray:
        calls[0] += 1
        m = scale * v
        if zc_handles is not None:
            from ._backends import csr_scaled_ata_zero_copy_cpp
            ata = csr_scaled_ata_zero_copy_cpp(
                zc_handles[0], zc_handles[1], zc_handles[2], zc_handles[3], zc_handles[4],
                zc_handles[5], zc_handles[6], wt_sqrt_all, m, work_buf=ata_work_buf,
            )
        elif windows:
            ata = Y.gram(wt_sqrt_all, m)
        else:
            ata = np.zeros(p, dtype=np.float64)
            for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
                sc_b = wt_sqrt_all[s:e]
                if sp.issparse(blk):
                    proj_b = np.asarray(blk @ m, dtype=np.float64).ravel() * (sc_b * sc_b)
                    ata += np.asarray(blk.T @ proj_b, dtype=np.float64).ravel()
                else:
                    ab = np.asarray(blk, dtype=np.float64)
                    proj_b = (ab @ m) * (sc_b * sc_b)
                    ata += ab.T @ proj_b
        return (ata - mu.T @ (mu @ m) - diagonal * m) * scale / float(D_act)

    # Deterministic multi-RHS Block-Lanczos on large sparse CSR (1 DRAM pass per B vectors, exact Rayleigh-Ritz residual certificate!)
    # Falls back to eigsh on small/dense matrices or if the Krylov cap is reached before convergence.
    eig_tol = float(np.sqrt(np.finfo(float).eps))
    u = P = None
    if (zc_handles is not None or (not sp.issparse(Y) and not isinstance(Y, np.ndarray))) and p >= 64 and n >= 1024:
        from ._backends import csr_scaled_ata_block_zero_copy_cpp
        # Keep block work buffer <= ~128 MB: B = 8 for p <= 32k, B = 4 for larger p
        B_tgt = 8 if p <= 32768 else 4
        # Strictly gene-permutation-equivariant & donor-permutation-invariant starting block Q0 (zero RNG!):
        # col 0 = sum_d mu_d * scale; cols 1.. = canonical right singular vectors of centered (mu * scale); pad with diagonal powers if needed
        v0_blk = mu.sum(axis=0) * scale
        if float(np.linalg.norm(v0_blk)) <= 1e-15:
            v0_blk = scale.copy()
        cols_init = [v0_blk / max(float(np.linalg.norm(v0_blk)), 1e-30)]
        mu_sc = (mu - mu.mean(axis=0, keepdims=True)) * scale[None, :]
        if D_act >= 2:
            # Tiny (D_act x D_act) Gram eigendecomposition for exact canonical right singular vectors (O(D^2 p))
            G_mu = mu_sc @ mu_sc.T
            G_mu = 0.5 * (G_mu + G_mu.T)
            ev_m, U_m = np.linalg.eigh(G_mu)
            ord_m = np.argsort(ev_m)[::-1]
            for idx_m in ord_m:
                if len(cols_init) >= B_tgt or ev_m[idx_m] <= 1e-12 * max(float(ev_m[ord_m[0]]), 1e-30):
                    break
                rv = mu_sc.T @ U_m[:, idx_m]
                rn = float(np.linalg.norm(rv))
                if rn > 1e-12:
                    rv /= rn
                    # Canonical gene-permutation-invariant sign via sum of cubes (odd symmetric)
                    s3 = float(np.sum(rv * rv * rv))
                    if s3 < 0.0:
                        rv = -rv
                    cols_init.append(rv)
        # Pad with strictly gene-permutation-equivariant powers of diagonal * scale if D_act < B_tgt
        diag_sc = diagonal * (scale * scale)
        d_pow = np.ones(p, dtype=np.float64)
        for _ in range(B_tgt):
            if len(cols_init) >= B_tgt:
                break
            d_pow = d_pow * diag_sc
            vv = d_pow * scale
            vn = float(np.linalg.norm(vv))
            if vn > 1e-15:
                cols_init.append(vv / vn)
        # Orthonormalize starting block deterministically via SVD (invariant to column order & drops exact ties)
        U0_raw = np.column_stack(cols_init)
        G0 = U0_raw.T @ U0_raw
        G0 = 0.5 * (G0 + G0.T)
        ev0, V0 = np.linalg.eigh(G0)
        keep0 = ev0 > 1e-10 * max(float(ev0[-1]), 1e-30)
        if np.any(keep0):
            Q_cur = (U0_raw @ V0[:, keep0]) / np.sqrt(ev0[keep0])[None, :]
            b_cur = Q_cur.shape[1]
            n_blk_ata = min(n, 16)
            blk_work = np.empty(n_blk_ata * p * b_cur, dtype=np.float64) if zc_handles is not None else None

            def apply_block(V_mat: np.ndarray) -> np.ndarray:
                b_loc = V_mat.shape[1]
                calls[0] += b_loc
                M_mat = scale[:, None] * V_mat
                if zc_handles is not None:
                    wb = blk_work if b_loc == b_cur else None
                    ata_b = csr_scaled_ata_block_zero_copy_cpp(
                        zc_handles[0], zc_handles[1], zc_handles[2], zc_handles[3], zc_handles[4],
                        zc_handles[5], zc_handles[6], wt_sqrt_all, M_mat, work_buf=wb,
                    )
                elif windows:
                    ata_b = Y.gram(wt_sqrt_all, M_mat)
                else:
                    ata_b = np.zeros((p, b_loc), dtype=np.float64)
                    for s_i, e_i, blk in iter_row_chunks(Y, chunk_size=dense_cs):
                        sw = wt_sqrt_all[s_i:e_i]
                        if sp.issparse(blk):
                            t_m = np.asarray(blk @ M_mat, dtype=np.float64) * (sw * sw)[:, None]
                            ata_b += np.asarray(blk.T @ t_m, dtype=np.float64)
                        else:
                            arr = np.asarray(blk, dtype=np.float64)
                            t_m = (arr @ M_mat) * (sw * sw)[:, None]
                            ata_b += arr.T @ t_m
                return (ata_b - mu.T @ (mu @ M_mat) - diagonal[:, None] * M_mat) * (scale[:, None] / float(D_act))

            min_dim = min(p - 1, max(32, 4 * b_cur))
            buf_cap = min(p, max(128, min_dim + 32) + b_cur)
            Q_buf = np.empty((p, buf_cap), dtype=np.float64)
            HQ_buf = np.empty((p, buf_cap), dtype=np.float64)
            cur_dim = 0
            max_steps = 128
            for _step in range(max_steps):
                b_step = Q_cur.shape[1]
                if b_step == 0:
                    break
                W = apply_block(Q_cur)
                if cur_dim + b_step > Q_buf.shape[1]:
                    new_cap = cur_dim + b_step + 64
                    Q_nb = np.empty((p, new_cap), dtype=np.float64); Q_nb[:, :cur_dim] = Q_buf[:, :cur_dim]; Q_buf = Q_nb
                    HQ_nb = np.empty((p, new_cap), dtype=np.float64); HQ_nb[:, :cur_dim] = HQ_buf[:, :cur_dim]; HQ_buf = HQ_nb
                Q_buf[:, cur_dim:cur_dim + b_step] = Q_cur
                HQ_buf[:, cur_dim:cur_dim + b_step] = W
                cur_dim += b_step
                Q_all = Q_buf[:, :cur_dim]
                HQ_all = HQ_buf[:, :cur_dim]
                # 2-pass DGKS full reorthogonalization against Q_all (machine precision < 1e-15)
                R_orth = W - Q_all @ (Q_all.T @ W)
                R_orth = R_orth - Q_all @ (Q_all.T @ R_orth)
                Q_next, R_next = np.linalg.qr(R_orth, mode="reduced")
                col_n = np.linalg.norm(R_next, axis=1) if R_next.size else np.empty(0)
                r_max = float(np.max(col_n)) if col_n.size else 0.0
                # Exact symmetric projected matrix T = Q_all^T (H Q_all)
                T_mat = Q_all.T @ HQ_all
                T_mat = 0.5 * (T_mat + T_mat.T)
                th, S_eig = np.linalg.eigh(T_mat)
                ord_t = np.argsort(th)[::-1]
                th = th[ord_t]
                S_eig = S_eig[:, ord_t]
                n_act = int(np.sum(th > edge))
                has_below = bool(th[-1] <= edge)
                if cur_dim >= min_dim and has_below:
                    # Exact residual norms for top (n_act + 1) Ritz pairs (works identically before & after thick restart!)
                    chk_hi = min(cur_dim, max(1, n_act + 1))
                    S_top = S_eig[:, :chk_hi]
                    Res_top = HQ_all @ S_top - (Q_all @ S_top) * th[:chk_hi][None, :]
                    res_norms = np.linalg.norm(Res_top, axis=0)
                    if n_act == 0:
                        if float(th[0] + res_norms[0]) <= edge or float(res_norms[0]) <= 1e-4 * max(edge, 1.0):
                            u = th
                            P = Q_all @ S_eig
                            break
                    else:
                        req_act = eig_tol * np.maximum(np.abs(th[:n_act]), 1.0)
                        act_ok = bool(np.all(res_norms[:n_act] <= req_act))
                        bnd_ok = (n_act >= cur_dim) or (float(th[n_act] + res_norms[n_act]) <= edge) or (float(res_norms[n_act]) <= eig_tol * max(abs(float(th[n_act])), 1.0))
                        if act_ok and bnd_ok:
                            u = th
                            P = Q_all @ S_eig
                            break
                if r_max <= 1e-13:
                    u = th
                    P = Q_all @ S_eig
                    break
                # Thick-Restart (Wu-Simon 2000): compress subspace once cur_dim >= max(128, n_act + 64) keeping top Ritz vectors + exact HQ!
                cap = min(p - 1, max(128, n_act + 64))
                if cur_dim >= cap:
                    k_keep = min(cur_dim - b_cur, max(n_act + 16, 48))
                    if k_keep > 0:
                        S_keep = S_eig[:, :k_keep]
                        Q_buf[:, :k_keep] = Q_all @ S_keep
                        HQ_buf[:, :k_keep] = HQ_all @ S_keep
                        cur_dim = k_keep
                        Q_all = Q_buf[:, :cur_dim]
                        HQ_all = HQ_buf[:, :cur_dim]
                        Q_next = Q_next - Q_all @ (Q_all.T @ Q_next)
                        Q_next = Q_next - Q_all @ (Q_all.T @ Q_next)
                        Q_next, R_next = np.linalg.qr(Q_next, mode="reduced")
                        col_n = np.linalg.norm(R_next, axis=1) if R_next.size else np.empty(0)
                        r_max = float(np.max(col_n)) if col_n.size else 0.0
                        if r_max <= 1e-13:
                            u = th[:k_keep]
                            P = Q_all
                            break
                keep_n = col_n > 1e-12 * max(r_max, 1e-30)
                Q_cur = Q_next[:, keep_n]
            del blk_work, Q_buf, HQ_buf

    if u is None:
        if zc_handles is not None:
            ata_work_buf = np.empty(min(n, 64) * p, dtype=np.float64)
        H = LinearOperator((p, p), matvec=apply, dtype=np.float64)
        k = min(p - 1, max(4, int(np.ceil(np.log2(p)))))
        v0 = mu.sum(axis=0) * scale
        if float(np.linalg.norm(v0)) <= 1e-15:
            v0 = scale.copy()
        while True:
            u, P = eigsh(H, k=k, which="LA", v0=v0, tol=eig_tol)
            if float(u[0]) <= edge or k == p - 1:
                break
            k = min(p - 1, k * 2)

    # Zero-copy handles hold no duplicated float64 matrices; use directly for projection then release.
    ord_e = np.argsort(u)[::-1]
    u = u[ord_e]
    P = P[:, ord_e]
    active = u > edge
    eig = u[active]
    V = P[:, active].copy()
    V[~ix] = 0.0
    upper = float(u[len(eig)]) if len(eig) < len(u) else None
    V_sc = V * scale[:, None]

    r = V_sc.shape[1]
    if r == 0:
        Z = np.zeros((n, 0), dtype=np.float64)
    else:
        shift_mu = mu.mean(axis=0) @ V_sc
        if zc_handles is not None:
            from ._backends import csr_scaled_proj_dense_zero_copy_cpp
            Z = csr_scaled_proj_dense_zero_copy_cpp(
                zc_handles[0], zc_handles[1], zc_handles[2], zc_handles[3], zc_handles[4],
                zc_handles[5], zc_handles[6], inv_L_all, V_sc, shift_mu,
            )
        elif windows:
            Z = Y.project(V_sc)
            Z *= inv_L_all[:, None]
            Z -= shift_mu
        else:
            Z = np.empty((n, r), dtype=np.float64)
            for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
                if sp.issparse(blk):
                    Z[s:e] = np.asarray(blk @ V_sc, dtype=np.float64) * inv_L_all[s:e, None] - shift_mu[None, :]
                else:
                    Z[s:e] = (np.asarray(blk, dtype=np.float64) @ V_sc) * inv_L_all[s:e, None] - shift_mu[None, :]

    diag = {
        "aspect": float(c),
        "boundary": float(edge),
        "rank": int(r),
        "eigen": eig,
        "omitted": upper,
        "nmv": int(calls[0]),
        "L_cell": L,
        "V_sc": V_sc if r > 0 else None,
    }
    return Z, diag

# ---------------------------------------------------------------------------
# 3. Permutation-, rotation-, & degeneracy-invariant canonical directions
# ---------------------------------------------------------------------------
def _canonical_odd_sign(v: np.ndarray, w: np.ndarray | None = None) -> float:
    """Row-permutation-invariant sign (+1.0 or -1.0) via odd central moments (m3 -> m5 -> m7)."""
    if w is None:
        vc = v - float(np.mean(v))
        for deg in (3, 5, 7):
            m = float(np.sum(vc ** deg))
            sc = max(float(np.sum(np.abs(vc) ** deg)), 1e-30)
            if abs(m) > 1e-11 * sc:
                return -1.0 if m < 0.0 else 1.0
    else:
        ws = max(float(np.sum(w)), 1e-30)
        vc = v - float(np.dot(w, v)) / ws
        for deg in (3, 5, 7):
            m = float(np.dot(w, vc ** deg))
            sc = max(float(np.dot(w, np.abs(vc) ** deg)), 1e-30)
            if abs(m) > 1e-11 * sc:
                return -1.0 if m < 0.0 else 1.0
    return 1.0


def _degenerate_block_directions(Z_deg: np.ndarray, w_norm: np.ndarray) -> list[np.ndarray]:
    """O(m)-rotation-invariant unit directions inside a degenerate m-dimensional eigenspace.

    Uses fixed-point 4th-moment kurtosis iteration (FastICA with g(t) = t^3) seeded from
    the O(m)-invariant radial-norm skeleton (farthest-point directions in Z_deg).
    Invariant to arbitrary Q in O(m) even on exact D_4 repeated-eigenvalue symmetries!
    """
    n, m = Z_deg.shape
    if n < 2 or m < 1:
        return []
    # Isotropic scaling (O(m)-invariant): tr(Cov) / m = 1
    var_tr = float(np.sum(w_norm[:, None] * (Z_deg * Z_deg))) / float(m)
    if var_tr <= 1e-24:
        return []
    Zs = Z_deg / np.sqrt(var_tr)
    rn = np.linalg.norm(Zs, axis=1)
    rmax = float(np.max(rn))
    if rmax <= 1e-12:
        return []

    # Build strictly O(m)-invariant seed set from radial-norm shell + greedy angularly farthest points
    # Round rn slightly only for tie detection; collect all max-norm points (symmetric under ties!)
    seeds: list[np.ndarray] = []

    def _add_seed(u_raw: np.ndarray) -> None:
        un = float(np.linalg.norm(u_raw))
        if un <= 1e-12:
            return
        u = u_raw / un
        for s_old in seeds:
            if abs(float(np.dot(u, s_old))) > 1.0 - 1e-6:
                return
        seeds.append(u)

    # 1. All points on the exact maximum radial shell (ties handled symmetrically!)
    top_mask = rn >= rmax * (1.0 - 1e-7)
    for idx in np.flatnonzero(top_mask):
        _add_seed(Zs[idx])

    # 2. Quantile radial shells + farthest angular picks (strictly O(m)-invariant!)
    ord_r = np.argsort(rn)[::-1]
    n_cand = min(n, max(64, 16 * m))
    cand = Zs[ord_r[:n_cand]]
    cn = rn[ord_r[:n_cand]]
    valid_c = cn > 1e-9 * rmax
    cand_u = cand[valid_c] / cn[valid_c, None]
    if len(cand_u) > 0:
        if not seeds:
            _add_seed(cand_u[0])
        target_seeds = min(len(cand_u), max(12, 4 * m))
        while len(seeds) < target_seeds:
            S_mat = np.vstack(seeds)  # (k, m)
            max_cos = np.max(np.abs(cand_u @ S_mat.T), axis=1)
            min_cos = float(np.min(max_cos))
            if min_cos > 1.0 - 1e-4:
                break
            # Add all points tied at the minimum max-cosine (symmetric under D_4 ties!)
            pick_idx = np.flatnonzero(max_cos <= min_cos + 1e-7)
            added = 0
            for pi in pick_idx:
                before = len(seeds)
                _add_seed(cand_u[pi])
                added += len(seeds) - before
            if added == 0:
                break

    # 3. Fixed-point 4th-moment kurtosis iteration (FastICA g(t)=t^3) from every seed!
    # Also include pairwise sums/differences of converged axes (captures diagonal ridges!)
    conv_dirs: list[np.ndarray] = []

    def _add_conv(u_raw: np.ndarray) -> None:
        un = float(np.linalg.norm(u_raw))
        if un <= 1e-12:
            return
        u = u_raw / un
        for u_old in conv_dirs:
            if abs(float(np.dot(u, u_old))) > 1.0 - 1e-5:
                return
        conv_dirs.append(u)

    for u0 in seeds:
        u = u0.copy()
        for _ in range(30):
            proj = Zs @ u
            # FastICA kurtosis fixed-point update: E[z (u^T z)^3] - 3 u
            g_vec = (w_norm * (proj ** 3)) @ Zs - 3.0 * u
            gn = float(np.linalg.norm(g_vec))
            if gn <= 1e-12:
                break
            u_next = g_vec / gn
            if 1.0 - abs(float(np.dot(u, u_next))) < 1e-12:
                u = u_next
                break
            u = u_next
        _add_conv(u)

    # Include pure-4th-moment power iteration (maximizes E[(u^T z)^4] directly) from each seed
    for u0 in seeds:
        u = u0.copy()
        for _ in range(30):
            proj = Zs @ u
            g_vec = (w_norm * (proj ** 3)) @ Zs
            gn = float(np.linalg.norm(g_vec))
            if gn <= 1e-12:
                break
            u_next = g_vec / gn
            if 1.0 - abs(float(np.dot(u, u_next))) < 1e-12:
                u = u_next
                break
            u = u_next
        _add_conv(u)

    # Also include normalized sums/differences of the first <= m orthogonalized directions (O(m)-invariant!)
    base_k = min(len(conv_dirs), m)
    for i in range(base_k):
        for j in range(i + 1, base_k):
            _add_conv(conv_dirs[i] + conv_dirs[j])
            _add_conv(conv_dirs[i] - conv_dirs[j])

    # Fallback: if purely isotropic Gaussian with zero 4th cumulant, seeds themselves are O(m)-invariant
    if not conv_dirs:
        conv_dirs = seeds[: max(2 * m, 4)]

    # Project and sign-canonicalize via odd moments
    out_projs: list[np.ndarray] = []
    for u in conv_dirs:
        v = Z_deg @ u
        v = v * _canonical_odd_sign(v, w_norm)
        out_projs.append(v)
    return out_projs


def _invariant_projection_directions(X_node: np.ndarray, w_node: np.ndarray | None = None) -> list[np.ndarray]:
    """Return a list of strictly O(p)-rotation-invariant 1D projections of X_node.

    Simple eigenvalues yield their exact local principal axes; any degenerate
    eigenvalue block (gap <= 1e-5 * l_max) uses O(m)-invariant 4th-moment directions.
    Zero dependence on input coordinate axes!
    """
    n, p = X_node.shape
    if n < 2 or p < 1:
        return []
    if w_node is None:
        w_norm = np.full(n, 1.0 / float(n), dtype=np.float64)
        Z = X_node - X_node.mean(axis=0, keepdims=True)
    else:
        ws = max(float(np.sum(w_node)), 1e-30)
        w_norm = np.asarray(w_node, dtype=np.float64) / ws
        Z = X_node - (w_norm @ X_node)[None, :]

    C_loc = Z.T @ (w_norm[:, None] * Z)
    C_loc = 0.5 * (C_loc + C_loc.T)
    evals, evecs = np.linalg.eigh(C_loc)
    ord_e = np.argsort(evals)[::-1]
    evals = evals[ord_e]
    evecs = evecs[:, ord_e]
    l_max = float(evals[0]) if len(evals) > 0 else 0.0
    if l_max <= 1e-18:
        return []
    tol_pos = l_max * float(np.finfo(float).eps) * max(n, p)
    n_act = int(np.sum(evals > tol_pos))
    if n_act == 0:
        return []

    # Group active eigenvalues into degenerate blocks only when local relative gap <= 1e-7 * evals[i-1]
    # (triggers on exact & near-degenerate <=1e-8 bridges like D_4, never merging well-separated tail modes!)
    deg_tol = max(1e-7, float(np.finfo(float).eps) * max(n, p))
    blocks: list[tuple[int, int]] = []
    bs = 0
    for i in range(1, n_act):
        if (evals[i - 1] - evals[i]) > deg_tol * evals[i - 1]:
            blocks.append((bs, i))
            bs = i
    blocks.append((bs, n_act))

    projs: list[np.ndarray] = []
    for b0, b1 in blocks:
        if b1 - b0 == 1:
            v = Z @ evecs[:, b0]
            v = v * _canonical_odd_sign(v, w_norm)
            projs.append(v)
        else:
            Z_deg = Z @ evecs[:, b0:b1]
            projs.extend(_degenerate_block_directions(Z_deg, w_norm))
    return projs


def orient_within_donor(X: np.ndarray, w: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, dict]:
    """Exposure-weighted, donor-demeaned scatter frame with permutation-invariant odd-moment signs."""
    n, p = X.shape
    if p == 0:
        return np.zeros((n, 0), dtype=np.float64), {
            "eigen": np.empty(0), "mingap": None, "resolved": True, "radius": np.empty(0), "residual": 0.0,
        }
    T = np.bincount(d, weights=w)
    pos = T > 0.0
    D_act = int(np.sum(pos))
    if D_act == 0:
        return X.copy(), {
            "eigen": np.zeros(p), "mingap": 0.0, "resolved": False, "radius": np.linalg.norm(X, axis=0), "residual": 0.0,
        }
    m = w / np.where(pos[d], T[d], 1.0)
    B = sp.csr_matrix((m, (d, np.arange(n))), shape=(len(T), n))
    U = B @ X
    V = X - U[d]
    Z = X - U[pos].mean(axis=0)
    G = (V.T @ (m[:, None] * V)) / float(D_act)
    G = 0.5 * (G + G.T)
    L, R = np.linalg.eigh(G)
    L = L[::-1]
    R = R[:, ::-1]
    Y = Z @ R
    # Row-permutation-invariant odd-moment sign canonicalization (zero argmax row-index tie bug!)
    Q_or = R.copy()
    for j in range(p):
        sgn = _canonical_odd_sign(Y[:, j], m)
        Y[:, j] *= sgn
        Q_or[:, j] *= sgn
    length = np.linalg.norm(Y, axis=0)
    scale = float(np.max(np.abs(L))) if p > 0 else 0.0
    gap = float(np.min(L[:-1] - L[1:])) if p > 1 else None
    diag = {
        "eigen": L,
        "mingap": gap,
        "resolved": bool(gap is None or gap > float(np.finfo(float).eps) * max(n, p) * scale),
        "radius": length,
        "residual": float(np.linalg.norm(G @ R - R * L[None, :], ord="fro")),
        "Q_or": Q_or,
    }
    return Y, diag


# ---------------------------------------------------------------------------
# 4. Donor-conditioned 7/9 unimodal valley split (rotation-invariant)
# ---------------------------------------------------------------------------
def _beta_unimodal(p: float) -> float:
    return 1.0 - 1.0 / (UNIMODAL_BOUND_DENOM * max(p, 1.0 - p))


def _scan_valley(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = min(len(a), len(b))
    h = np.arange(1, k + 1, dtype=np.float64)
    a = a[:k]
    b = b[:k]
    p_s = a.cumsum()
    q_s = b.cumsum()
    num = (p_s - q_s) ** 2
    den = 2.0 * h * (a * a + b * b).cumsum() - (p_s + q_s) ** 2
    r = np.divide(num, den, out=np.zeros_like(num), where=den > 0.0)
    gain = h * (np.log1p(h * (1.0 - _beta_unimodal(0.5))) - np.log1p(h * (1.0 - r)))
    return r, gain


def _best_cut_1d(v: np.ndarray):
    """Exact 1D Ward split with symmetric center-most tie-breaking (invariant to v -> -v)."""
    n = len(v)
    if n < 2:
        return None
    order = np.argsort(v, kind="mergesort")
    x = v[order]
    if x[-1] == x[0]:
        return None
    z = x - float(np.mean(x))
    z2 = float(np.dot(z, z))
    if z2 <= 0.0:
        return None
    s = z.cumsum()[:-1]
    t = np.arange(1, n, dtype=np.float64)
    denom = t * (n - t) * z2 / float(n)
    obj = (s * s) / denom
    obj[np.diff(x) == 0.0] = -np.inf
    omax = float(np.max(obj))
    if not np.isfinite(omax):
        return None
    tied = np.flatnonzero(obj >= omax * (1.0 - 1e-12))
    if len(tied) > 1:
        i = int(tied[np.argmin(np.abs((tied + 1).astype(np.float64) - 0.5 * n))])
    else:
        i = int(tied[0])
    lab = np.zeros(n, dtype=bool)
    lab[order[i + 1 :]] = True
    return lab, float(obj[i]), order, i + 1


def _proposals_invariant(X: np.ndarray):
    """Strictly O(p)-rotation-invariant projection-pursuit split proposals."""
    n, p = X.shape
    Z = X - X.mean(axis=0, keepdims=True)
    l, V = np.linalg.eigh(Z.T @ Z)
    l_max = float(l.max()) if len(l) > 0 else 0.0
    if l_max <= 0.0:
        return
    use = l > l_max * float(np.finfo(float).eps) * max(n, p)
    if not np.any(use):
        return
    F = Z @ (V[:, use] / np.sqrt(l[use]))

    init_dirs = _invariant_projection_directions(X)
    for j, v0 in enumerate(init_dirs):
        seen: set[bytes] = set()
        v = v0.copy()
        hist = []
        prev = None
        for _it in range(MAX_PROPOSAL_ITERS):
            r = _best_cut_1d(v)
            if r is None:
                break
            y, val, order, t = r
            # Canonical bit-key invariant to label swap (y vs ~y)
            k_pos = np.packbits(y).tobytes()
            k_neg = np.packbits(~y).tobytes()
            key = k_pos if k_pos <= k_neg else k_neg
            hist.append(val)
            if key == prev:
                yield v, order, t, {"it": len(hist), "initial": j, "full": val, "initial_R": hist[0]}
                break
            if key in seen:
                break
            seen.add(key)
            prev = key
            v = F @ (F.T @ y.astype(np.float64))
            v = v * _canonical_odd_sign(v)


def _donor_valley_evidence(v: np.ndarray, d: np.ndarray, order: np.ndarray, t: int):
    """Exact D-invariant Uniform-null centered & delta-method standardized Z(h)^2 / 2 for h >= 2."""
    j = d[order]
    u, S = np.unique(j, return_counts=True)
    N_l = np.bincount(j[:t], minlength=int(j.max()) + 1)[u]
    ix = np.argsort(j, kind="stable")
    values = v[order[ix]]
    H = []
    ids = []
    ptr = 0
    for g_id, n_g, k_g in zip(u, S, N_l):
        x = values[ptr : ptr + n_g]
        ptr += n_g
        if k_g < 2 or (n_g - k_g) < 2:
            continue
        m = 0.5 * (x[k_g - 1] + x[k_g])
        _, z = _scan_valley(x[:k_g][::-1] - m, x[k_g:] - m)
        H.append(z[1:])  # drop h=1 (r_1 == 1 identically, SD == 0)
        ids.append(g_id)
    r_max = max((len(z) for z in H), default=0)
    if r_max == 0:
        return 0.0, {"h": 0, "evidence": np.empty(0), "donors": np.empty(0, dtype=int)}
    hs = np.arange(2, r_max + 2, dtype=np.float64)
    one_m_beta = 1.0 - _beta_unimodal(0.5)
    e_1mr = (hs - 1.0) / (4.0 * hs - 1.0)
    he = hs * e_1mr
    mu_u = hs * (np.log1p(hs * one_m_beta) - np.log1p(he))
    dg_dr = (hs * hs) / (1.0 + he)
    var_u = (dg_dr * dg_dr) * (3.0 / (80.0 * hs))

    D_sp = len(H)
    if D_sp < 2:
        return 0.0, {"h": 0, "evidence": np.empty(0), "donors": np.empty(0, dtype=int)}
    Z_mat = np.empty((D_sp, r_max), dtype=np.float64)
    V_mat = np.empty((D_sp, r_max), dtype=np.float64)
    for i_d, z in enumerate(H):
        m_l = len(z)
        zc = z - mu_u[:m_l]
        Z_mat[i_d, :m_l] = zc
        V_mat[i_d, :m_l] = var_u[:m_l]
        if m_l < r_max:
            Z_mat[i_d, m_l:] = zc[-1]
            V_mat[i_d, m_l:] = var_u[m_l - 1]
    max_c = np.max(Z_mat, axis=0)
    is_max = (Z_mat == max_c[None, :])
    var_at_max = np.min(np.where(is_max, V_mat, np.inf), axis=0)
    net = np.maximum(np.sum(Z_mat, axis=0) - max_c, 0.0)
    v_net = np.maximum(np.sum(V_mat, axis=0) - var_at_max, 1e-12)
    s_pool = np.where(net > 0.0, 0.5 * (net * net) / v_net, 0.0)
    z_std = Z_mat / np.sqrt(np.maximum(V_mat, 1e-12))
    z2 = np.maximum(np.partition(z_std, D_sp - 2, axis=0)[D_sp - 2], 0.0)
    pair_pen = float(np.log(0.5 * D_sp * (D_sp - 1)))
    s_pair = np.maximum(z2 * z2 - pair_pen, 0.0)
    score = np.maximum(np.maximum(s_pool, s_pair) - float(np.log(2.0)), 0.0)
    best = int(np.argmax(score))
    return float(score[best]), {"h": best + 2, "evidence": Z_mat[:, best], "donors": np.array(ids, dtype=int)}


def _search_unimodal_split(X: np.ndarray, d: np.ndarray, use_local_pr: bool = False):
    from ._backends import proposals_search_batch_cpp
    n, p = X.shape
    if use_local_pr and p > 2 and n >= 4:
        # Exact O(p)-rotation-, shift-, and scale-invariant local participation ratio p_loc = ceil((sum l)^2 / sum(l^2)):
        # restricts BOTH the split search subspace and the MDL penalty cost(p_loc) 1-to-1 at child leaves so a 2-lineage
        # child leaf is not penalized for 30+ dead orthogonal PCs from other organ lineages (while keeping full p at root).
        Z_pr = X - X.mean(axis=0, keepdims=True)
        l_pr, V_pr = np.linalg.eigh(Z_pr.T @ Z_pr)
        l_pr = np.maximum(l_pr, 0.0)
        ls_pr = float(np.sum(l_pr))
        if ls_pr > 1e-30:
            p_loc = max(1, min(p, int(np.ceil((ls_pr * ls_pr) / max(float(np.sum(l_pr * l_pr)), 1e-30)))))
            if p_loc < p:
                X = Z_pr @ V_pr[:, p - p_loc:]
                p = p_loc
    u_d, d_dense = np.unique(d, return_inverse=True)
    D_loc = len(u_d)
    if D_loc < 2 or p == 0 or n < 2:
        return None, {"n": n, "p": p, "D": D_loc, "score": None}
    cost = float(np.log(p * n * n) + 0.5 * (p - 1) * np.log(n))

    Z = X - X.mean(axis=0, keepdims=True)
    l, V = np.linalg.eigh(Z.T @ Z)
    l_max = float(l.max()) if len(l) > 0 else 0.0
    if l_max <= 0.0:
        return None, {"n": n, "p": p, "D": D_loc, "score": None}
    use = l > l_max * float(np.finfo(float).eps) * max(n, p)
    if not np.any(use):
        return None, {"n": n, "p": p, "D": D_loc, "score": None}
    F = Z @ (V[:, use] / np.sqrt(l[use]))
    init_dirs = _invariant_projection_directions(X)
    if not init_dirs:
        return None, {"n": n, "p": p, "D": D_loc, "score": None}

    U_init = np.vstack(init_dirs)
    del init_dirs, Z
    cpp_res = proposals_search_batch_cpp(F, U_init, d_dense.astype(np.int64), D_loc, unimodal_denom=UNIMODAL_BOUND_DENOM, max_iter=MAX_PROPOSAL_ITERS)
    winner = -np.inf
    summary: dict = {}
    lab = None
    count = 0
    if cpp_res is not None:
        sc_arr, h_arr, sz_arr, lb_arr = cpp_res
        for j in range(len(sc_arr)):
            val = float(sc_arr[j])
            if not np.isfinite(val):
                continue
            count += 1
            if winner == -np.inf or val > winner + 1e-12 * max(abs(winner), 1.0):
                winner = val
                lab = lb_arr[j].astype(bool)
                summary = {"size": int(sz_arr[j]), "h": int(h_arr[j]), "initial": j}
    else:
        for v, order, t, extra in _proposals_invariant(X):
            value, rec = _donor_valley_evidence(v, d, order, t)
            count += 1
            if winner == -np.inf or value > winner + 1e-12 * max(abs(winner), 1.0):
                winner = value
                lab = np.zeros(n, dtype=bool)
                lab[order[:t]] = True
                summary = {"size": t, **rec, **extra}
    summary.update(cost=cost, n=n, p=p, D=D_loc, paths=count, objective=winner, score=winner - cost)
    return (lab if winner > cost else None), summary


def _mahalanobis_leaf_assign(Y: np.ndarray, L: np.ndarray, s_init: np.ndarray) -> np.ndarray:
    """One-step GL(p)-invariant pooled-within-leaf Mahalanobis (Fisher-LDA) assignment.

    Reassigns each cell once to its nearest leaf centroid in the pooled within-leaf
    exposure-weighted covariance metric Sigma_W^{-1}: preserves elongated within-state
    geometry (zero re-cutting) while eliminating greedy binary-tree boundary steals
    and preserving exact O(p) rotation invariance on symmetric manifolds.
    """
    K = int(s_init.max()) + 1
    if K <= 1 or Y.shape[1] == 0:
        return s_init.copy()
    w = np.asarray(L, dtype=np.float64)
    w = np.where(w > 0.0, w, 1.0)
    n, p = Y.shape
    # Center globally first so shifts up to 1e12+ never suffer floating-point cancellation
    y_center = np.average(Y, axis=0, weights=w)
    Yc = Y - y_center[None, :]
    mu = np.zeros((K, p), dtype=np.float64)
    active_k = []
    for k in range(K):
        mk = (s_init == k)
        if np.any(mk):
            mu[k] = np.average(Yc[mk], axis=0, weights=w[mk])
            active_k.append(k)
    if len(active_k) < 2:
        return s_init.copy()
    R = Yc - mu[s_init]
    Sw = (R.T * (w / max(float(np.sum(w)), 1e-30))) @ R
    Sw = 0.5 * (Sw + Sw.T)
    ev, V = np.linalg.eigh(Sw)
    ev_max = float(ev.max()) if len(ev) > 0 else 0.0
    if ev_max <= 0.0:
        return s_init.copy()
    keep = ev > ev_max * float(np.finfo(float).eps) * max(n, p)
    if not np.any(keep):
        return s_init.copy()
    W_wh = V[:, keep] / np.sqrt(ev[keep])[None, :]
    Yw = Yc @ W_wh
    cw = mu[active_k] @ W_wh
    cw_mean = cw.mean(axis=0, keepdims=True)
    Yw_c = Yw - cw_mean
    cw_c = cw - cw_mean
    d2 = np.sum(Yw_c * Yw_c, axis=1, keepdims=True) + np.sum(cw_c * cw_c, axis=1)[None, :] - 2.0 * (Yw_c @ cw_c.T)
    s_out = np.asarray(active_k, dtype=np.int64)[np.argmin(d2, axis=1)]
    _, s_out = np.unique(s_out, return_inverse=True)
    return s_out.astype(np.int64)


def _cut_1d_em_py(x: np.ndarray, s2_shot: np.ndarray | None, t_ward: int, max_iter: int = 200) -> int:
    """Pure-NumPy twin of C++ cut_1d_em_c (exact symmetric interior Bayes crossing x* in (m0, m1))."""
    n = len(x)
    if n < 4 or t_ward <= 1 or t_ward >= n - 1 or x[-1] <= x[0]:
        return int(t_ward)
    xm = 0.5 * (float(x[0]) + float(x[-1]))
    xs = x - xm
    mu = float(np.mean(xs))
    z2 = float(np.sum((xs - mu) ** 2))
    if z2 <= 0.0:
        return int(t_ward)
    eps_v = z2 / float(n * n)
    w0 = float(t_ward) / float(n)
    w1 = 1.0 - w0
    m0 = float(np.mean(xs[:t_ward]))
    m1 = float(np.mean(xs[t_ward:]))
    s2 = np.zeros(n, dtype=np.float64) if s2_shot is None else np.asarray(s2_shot, dtype=np.float64)
    vb0 = max(float(np.mean((xs[:t_ward] - m0) ** 2 - s2[:t_ward])), eps_v)
    vb1 = max(float(np.mean((xs[t_ward:] - m1) ** 2 - s2[t_ward:])), eps_v)
    tol = 1e-10 * (1.0 + float(np.sqrt(z2 / float(n))))
    for _ in range(int(max_iter)):
        lw0 = float(np.log(max(w0, 1e-12)))
        lw1 = float(np.log(max(w1, 1e-12)))
        v0 = vb0 + s2
        v1 = vb1 + s2
        lp0 = lw0 - 0.5 * (np.log(v0) + ((xs - m0) ** 2) / v0)
        lp1 = lw1 - 0.5 * (np.log(v1) + ((xs - m1) ** 2) / v1)
        ml = np.maximum(lp0, lp1)
        e0 = np.exp(lp0 - ml)
        e1 = np.exp(lp1 - ml)
        den = e0 + e1
        p0 = e0 / den
        p1 = e1 / den
        s0 = float(np.sum(p0))
        s1 = float(np.sum(p1))
        if s0 < 2.0 or s1 < 2.0:
            break
        q0 = p0 / v0
        q1 = p1 / v1
        nm0 = float(np.sum(q0 * xs)) / max(float(np.sum(q0)), 1e-30)
        nm1 = float(np.sum(q1 * xs)) / max(float(np.sum(q1)), 1e-30)
        nvb0 = max(float(np.sum(p0 * (((xs - nm0) ** 2) - s2))) / s0, eps_v)
        nvb1 = max(float(np.sum(p1 * (((xs - nm1) ** 2) - s2))) / s1, eps_v)
        nw0 = s0 / float(n)
        nw1 = s1 / float(n)
        diff = abs(nm0 - m0) + abs(nm1 - m1) + abs(nvb0 - vb0) + abs(nvb1 - vb1)
        m0, m1, vb0, vb1, w0, w1 = nm0, nm1, nvb0, nvb1, nw0, nw1
        if diff <= tol:
            break
    if m0 > m1:
        m0, m1 = m1, m0
        vb0, vb1 = vb1, vb0
        w0, w1 = w1, w0
    s2_med = float(np.median(s2)) if s2_shot is not None else 0.0
    v0m = vb0 + s2_med
    v1m = vb1 + s2_med
    lw0 = float(np.log(max(w0, 1e-12))) - 0.5 * float(np.log(v0m))
    lw1 = float(np.log(max(w1, 1e-12))) - 0.5 * float(np.log(v1m))
    def _f_diff(xv: float) -> float:
        return (lw1 - 0.5 * ((xv - m1) ** 2) / v1m) - (lw0 - 0.5 * ((xv - m0) ** 2) / v0m)
    if not (_f_diff(m0) < 0.0 and _f_diff(m1) > 0.0):
        return int(t_ward)
    lo, hi = m0, m1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _f_diff(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    x_star = 0.5 * (lo + hi)
    t_lo = int(np.searchsorted(xs, x_star, side="left"))
    t_hi = int(np.searchsorted(xs, x_star, side="right"))
    t_em = t_lo if abs(t_lo - 0.5 * n) <= abs(t_hi - 0.5 * n) else t_hi
    if t_em <= 1 or t_em >= n - 1 or x[t_em] <= x[t_em - 1]:
        return int(t_ward)
    return int(t_em)


def _cut_1d_em(x_sorted: np.ndarray, s2_sorted: np.ndarray | None, t_ward: int, max_iter: int = 200) -> int:
    from ._backends import cut_1d_em_cpp
    res = cut_1d_em_cpp(x_sorted, s2_sorted, t_ward, max_iter=max_iter)
    if res is not None:
        return int(res)
    return _cut_1d_em_py(x_sorted, s2_sorted, t_ward, max_iter=max_iter)


def _exact_shot_var_batch(
    Y_raw,
    V_sc: np.ndarray | None,
    Q_or: np.ndarray | None,
    L_cell: np.ndarray | None,
    idx_rows: np.ndarray | None,
    U_yo: np.ndarray,
    n_cells: int,
    chunk_size: int = 16_384,
) -> np.ndarray:
    """Exact conditional Poisson shot-noise variance s2_shot(i, m) = (X_i @ (V_sc Q_or u_m)^2) / L_i^2."""
    from .math_core import iter_row_chunks
    M = U_yo.shape[1]
    n_out = len(idx_rows) if idx_rows is not None else n_cells
    if Y_raw is None or V_sc is None or Q_or is None or L_cell is None or len(L_cell) != n_cells:
        return np.zeros((n_out, M), dtype=np.float64)
    A = V_sc @ (Q_or @ U_yo)  # (p_genes, M)
    A2 = A * A
    L_sub = np.maximum(L_cell[idx_rows] if idx_rows is not None else L_cell, 1.0)
    from ._windows import RowWindows
    if isinstance(Y_raw, RowWindows):
        num = Y_raw.project(A2, idx_rows)
        return np.maximum(num / (L_sub[:, None] ** 2), 0.0)
    if sp.isspmatrix_csr(Y_raw) or isinstance(Y_raw, sp.csr_array):
        from ._backends import csr_shot_var_batch_zero_copy_cpp
        sv_cpp = csr_shot_var_batch_zero_copy_cpp(Y_raw, idx_rows, L_sub, A2)
        if sv_cpp is not None:
            return sv_cpp
    if idx_rows is None:
        if sp.issparse(Y_raw):
            num = np.asarray(Y_raw @ A2, dtype=np.float64)
        else:
            num = np.empty((n_cells, M), dtype=np.float64)
            cs = min(chunk_size, 1024)
            for s, e, blk in iter_row_chunks(Y_raw, chunk_size=cs):
                if sp.issparse(blk):
                    num[s:e] = np.asarray(blk @ A2, dtype=np.float64)
                else:
                    num[s:e] = np.asarray(blk, dtype=np.float64) @ A2
    else:
        if sp.issparse(Y_raw):
            num = np.asarray(Y_raw[idx_rows] @ A2, dtype=np.float64)
        elif isinstance(Y_raw, np.ndarray):
            num = np.empty((len(idx_rows), M), dtype=np.float64)
            cs = 1024
            for off in range(0, len(idx_rows), cs):
                sub_i = idx_rows[off:off + cs]
                num[off:off + len(sub_i)] = np.asarray(Y_raw[sub_i], dtype=np.float64) @ A2
        else:
            # Backed h5ad / Zarr / Dask streaming slice
            inv_map = np.full(n_cells, -1, dtype=np.int64)
            inv_map[idx_rows] = np.arange(len(idx_rows), dtype=np.int64)
            num = np.zeros((len(idx_rows), M), dtype=np.float64)
            for s, e, blk in iter_row_chunks(Y_raw, chunk_size=min(chunk_size, 4096)):
                loc_dst = inv_map[s:e]
                keep_loc = loc_dst >= 0
                if np.any(keep_loc):
                    if sp.issparse(blk):
                        num[loc_dst[keep_loc]] = np.asarray(blk[keep_loc] @ A2, dtype=np.float64)
                    else:
                        num[loc_dst[keep_loc]] = np.asarray(blk[keep_loc], dtype=np.float64) @ A2
    return np.maximum(num / (L_sub[:, None] ** 2), 0.0)


def _joint_unimodal_tree(
    X: np.ndarray,
    d: np.ndarray,
    shot_ctx: tuple | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Donor-replicated unimodal valley tree gated by exact 7/9 theorem (C++ Ward search)
    and placed at the exact 1D shot-noise-debiased heteroscedastic EM crossover."""
    n_tot = len(d)
    from ._windows import RowWindows
    def axis(node):
        name,take=node
        Xn = X if len(take)==n_tot else X[take]
        dn = d[take]
        y, b = _search_unimodal_split(Xn, dn, use_local_pr=(len(take) < n_tot))
        b["split"] = y is not None
        if y is None:
            return b,None,None
        # Refine ONLY the winning accepted split via fast C++ 1D shot-noise-debiased EM!
        n_loc = len(take)
        n_l = int(np.sum(y))
        n_r = n_loc - n_l
        if n_l >= 2 and n_r >= 2:
            # Recover exact Ward converged axis in node's whitened space F!
            Xn_c = Xn - Xn.mean(axis=0, keepdims=True)
            cov = (Xn_c.T @ Xn_c) / float(n_loc)
            cov = 0.5 * (cov + cov.T)
            ev, Vn = np.linalg.eigh(cov)
            em = float(ev.max()) if len(ev) else 0.0
            keep = ev > em * float(np.finfo(float).eps) * max(n_loc, Xn.shape[1]) if em > 0.0 else np.zeros(0, dtype=bool)
            if np.any(keep):
                W_node = Vn[:, keep] / np.sqrt(ev[keep])[None, :]
                Fn = Xn_c @ W_node
                u_f = Fn[y].mean(axis=0) - Fn[~y].mean(axis=0)
                un = float(np.linalg.norm(u_f))
                if un > 1e-12:
                    u_f = u_f / un
                    # Orient canonically so mean(left) < mean(right)
                    v_win = Fn @ u_f
                    if float(np.mean(v_win[y])) > float(np.mean(v_win[~y])):
                        u_f = -u_f
                        v_win = -v_win
                    bc_res = _best_cut_1d(v_win)
                    if bc_res is not None:
                        order, t_ward = bc_res[2], int(bc_res[3])
                        xs = v_win[order]
                    else:
                        order, t_ward, xs = None, 0, None
                    if order is not None and 1 < t_ward < n_loc - 1:
                        return b,y,(order,t_ward,xs,W_node @ u_f)
        return b,y,None

    states=[((),np.arange(n_tot,dtype=np.int64))]
    leaves={}; trace={}
    while states:
        paths=[]; axes=[]; positions={}; nxt=[]
        ledger = [(node, axis(node)) for node in states]
        for (name,take),(b,y,prepared) in ledger:
            trace[name]=b
            if y is None:
                leaves[name]=take
                continue
            paths.append((name,take,y,prepared))
            if prepared is not None:
                positions[name]=len(axes)
                axes.append(prepared[-1][:,None])
        use_wave=False
        if shot_ctx is not None and axes:
            Y_raw,V_sc,Q_or,L_cell=shot_ctx
            use_wave=(isinstance(Y_raw,RowWindows) and Y_raw.lengths is not None
                      and np.dtype(np.intp).itemsize==8 and Q_or is not None and
                      L_cell is not None and len(L_cell)==n_tot)
            if use_wave:
                columns=np.full(n_tot,-1,dtype=np.int32)
                for name,take,y,prepared in paths:
                    if prepared is not None: columns[take]=positions[name]
                # Multiply each axis as the reference GEMV, never a GEMM that
                # could change the last bit beside a tied Ward split.
                coef=np.empty((len(axes),V_sc.shape[0]))
                for i,u in enumerate(axes):
                    a=V_sc @ (Q_or @ u);coef[i]=(a*a)[:,0]
                shot=Y_raw.wave(columns,coef)
                del coef,columns
        for name,take,y,prepared in paths:
            if prepared is not None:
                order,t_ward,xs,u_yo=prepared
                s2_sh=None
                if shot_ctx is not None:
                    if use_wave:
                        L_sub=np.maximum(L_cell[take],1.)
                        s2_sh=np.maximum(shot[take]/(L_sub**2),0.)[order]
                    else:
                        s2_sh=_exact_shot_var_batch(Y_raw,V_sc,Q_or,L_cell,take,u_yo[:,None],n_tot)[:,0][order]
                t_em=_cut_1d_em(xs,s2_sh,t_ward,max_iter=200)
                if 0<t_em<len(y):
                    y=np.zeros(len(take),dtype=bool)
                    y[order[:t_em]]=True
            # The stack-based reference visits right children first. Sorting
            # path tuples restores both its diagnostic order and state labels.
            nxt.extend(((name+(0,),take[~y]),(name+(1,),take[y])))
        if use_wave: del shot
        states=nxt
    lab=np.zeros(n_tot,dtype=np.int64)
    for i,key in enumerate(sorted(leaves)):lab[leaves[key]]=i
    return lab,[trace[key] for key in sorted(trace)]


def _pair1d_eb_leaf_assign(
    Y: np.ndarray,
    L: np.ndarray,
    s_init: np.ndarray,
    d: np.ndarray,
    shot_ctx: tuple | None = None,
    neff_group: np.ndarray | None = None,
) -> np.ndarray:
    """GL(p)- & O(p)-invariant 1-pass shot-debiased centroid-span Kish-Bartlett EB-QDA leaf assignment."""
    K = int(s_init.max()) + 1
    if K <= 1 or Y.shape[1] == 0:
        return s_init.copy()
    N, p = Y.shape
    w = np.asarray(L, dtype=np.float64)
    w = np.where(w > 0.0, w, 1.0)
    W_tot = float(np.sum(w))
    y_center = np.average(Y, axis=0, weights=w)
    Yc = Y - y_center[None, :]
    mu_init = np.zeros((K, p), dtype=np.float64)
    n_act0 = 0
    for k in range(K):
        mk = (s_init == k)
        if np.any(mk):
            mu_init[k] = np.average(Yc[mk], axis=0, weights=w[mk])
            n_act0 += 1
    if n_act0 < 2:
        return s_init.copy()

    # Exact GL(p)-invariant pooled-within-leaf whitener
    R0 = Yc - mu_init[s_init]
    Sw = (R0.T * (w / max(W_tot, 1e-30))) @ R0
    del R0
    Sw = 0.5 * (Sw + Sw.T)
    ev, V = np.linalg.eigh(Sw)
    ev_max = float(ev.max()) if len(ev) > 0 else 0.0
    if ev_max <= 0.0:
        return s_init.copy()
    keep = ev > ev_max * float(np.finfo(float).eps) * max(N, p)
    if not np.any(keep):
        return s_init.copy()
    W_wh = V[:, keep] / np.sqrt(ev[keep])[None, :]
    Z_or = Yc @ W_wh  # (N, p_wh)
    del Yc
    p_wh = Z_or.shape[1]

    d_arr = np.asarray(d, dtype=np.int64)
    g_arr = np.asarray(neff_group, dtype=np.int64) if neff_group is not None else d_arr
    D_g = int(g_arr.max()) + 1 if len(g_arr) > 0 else 1

    use_shot = (shot_ctx is not None and shot_ctx[0] is not None and shot_ctx[1] is not None)
    if use_shot:
        Y_raw_c, V_sc_c, Q_or_c, L_ctx_c = shot_ctx

    def _shot_proj_batch(U_wh_mat: np.ndarray) -> np.ndarray:
        """Exact conditional Poisson shot-noise variance along columns of U_wh_mat (p_wh x m)."""
        if not use_shot:
            return np.zeros((N, U_wh_mat.shape[1]), dtype=np.float64)
        U_y = W_wh @ U_wh_mat  # (p, m) in Y (= Q_or) coordinates
        return np.maximum(_exact_shot_var_batch(Y_raw_c, V_sc_c, Q_or_c, L_ctx_c, None, U_y, N), 0.0)

    def _kish_neff_by_group(mask: np.ndarray) -> float:
        wm = w[mask]
        tot = float(np.sum(wm))
        if tot <= 0.0:
            return 0.0
        dg = np.bincount(g_arr[mask], weights=wm, minlength=D_g)
        dg = dg[dg > 0.0]
        s2 = float(np.sum(dg * dg))
        return (tot * tot) / max(s2, 1e-30)

    s_cur = s_init.copy()
    for _em in range(1):
        mu_k = np.zeros((K, p_wh), dtype=np.float64)
        neff_k = np.zeros(K, dtype=np.float64)
        wk_tot = np.zeros(K, dtype=np.float64)
        for k in range(K):
            mk = (s_cur == k)
            if not np.any(mk):
                continue
            wk = w[mk]
            wt = float(np.sum(wk))
            wk_tot[k] = wt
            mu_k[k] = (wk @ Z_or[mk]) / max(wt, 1e-30)
            neff_k[k] = _kish_neff_by_group(mk)

        active = np.where(wk_tot > 0.0)[0]
        if len(active) < 2:
            break
        mu_bar = (wk_tot[active] @ mu_k[active]) / float(np.sum(wk_tot[active]))
        C_cent = mu_k[active] - mu_bar[None, :]
        _, svals, Vt = np.linalg.svd(C_cent, full_matrices=False)
        smax = float(svals[0]) if len(svals) > 0 else 0.0
        d_K = int(np.sum(svals > 1e-10 * max(smax, 1e-12)))
        if d_K < 1:
            break
        U_K = Vt[:d_K].T  # (p_wh, d_K)
        Z_sub = Z_or @ U_K
        del Z_or
        mu_sub = mu_k @ U_K
        s2_uk_tot = np.sum(_shot_proj_batch(U_K), axis=1) if use_shot else np.zeros(N, dtype=np.float64)
        d_perp = d_K - 1

        pairs = []
        u_sub_list = []
        for ii in range(len(active)):
            a = int(active[ii])
            for jj in range(ii + 1, len(active)):
                b = int(active[jj])
                diff = mu_sub[b] - mu_sub[a]
                dn = float(np.linalg.norm(diff))
                if dn <= 1e-12:
                    continue
                pairs.append((a, b))
                u_sub_list.append(diff / dn)
        if not pairs:
            break

        eps_v = 1e-6
        # Compute (N, K) squared Euclidean distance ONCE in O(N*K) BLAS (eliminates 2*n_pairs (N, d_K) temp arrays!)
        z_norm2 = np.sum(Z_sub * Z_sub, axis=1, keepdims=True)
        m_norm2 = np.sum(mu_sub * mu_sub, axis=1)[None, :]
        d2_sub = np.maximum(z_norm2 + m_norm2 - 2.0 * (Z_sub @ mu_sub.T), 0.0)
        d2_sub[:, wk_tot <= 0.0] = np.inf

        # Precompute per-leaf cell indices ONCE (avoids 2*n_pairs full-N boolean scans!)
        leaf_idx = [np.flatnonzero(s_cur == k) for k in range(K)]
        leaf_w = [w[idx] for idx in leaf_idx]
        leaf_d2_sum = [float(np.average(d2_sub[idx, k], weights=lw)) if len(idx) > 0 else 0.0 for k, (idx, lw) in enumerate(zip(leaf_idx, leaf_w))]
        leaf_s2uk_avg = [float(np.average(s2_uk_tot[idx], weights=lw)) if (use_shot and len(idx) > 0) else 0.0 for idx, lw in zip(leaf_idx, leaf_w)]

        n_pairs = len(pairs)
        U_sub_all = np.column_stack(u_sub_list)  # (d_K, n_pairs)

        # Exact O(N * d_K^2) per-leaf covariance avoids allocating (N, n_pairs) P_all / S2_par_all!
        cov_leaf = np.zeros((K, d_K, d_K), dtype=np.float64)
        for k in active:
            ik, lw = leaf_idx[k], leaf_w[k]
            if len(ik) > 0:
                Rk = Z_sub[ik] - mu_sub[k][None, :]
                cov_leaf[k] = (Rk.T * (lw / max(float(np.sum(lw)), 1e-30))) @ Rk

        # Exact O(K * G) weighted leaf shot profile + bounded pair-block A2 (<= 32 MB peak!)
        from . import _tournament
        from ._windows import RowWindows
        encoded=(use_shot and isinstance(Y_raw_c,RowWindows) and Y_raw_c.lengths is not None
                 and np.dtype(np.intp).itemsize==8)
        star = None
        U_y_pairs = None
        A2_pairs = None
        s2p_leaf_pairs = None
        is_csr_raw = use_shot and (sp.isspmatrix_csr(Y_raw_c) or isinstance(Y_raw_c, sp.csr_array))
        has_shot_raw = use_shot and Y_raw_c is not None and V_sc_c is not None and Q_or_c is not None and L_ctx_c is not None and len(L_ctx_c) == N
        if has_shot_raw:
            U_y_pairs = W_wh @ (U_K @ U_sub_all)  # (p, n_pairs)
            L_safe_all = np.maximum(np.asarray(L_ctx_c, dtype=np.float64), 1.0)
            w_invL2 = w / (L_safe_all * L_safe_all)
            G_raw = Y_raw_c.shape[1]
            if encoded or is_csr_raw or getattr(Y_raw_c, "format", None) in ("csr", "csc"):
                star = _tournament.reserve(K, G_raw)
            if encoded:
                y_shot_leaf=Y_raw_c.leaf_signal(s_cur,w_invL2,K)
            elif is_csr_raw:
                from ._backends import csr_weighted_leaf_sum_zero_copy_cpp
                y_shot_leaf = csr_weighted_leaf_sum_zero_copy_cpp(Y_raw_c, s_cur, w_invL2, K)
                if y_shot_leaf is None:
                    y_shot_leaf = np.zeros((K, G_raw), dtype=np.float64)
                    from .math_core import iter_row_chunks
                    for r0, r1, Y_blk in iter_row_chunks(Y_raw_c, chunk_size=32_768):
                        s_blk = s_cur[r0:r1]; wb_l2 = w_invL2[r0:r1]; valid_b = (s_blk >= 0) & (s_blk < K)
                        if not np.any(valid_b): continue
                        M_k = sp.csr_matrix((wb_l2[valid_b], (s_blk[valid_b], np.flatnonzero(valid_b))), shape=(K, r1 - r0))
                        prod = M_k @ Y_blk
                        y_shot_leaf += prod.toarray() if sp.issparse(prod) else np.asarray(prod, dtype=np.float64)
            else:
                y_shot_leaf = np.zeros((K, G_raw), dtype=np.float64)
                from .math_core import iter_row_chunks
                for r0, r1, Y_blk in iter_row_chunks(Y_raw_c, chunk_size=32_768):
                    s_blk = s_cur[r0:r1]
                    wb_l2 = w_invL2[r0:r1]
                    valid_b = (s_blk >= 0) & (s_blk < K)
                    if not np.any(valid_b):
                        continue
                    M_k = sp.csr_matrix((wb_l2[valid_b], (s_blk[valid_b], np.flatnonzero(valid_b))), shape=(K, r1 - r0))
                    prod = M_k @ Y_blk
                    y_shot_leaf += prod.toarray() if sp.issparse(prod) else np.asarray(prod, dtype=np.float64)
            for k in active:
                y_shot_leaf[k] /= max(float(wk_tot[k]), 1e-30)

            # Bounded pair-block A2 computation (in-place **= 2 -> ZERO simultaneous 2x copy!)
            if G_raw * n_pairs <= 16_000_000:
                A2_pairs = V_sc_c @ (Q_or_c @ U_y_pairs)
                A2_pairs **= 2
                _tournament.pack(star,0,pairs,A2_pairs)
                s2p_leaf_pairs = np.maximum(y_shot_leaf @ A2_pairs, 0.0)
            else:
                p_blk_sz = max(16, min(512, 16_000_000 // max(G_raw, 1)))
                s2p_leaf_pairs = np.empty((K, n_pairs), dtype=np.float64)
                for q0 in range(0, n_pairs, p_blk_sz):
                    q1 = min(q0 + p_blk_sz, n_pairs)
                    A_pb = V_sc_c @ (Q_or_c @ U_y_pairs[:, q0:q1])
                    A_pb **= 2
                    _tournament.pack(star,q0,pairs,A_pb)
                    s2p_leaf_pairs[:, q0:q1] = np.maximum(y_shot_leaf @ A_pb, 0.0)
                    del A_pb
            del y_shot_leaf
            if star is not None: A2_pairs = None

        pa_arr = np.empty(n_pairs, dtype=np.int32)
        pb_arr = np.empty(n_pairs, dtype=np.int32)
        ma_arr = np.empty(n_pairs, dtype=np.float64)
        mb_arr = np.empty(n_pairs, dtype=np.float64)
        va_arr = np.empty(n_pairs, dtype=np.float64)
        vb_arr = np.empty(n_pairs, dtype=np.float64)
        voa_arr = np.empty(n_pairs, dtype=np.float64)
        vob_arr = np.empty(n_pairs, dtype=np.float64)

        for qi, (a, b) in enumerate(pairs):
            uq = u_sub_list[qi]
            mu_a = float(np.dot(mu_sub[a], uq))
            mu_b = float(np.dot(mu_sub[b], uq))
            va_tot = max(float(uq @ (cov_leaf[a] @ uq)), 0.0)
            vb_tot = max(float(uq @ (cov_leaf[b] @ uq)), 0.0)
            s2p_a = float(s2p_leaf_pairs[a, qi]) if s2p_leaf_pairs is not None else 0.0
            s2p_b = float(s2p_leaf_pairs[b, qi]) if s2p_leaf_pairs is not None else 0.0
            va_bio = max(va_tot - s2p_a, eps_v)
            vb_bio = max(vb_tot - s2p_b, eps_v)
            na, nb = max(neff_k[a] - 1.0, 0.5), max(neff_k[b] - 1.0, 0.5)
            vp_bio = (na * va_bio + nb * vb_bio) / (na + nb)
            B_par = max((na + nb) * math.log(max(vp_bio, eps_v)) - na * math.log(va_bio) - nb * math.log(vb_bio), 0.0)
            w_par = B_par / (B_par + math.log(max(na + nb + 2.0, 3.0)))
            va_eff = w_par * va_bio + (1.0 - w_par) * vp_bio
            vb_eff = w_par * vb_bio + (1.0 - w_par) * vp_bio

            voa_eff, vob_eff = 1.0, 1.0
            if d_perp > 0:
                vo_a = max(max(leaf_d2_sum[a] - va_tot, 0.0) / float(d_perp) - max(leaf_s2uk_avg[a] - s2p_a, 0.0) / float(d_perp), eps_v)
                vo_b = max(max(leaf_d2_sum[b] - vb_tot, 0.0) / float(d_perp) - max(leaf_s2uk_avg[b] - s2p_b, 0.0) / float(d_perp), eps_v)
                vo_p = (na * vo_a + nb * vo_b) / (na + nb)
                B_perp = max((na + nb) * math.log(max(vo_p, eps_v)) - na * math.log(vo_a) - nb * math.log(vo_b), 0.0)
                w_perp = B_perp / (B_perp + math.log(max(na + nb + 2.0, 3.0)))
                voa_eff = w_perp * vo_a + (1.0 - w_perp) * vo_p
                vob_eff = w_perp * vo_b + (1.0 - w_perp) * vo_p

            pa_arr[qi] = a; pb_arr[qi] = b
            ma_arr[qi] = mu_a; mb_arr[qi] = mu_b
            va_arr[qi] = va_eff; vb_arr[qi] = vb_eff
            voa_arr[qi] = voa_eff; vob_arr[qi] = vob_eff

        # Bounded-memory streaming cell chunks (<= ~64 MB per block regardless of N or K!)
        from ._backends import pair1d_eb_qda_vote_cpp, csr_shot_var_batch_zero_copy_cpp
        act_i8 = (wk_tot > 0.0).astype(np.int8)
        chunk_n = min(N, max(4096, 8_000_000 // max(n_pairs, 1)))
        s_new = np.empty(N, dtype=np.int64)
        L_safe_c = np.maximum(np.asarray(L_ctx_c, dtype=np.float64), 1.0) if (use_shot and L_ctx_c is not None) else None
        G_raw_v = Y_raw_c.shape[1] if has_shot_raw else 0
        p_blk_v = max(16, min(512, 16_000_000 // max(G_raw_v, 1))) if has_shot_raw else n_pairs
        coefs = np.stack([ma_arr,mb_arr,va_arr,vb_arr,voa_arr,vob_arr])
        for c0 in range(0, N, chunk_n):
            c1 = min(c0 + chunk_n, N)
            P_blk = Z_sub[c0:c1] @ U_sub_all  # (nb, n_pairs)
            S2_blk = None
            if has_shot_raw:
                L_blk = L_safe_c[c0:c1]
                idx_blk = np.arange(c0, c1, dtype=np.int64) if is_csr_raw else None
                Y_sl_csr = None
                Y_sl_den = None
                if star is not None and encoded:
                    for part,offset,fragment in Y_raw_c.fragments(c0,c1):
                        s_new[c0:c1][part], _ = _tournament.reduce(
                            star,fragment,offset,L_blk[part],P_blk[part],s2_uk_tot[c0:c1][part],
                            d2_sub[c0:c1][part],pa_arr,pb_arr,coefs,act_i8,d_perp)
                    continue
                if not is_csr_raw:
                    Y_sl = Y_raw_c[c0:c1]
                    if sp.issparse(Y_sl):
                        Y_sl_csr = Y_sl if (sp.isspmatrix_csr(Y_sl) or isinstance(Y_sl, sp.csr_array)) else Y_sl.tocsr()
                    else:
                        Y_sl_den = np.asarray(Y_sl, dtype=np.float64)
                if star is not None and (is_csr_raw or Y_sl_csr is not None):
                    s_new[c0:c1], _ = _tournament.reduce(
                        star, Y_raw_c if is_csr_raw else Y_sl_csr,
                        c0 if is_csr_raw else 0, L_blk, P_blk, s2_uk_tot[c0:c1],
                        d2_sub[c0:c1], pa_arr, pb_arr, coefs, act_i8, d_perp)
                    continue
                if A2_pairs is not None:
                    if is_csr_raw:
                        S2_blk = csr_shot_var_batch_zero_copy_cpp(Y_raw_c, idx_blk, L_blk, A2_pairs)
                        if S2_blk is None:
                            S2_blk = np.asarray(Y_raw_c[c0:c1] @ A2_pairs, dtype=np.float64) / (L_blk[:, None] ** 2)
                    elif Y_sl_csr is not None:
                        S2_blk = csr_shot_var_batch_zero_copy_cpp(Y_sl_csr, None, L_blk, A2_pairs)
                        if S2_blk is None:
                            S2_blk = np.asarray(Y_sl_csr @ A2_pairs, dtype=np.float64) / (L_blk[:, None] ** 2)
                    else:
                        S2_blk = (Y_sl_den @ A2_pairs) / (L_blk[:, None] ** 2)
                    S2_blk = np.maximum(S2_blk, 0.0)
                else:
                    S2_blk = np.empty((c1 - c0, n_pairs), dtype=np.float64)
                    Y_csr_slice = None
                    for q0 in range(0, n_pairs, p_blk_v):
                        q1 = min(q0 + p_blk_v, n_pairs)
                        A_pb = V_sc_c @ (Q_or_c @ U_y_pairs[:, q0:q1])
                        A_pb **= 2
                        if is_csr_raw:
                            sb = csr_shot_var_batch_zero_copy_cpp(Y_raw_c, idx_blk, L_blk, A_pb)
                            if sb is None:
                                if Y_csr_slice is None:
                                    Y_csr_slice = Y_raw_c[c0:c1]
                                sb = np.asarray(Y_csr_slice @ A_pb, dtype=np.float64) / (L_blk[:, None] ** 2)
                        elif Y_sl_csr is not None:
                            sb = csr_shot_var_batch_zero_copy_cpp(Y_sl_csr, None, L_blk, A_pb)
                            if sb is None:
                                sb = np.asarray(Y_sl_csr @ A_pb, dtype=np.float64) / (L_blk[:, None] ** 2)
                        else:
                            sb = (Y_sl_den @ A_pb) / (L_blk[:, None] ** 2)
                        S2_blk[:, q0:q1] = np.maximum(sb, 0.0)
                        del A_pb
            s_blk_out = pair1d_eb_qda_vote_cpp(
                P_blk, S2_blk, s2_uk_tot[c0:c1] if use_shot else None, d2_sub[c0:c1],
                pa_arr, pb_arr, ma_arr, mb_arr, va_arr, vb_arr, voa_arr, vob_arr,
                act_i8, d_perp,
            )
            if s_blk_out is None:
                nb_c = c1 - c0
                wins = np.zeros((nb_c, K), dtype=np.float64)
                d2_blk = d2_sub[c0:c1]
                s2uk_blk = s2_uk_tot[c0:c1] if use_shot else None
                for qi in range(n_pairs):
                    a, b = int(pa_arr[qi]), int(pb_arr[qi])
                    p_col = P_blk[:, qi]
                    s2p = S2_blk[:, qi] if S2_blk is not None else 0.0
                    da_sq = (p_col - ma_arr[qi]) ** 2
                    db_sq = (p_col - mb_arr[qi]) ** 2
                    dav = np.maximum(va_arr[qi] + s2p, eps_v)
                    dbv = np.maximum(vb_arr[qi] + s2p, eps_v)
                    ll_a = -0.5 * (da_sq / dav + np.log(dav))
                    ll_b = -0.5 * (db_sq / dbv + np.log(dbv))
                    if d_perp > 0:
                        r2_a = np.maximum(d2_blk[:, a] - da_sq, 0.0)
                        r2_b = np.maximum(d2_blk[:, b] - db_sq, 0.0)
                        s2o = np.maximum(s2uk_blk - s2p, 0.0) / float(d_perp) if s2uk_blk is not None else 0.0
                        doa = np.maximum(voa_arr[qi] + s2o, eps_v)
                        dob = np.maximum(vob_arr[qi] + s2o, eps_v)
                        ll_a = ll_a - 0.5 * (r2_a / doa + float(d_perp) * np.log(doa))
                        ll_b = ll_b - 0.5 * (r2_b / dob + float(d_perp) * np.log(dob))
                    diff_ll = ll_b - ll_a
                    wins[:, b] += (diff_ll > 0.0)
                    wins[:, a] += (diff_ll < 0.0)
                    eq = (diff_ll == 0.0)
                    if np.any(eq):
                        wins[eq, a] += 0.5; wins[eq, b] += 0.5
                s_blk_out = np.argmax(wins - 1e-12 * d2_blk, axis=1).astype(np.int64)
            s_new[c0:c1] = s_blk_out
        if len(np.unique(s_new)) < len(active):
            break
        s_cur = s_new

    return s_cur

def partition_arm_blind(
    Z: np.ndarray,
    L: np.ndarray,
    d: np.ndarray,
    Y_raw=None,
    V_sc: np.ndarray | None = None,
    neff_group: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Arm-blind donor-conditioned unimodal state partition.

    Uses only (Z, L, d) plus optional (Y_raw, V_sc) for exact conditional Poisson
    shot-noise debiasing inside the 1D EM cut and 1D pairwise-axis Kish-donor EB Bayes assignment.
    """
    Y, fr = orient_within_donor(Z, L, d)
    if Y.shape[1] == 0:
        return np.zeros(len(d), dtype=np.int64), {"K": 1, "K_tree": 1, "frame": fr, "tree": []}
    shot_ctx = (Y_raw, V_sc, fr.get("Q_or"), L) if (Y_raw is not None and V_sc is not None) else None
    d_tree = neff_group if neff_group is not None else d
    first, tr = _joint_unimodal_tree(Y, d_tree, shot_ctx=shot_ctx)
    K_tree = int(first.max()) + 1
    s = _pair1d_eb_leaf_assign(Y, L, first, d, shot_ctx=shot_ctx, neff_group=neff_group) if K_tree > 1 else first.copy()
    K_found = int(s.max()) + 1
    return s, {"K": K_found, "K_tree": K_tree, "frame": fr, "tree": tr}
