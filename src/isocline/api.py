"""Public user API for Isocline v0.3.0: unified Bulk, Discrete, Mixed/Blocked & Continuous Single-Cell DE."""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import re
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

from ._backends import resolve_backend, umi_rows_cpp
from ._estimability import _snap_block_constant_metadata, _within_block_center_design, resolve_stratum_design
from .math_core import (
    canonicalize_sparse_checked,
    iter_row_chunks,
    build_design_and_contrast,
    build_design_and_contrast_full,
    compute_strata_sufficient_stats,
    fit_companion_dispersion_test,
    fit_isocline_atom,
    fit_joint_stratum_global,
    resolve_block_mode,
    stratum_block_observations,
    smyth_phipson_eb,
    asymmetric_ash_shrink,
)
from .state_geometry import (
    pooled_hollow_chart,
    partition_arm_blind,
)
from .manifold import (
    _is_identifiable_donor_counts,
    build_pure_graph_manifold,
    classify_identifiable_strata,
    combine_weighted_simes,
    diffuse_stratum_fields,
    interpolate_cell_isoclines,
)


@dataclass
class IsoclineResult:
    """Result container returned by `isocline.bulk()` and `isocline.de()`."""
    table: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    stratum_log2fc: pd.DataFrame | None = None
    stratum_log2fc_shrunk: pd.DataFrame | None = None
    stratum_pval: pd.DataFrame | None = None
    stratum_lfsr: pd.DataFrame | None = None
    _stratum_se: pd.DataFrame | None = field(default=None, repr=False)
    _stratum_df: pd.DataFrame | None = field(default=None, repr=False)
    _obs_names: object | None = field(default=None, repr=False)
    _strata: np.ndarray | None = field(default=None, repr=False)
    _K_coarse: np.ndarray | None = field(default=None, repr=False)
    _valid_strata: np.ndarray | None = field(default=None, repr=False)

    def cell_isoclines(
        self, genes=None, shrunk: bool = True, smooth_steps: int = 2, compact: bool = False,
    ):
        """Return stratum-diffused cell-level log2FC fields (N cells x len(genes)).

        When `compact=True`, returns `(stratum_fields_df, strata_codes)` (shape `(K, len(genes))` and `(N,)`),
        which carries the exact same information in O(K * G + N) RAM instead of materializing dense N x G.
        Expand with masked indexing (`codes >= 0 -> fields.values[codes]`, `codes < 0 -> NaN`) so filtered
        all-zero cells (`strata == -1`) map to `NaN` rather than the last state.
        """
        if self._strata is None or self.stratum_log2fc is None:
            raise ValueError("Cell-level isoclines are only available for single-cell results from `isocline.de()`.")
        if shrunk and self.stratum_log2fc_shrunk is None:
            if self._stratum_se is not None and self._stratum_df is not None:
                K, G = self.stratum_log2fc.shape
                sh_mat = np.full((K, G), np.nan, dtype=np.float64)
                lfsr_mat = np.full((K, G), np.nan, dtype=np.float64)
                lfc_arr = self.stratum_log2fc.values
                se_arr = self._stratum_se.values
                df_arr = self._stratum_df.values
                for k in range(K):
                    if self._valid_strata is not None and not self._valid_strata[k]:
                        continue
                    sh_k, _, lf_k = asymmetric_ash_shrink(lfc_arr[k], se_arr[k], df_arr[k])
                    sh_mat[k] = sh_k
                    lfsr_mat[k] = lf_k
                self.stratum_log2fc_shrunk = pd.DataFrame(sh_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
                self.stratum_lfsr = pd.DataFrame(lfsr_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
        src = self.stratum_log2fc_shrunk if (shrunk and self.stratum_log2fc_shrunk is not None) else self.stratum_log2fc
        if genes is None:
            sig_mask = self.table["padj"].notna() & (self.table["padj"] < 0.05)
            sig = self.table.loc[sig_mask, "gene"].tolist()
            genes = sig[:50] if sig else self.table.nsmallest(min(20, len(self.table)), "pval")["gene"].tolist()
        genes = [str(g) for g in genes]
        sub = src.loc[:, genes].values

        if compact:
            v = diffuse_stratum_fields(sub, self._valid_strata, K_coarse=self._K_coarse, n_smooth=smooth_steps)
            return pd.DataFrame(v, index=src.index, columns=genes), self._strata.copy()

        N_c = len(self._strata)
        if N_c * len(genes) > 250_000_000:
            warnings.warn(
                f"Materializing dense ({N_c:,} x {len(genes)}) cell_isoclines DataFrame (~{N_c * len(genes) * 8 / 1e9:.1f} GB). "
                "Pass compact=True to return exact (K x genes, strata) representation in O(K*G + N) memory.",
                ResourceWarning,
                stacklevel=2,
            )
        cell_mat = interpolate_cell_isoclines(sub, self._strata, self._valid_strata, self._K_coarse, n_smooth=smooth_steps)
        idx_out = [str(x) for x in self._obs_names] if self._obs_names is not None else None
        return pd.DataFrame(cell_mat, index=idx_out, columns=genes)


def _combine_tested_simes(
    p_mat: np.ndarray,
    tested_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unweighted Simes across all K supported strata (valid under PRDS; untested strata held at p=1.0)."""
    t_mask = np.asarray(tested_mat, dtype=bool) & np.isfinite(p_mat)
    has_t = np.any(t_mask, axis=0)
    k_all = float(p_mat.shape[0])
    p_eff = np.where(t_mask, np.clip(np.nan_to_num(p_mat, nan=1.0), 0.0, 1.0), 1.0)
    p_srt = np.sort(p_eff, axis=0)
    ranks = np.arange(1, p_mat.shape[0] + 1, dtype=np.float64)[:, None]
    ratios = p_srt * (k_all / ranks)
    p_sm = np.where(has_t, np.clip(np.min(ratios, axis=0), 0.0, 1.0), 1.0)
    return p_sm, has_t


def _bh_tested_only(pvals: np.ndarray, tested: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg strictly over tested/expressed genes (NaN for never-expressed genes)."""
    padj = np.full(len(pvals), np.nan, dtype=np.float64)
    if np.any(tested):
        _, q_t, _, _ = multipletests(pvals[tested], method="fdr_bh")
        padj[tested] = q_t
    return padj


def _deduplicate_names(names: list[str]) -> list[str]:
    if len(names) == len(set(names)):
        return names
    warnings.warn("Duplicate gene names detected in var_names; disambiguating with suffixes for internal tables.", UserWarning, stacklevel=3)
    used = set(names)
    seen: dict[str, int] = {}
    out: list[str] = []
    for g in names:
        c = seen.get(g, 0)
        if c == 0:
            out.append(g)
            seen[g] = 1
        else:
            cand = f"{g}_{c}"
            while cand in used:
                c += 1
                cand = f"{g}_{c}"
            used.add(cand)
            out.append(cand)
            seen[g] = c + 1
    return out


def _first_occurrence_positions(codes: np.ndarray, n_unique: int) -> np.ndarray:
    """Exact O(N) first-occurrence positions for integer codes in [0..n_unique-1] (replaces O(N*D) argmax loop!)."""
    # Reversing and writing indices overwrites with earliest index in a single vectorized O(N) pass!
    first = np.full(n_unique, -1, dtype=np.int64)
    first[codes[::-1]] = np.arange(len(codes) - 1, -1, -1, dtype=np.int64)
    return first


def _drop_unused_categories(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for j in range(out.shape[1]):
        s = out.iloc[:, j]
        if isinstance(s.dtype, pd.CategoricalDtype):
            out.isetitem(j, s.cat.remove_unused_categories())
    return out


def _subset_optional_dg_matrix(mat, present_mask: np.ndarray, present_ids: list[str], n_meta: int, G: int):
    if mat is None or bool(np.all(present_mask)):
        return mat
    if isinstance(mat, pd.DataFrame) and len(mat) == n_meta:
        idx_str = mat.index.astype(str)
        if not idx_str.has_duplicates and set(present_ids).issubset(set(idx_str)):
            out = mat.copy()
            out.index = idx_str
            return out.loc[present_ids]
        return mat.iloc[np.flatnonzero(present_mask)]
    arr = np.asarray(mat)
    if arr.ndim == 2 and arr.shape == (n_meta, G):
        return arr[present_mask]
    return mat


def _validate_optional_dg_matrix(mat, D: int, G: int, name: str, nonneg: bool = False) -> np.ndarray | None:
    if mat is None:
        return None
    arr = np.asarray(mat.values if isinstance(mat, pd.DataFrame) else mat, dtype=np.float64)
    if arr.shape != (D, G):
        raise ValueError(f"{name} must have shape ({D}, {G}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if nonneg and float(np.min(arr)) < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def bulk(
    counts,
    metadata: pd.DataFrame,
    formula: str,
    contrast,
    gene_names=None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    backend: str = "auto",
) -> IsoclineResult:
    """Zero-tuning bulk RNA-seq differential expression (exact N=D limit of Isocline).

    Supports fixed-effect block-Schur paired/multi-timepoint designs (`block=`), exchangeable random-intercept
    repeated-measures designs (`block=` with between-block contrast), per-gene `offset` (e.g. tximport log-lengths),
    observation `weights` (e.g. quality weights), general linear contrasts `L @ beta = 0` or `("factor","B","C")`,
    and fold-change threshold testing (`lfc_threshold > 0`, TREAT).
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    if isinstance(counts, pd.DataFrame):
        if gene_names is None:
            gene_names = [str(g) for g in counts.columns]
        if metadata.index.has_duplicates:
            dups = pd.Index(metadata.index[metadata.index.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"metadata.index contains duplicate sample IDs: {dups}.")
        sample_ids = list(counts.index)
        if not set(sample_ids).issubset(set(metadata.index)):
            missing = sorted(set(sample_ids) - set(metadata.index))[:5]
            raise ValueError(f"counts sample index does not match metadata.index (e.g. missing {missing}).")
        meta_aligned = _drop_unused_categories(metadata.loc[sample_ids])
        Y = counts.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        Y = canonicalize_sparse_checked(counts)
        meta_aligned = _drop_unused_categories(metadata)
        if gene_names is None:
            gene_names = [f"G{g}" for g in range(Y.shape[1])]
        else:
            gene_names = [str(g) for g in gene_names]

    if Y.shape[0] != len(meta_aligned):
        raise ValueError(f"counts has {Y.shape[0]} samples but metadata has {len(meta_aligned)} rows.")

    gene_names = _deduplicate_names(gene_names)
    D, G = Y.shape
    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)

    block_id = None
    if block is not None:
        if block not in meta_aligned.columns:
            raise ValueError(f"block column {block!r} not found in metadata.")
        if int((meta_aligned.columns == block).sum()) > 1:
            raise ValueError(f"block column {block!r} is duplicated in metadata; deduplicate column names first.")
        if meta_aligned[block].isna().any():
            raise ValueError(f"block column {block!r} contains missing (NaN) values.")
        block_id, _ = pd.factorize(meta_aligned[block], sort=True)
        block_id = block_id.astype(np.int32)

    donor_idx = np.arange(D, dtype=np.int64)
    stratum_idx = np.zeros(D, dtype=np.int64)
    meta_design = _snap_block_constant_metadata(meta_aligned, block_id, exclude_cols={block} if block is not None else None, formula=formula)
    X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_design, formula, contrast)

    st = compute_strata_sufficient_stats(Y, donor_idx, stratum_idx, K=1, D=D, backend=b)
    res = fit_isocline_atom(
        st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
        X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
        lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
    )
    padj = _bh_tested_only(res["pval"], res["tested"])
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res["log2fc"],
        "log2fc_shrunk": res["log2fc_shrunk"],
        "se": res["se"],
        "stat": res["stat"],
        "pval": res["pval"],
        "padj": padj,
        "lfsr": res["lfsr"],
        "pval_global": res["pval"],
        "pval_smooth": np.ones(G, dtype=np.float64),
        "pval_rare": np.ones(G, dtype=np.float64),
        "converged": res["converged"],
    })
    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": "bulk",
            "block_mode": res["block_mode"],
            "block_icc": float(res["block_icc"]),
            "backend": b,
            "n_samples": D,
            "n_genes": G,
            "n_genes_tested": int(np.sum(res["tested"])),
            "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res["d0_global"]),
            "kappa4_donor": float(res["kappa4_donor"]),
            "geff_ratio": float(res["geff_ratio"]),
            "gamma": res["gamma"],
            "frac_non_int": float(st["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
    )



def _discrete_contrast_level_masks(X1: np.ndarray, D: int) -> list[np.ndarray] | None:
    """Return per-level donor boolean masks if X1 encodes a discrete factor (2 <= M <= D//2), else None."""
    if X1.shape[1] < 1 or D < 4:
        return None
    uniq_rows = np.unique(np.round(X1, 8), axis=0)
    if 2 <= len(uniq_rows) <= max(2, D // 2):
        masks = [np.all(np.isclose(X1, row, atol=1e-7), axis=1) for row in uniq_rows]
        if all(int(np.sum(m)) >= 2 for m in masks):
            return masks
    return None



def _pack_state_buffers(stats):
    """Use integer *storage* only where it saves more than a decoded plane.

    All arithmetic still uses double. A fractional value anywhere vetoes the
    cast; packing depends only on representability and storage, never on a fit.
    The extra bound guarantees that even the largest cross-plane count sum
    stays an exact integer when accumulated as float64.
    """
    for name in ("C", "sum_y2_kdg", "sum_ye_kdg"):
        a = stats.get(name)
        if a is None or a.size == 0 or a.shape[0] == 1:
            continue
        upper = float(a.max())
        if not np.isfinite(upper) or not (a.min() >= 0.) or not upper.is_integer():
            continue
        storage = np.min_scalar_type(int(upper))
        if (storage.kind != "u" or a.size * storage.itemsize + a[0].nbytes >= a.nbytes
                or int(upper)*a.shape[0]*a.shape[1] > 1 << (np.finfo(np.float64).nmant + 1)):
            continue
        compact = a.astype(storage)
        if all(np.array_equal(original, packed) for original, packed in zip(a, compact)):
            stats[name] = compact


def _state_weight_plan(counts, exposure, valid, strata, precision, binary):
    """Anticipate support for streaming; the actual fitted weights certify it below."""
    support = np.empty((len(valid), counts.shape[-1]), dtype=bool)
    for i, k in enumerate(valid):
        c, l = binary[int(k)][:2] if binary is not None and int(k) in binary else (counts[k], exposure[k])
        active = l > 0.
        support[i] = (c if active.all() else c[active]).sum(axis=0, dtype=np.float64) > 0.
        if precision is not None:
            support[i] &= np.any(precision[active] > 0., axis=0)
    volume = np.bincount(strata[strata >= 0], minlength=len(counts)).astype(np.float64)[valid]
    share = volume / volume.sum()
    total = np.sum(np.where(support, share[:, None], 0.), axis=0)
    marg = np.where(support, share[:, None] / np.maximum(total[None, :], 1e-12), 0.)
    avg = support / np.maximum(support.sum(axis=0, dtype=np.float64), 1.)[None, :]
    return marg, avg


class _InfluenceSum:
    """Keep one donor x gene sum instead of a state x donor x gene stack.

    Coefficients must be normalized *before* multiplying by each influence:
    dividing the result afterward changes rounding at exact cancellations.
    Verify all anticipated coefficients against the fitted ones. If a fit had
    unexpected support, replay those same fits with the now-known coefficients.
    Neither route changes the input, model, state order, or supported genes.
    """
    def __init__(self, weights, valid, fit, normalize):
        self.weights = weights
        self.valid = valid
        self.fit = fit
        self.normalize = normalize
        self.n = 0
        self.total = None
        self.live = None

    def _add(self, values, coefficient):
        if self.total is None:
            self.total = np.zeros(values.shape, dtype=np.float64)
            self.live = np.zeros(len(values), dtype=bool)
        if self.normalize:
            self.live |= np.any(np.abs(values) > 1e-30, axis=1)
            norm = np.sqrt(np.sum(values * values, axis=0))
            values = np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-30)
        self.total += coefficient * values

    def append(self, fit):
        # Deliberately update this row view: variance() checks the final
        # coefficients (including fitted standard errors), not the plan.
        coefficient = self.weights[self.n]
        if self.normalize:
            coefficient *= np.nan_to_num(fit['se'], nan=0.)
        self._add(fit['infl_cl'][0], coefficient)
        self.n += 1

    def variance(self, weights):
        if not np.array_equal(weights, self.weights):
            self.total = self.live = None
            for k, row in zip(self.valid, weights):
                self._add(self.fit(k)['infl_cl'][0], row)
        value = np.sum(self.total * self.total, axis=0)
        live = int(self.live.sum())
        self.total = self.live = None
        return value, live


def _donor_clustered_marg_se(
    wn: np.ndarray,
    sse_v: np.ndarray,
    influences: _InfluenceSum | None,
    se_fallback: np.ndarray,
    has_m: np.ndarray,
    n_cl: int,
    p_eff: int,
    has_block: bool = False,
) -> np.ndarray:
    """EB-moderated donor-clustered marginal SE across K cell states sharing the same donors/blocks."""
    v_ind = np.maximum(np.sum((wn ** 2) * (np.nan_to_num(sse_v, nan=0.0) ** 2), axis=0), 1e-30)
    if influences is None or influences.n != wn.shape[0]:
        se_cs = np.maximum(np.sum(wn * np.nan_to_num(sse_v, nan=0.0), axis=0), 1e-15)
        return np.where(has_m, se_cs, se_fallback)
    w_se = wn * np.nan_to_num(sse_v, nan=0.0)
    v_corr, n_info = influences.variance(w_se)
    ratio = np.where(has_m & (v_ind > 1e-28), v_corr / np.maximum(v_ind, 1e-28), np.nan)
    # Count ONLY informative clusters (non-zero influence across any state/gene) so unpaired blocks never inflate df!
    if has_block:
        df_cl = float(max(min(n_info, n_cl) - 1, 1))
    else:
        df_cl = float(max(min(n_info, n_cl) - max(p_eff, 1), 1))
    valid_r = np.isfinite(ratio) & (ratio > 0.0)
    if int(np.sum(valid_r)) >= 20:
        eb_r = smyth_phipson_eb(ratio[valid_r], np.full(int(np.sum(valid_r)), df_cl, dtype=np.float64))
        r_post = np.ones_like(v_ind)
        r_post[valid_r] = np.maximum(eb_r["s2_post"], 1.0)
    else:
        r_post = np.maximum(np.nan_to_num(ratio, nan=1.0), 1.0)
    v_eb = v_ind * np.maximum(r_post, np.nan_to_num(ratio, nan=1.0))
    return np.where(has_m, np.sqrt(np.maximum(v_eb, 1e-30)), se_fallback)

def _run_state_geometry_de(
    Y,
    donor_idx: np.ndarray,
    D: int,
    X: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    coef_cols: list[str],
    gene_names: list[str],
    obs_names: list[str],
    block_id: np.ndarray | None,
    off_dg: np.ndarray | None,
    wt_dg: np.ndarray | None,
    lfc_threshold: float,
    compute_stratum_shrink: bool,
    backend: str,
    chunk_size: int,
    t0: float,
    X_raw: np.ndarray | None = None,
    L_raw: np.ndarray | None = None,
) -> IsoclineResult:
    """Arm-blind donor-conditioned state geometry + per-state calibrated Firth QLF + Simes + BH."""
    N_orig, G = Y.shape
    p0, q = X0.shape[1], X1.shape[1]

    # 0. Stream-validate finite nonnegative counts AND identify zero-total empty cells BEFORE spectral chart!
    from ._windows import RowWindows
    L_cell_all = np.empty(N_orig, dtype=np.float64)
    if isinstance(Y, RowWindows) and Y.lengths is not None:
        L_cell_all[:] = Y.lengths
    elif sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array):
        ip_v, da_v = Y.indptr, Y.data
        for pos0 in range(0, da_v.size, 2_000_000):
            sl = da_v[pos0:pos0 + 2_000_000]
            if not np.all(np.isfinite(sl)):
                raise ValueError("Input count matrix contains NaN or Inf values.")
            if float(np.min(sl)) < -1e-9:
                raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        for s_c in range(0, N_orig, 4096):
            e_c = min(N_orig, s_c + 4096)
            pos0, pos1 = int(ip_v[s_c]), int(ip_v[e_c])
            if pos1 == pos0:
                L_cell_all[s_c:e_c] = 0.0
            else:
                lens = np.diff(ip_v[s_c:e_c + 1])
                nz_r = lens > 0
                L_cell_all[s_c:e_c] = 0.0
                if np.any(nz_r):
                    offs = np.cumsum(lens[nz_r]) - lens[nz_r]
                    L_cell_all[s_c:e_c][nz_r] = np.add.reduceat(da_v[pos0:pos1].astype(np.float64, copy=False), offs)
    else:
        val_cs = min(chunk_size, 512) if not sp.issparse(Y) else chunk_size
        for s_c, e_c, blk_c in iter_row_chunks(Y, chunk_size=val_cs):
            if sp.issparse(blk_c):
                dat = blk_c.data
                if dat.size > 0:
                    if not np.all(np.isfinite(dat)):
                        raise ValueError("Input count matrix contains NaN or Inf values.")
                    if float(np.min(dat)) < -1e-9:
                        raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
                L_cell_all[s_c:e_c] = np.asarray(blk_c.sum(axis=1), dtype=np.float64).ravel()
            else:
                arr = np.asarray(blk_c, dtype=np.float64)
                if arr.size > 0:
                    if not np.all(np.isfinite(arr)):
                        raise ValueError("Input count matrix contains NaN or Inf values.")
                    if float(np.min(arr)) < -1e-9:
                        raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
                L_cell_all[s_c:e_c] = np.sum(arr, axis=1)

    nz_mask = L_cell_all > 0.0
    n_zero_dropped = int(N_orig - int(np.sum(nz_mask)))
    if n_zero_dropped > 0:
        warnings.warn(
            f"Dropped {n_zero_dropped} zero-total (all-zero) cells ({100.0 * n_zero_dropped / max(N_orig, 1):.2f}%) "
            "before arm-blind state partitioning.",
            UserWarning,
            stacklevel=3,
        )
        if isinstance(Y, RowWindows):
            Y_work = Y.subset_rows(np.flatnonzero(nz_mask))
        else:
            Y_work = Y[nz_mask] if not hasattr(Y, "file") else Y[np.flatnonzero(nz_mask)]
        donor_work = donor_idx[nz_mask]
        L_work = L_cell_all[nz_mask]
    else:
        Y_work = Y
        donor_work = donor_idx
        L_work = L_cell_all

    N = Y_work.shape[0]
    if N == 0:
        strata_full = np.full(N_orig, -1, dtype=np.int64)
        strata_work = np.zeros(0, dtype=np.int64)
        K = 1
        chart_diag = {"rank": 0, "nmv": 0, "boundary": np.nan, "n_genes_active": 0}
        geo_diag = {"K": 1, "K_tree": 1, "frame": {"resolved": True}, "tree": []}
        _is_bin_work = False
    else:
        # 1. Arm-blind donor-conditioned hollow correlation chart + rotation-invariant unimodal tree partition
        _is_bin_work = (Y_work.maximum == 1 if isinstance(Y_work, RowWindows) and Y_work.lengths is not None else _is_strictly_binary_matrix(Y_work))
        if _is_bin_work:
            if sp.issparse(Y_work) or isinstance(Y_work, np.ndarray):
                _Y_bin_csr = Y_work.tocsr() if sp.issparse(Y_work) else sp.csr_matrix(Y_work, dtype=np.float32)
                _df_g = np.asarray(_Y_bin_csr.sum(axis=0)).ravel().astype(np.float64)
                _idf_g = np.log1p(float(N) / np.maximum(_df_g, 1.0)).astype(np.float32)
                _Y_part = _scale_csr_columns(_Y_bin_csr, _idf_g)
                _L_part = np.asarray(_Y_part.sum(axis=1)).ravel().astype(np.float64)
                del _Y_bin_csr
            else:
                # Backed binary matrix: compute document frequency & row totals via streaming chunks (O(chunk) RAM!)
                _df_g = np.zeros(G, dtype=np.float64)
                for _, _, _blk in iter_row_chunks(Y_work, chunk_size=chunk_size):
                    if sp.issparse(_blk):
                        if _blk.nnz > 0 and bool(np.any(_blk.data == 0)):
                            _blk = _blk.copy(); _blk.eliminate_zeros()
                        _df_g += np.bincount(_blk.indices, minlength=G)
                    else:
                        _df_g += np.sum(np.asarray(_blk) != 0, axis=0)
                _idf_g = np.log1p(float(N) / np.maximum(_df_g, 1.0)).astype(np.float32)
                _L_part = np.zeros(Y_work.shape[0], dtype=np.float64)
                for _s0, _s1, _blk in iter_row_chunks(Y_work, chunk_size=chunk_size):
                    if sp.issparse(_blk):
                        _L_part[_s0:_s1] = np.asarray(_blk.tocsr().multiply(_idf_g[None, :]).sum(axis=1)).ravel()
                    else:
                        _L_part[_s0:_s1] = np.asarray(np.asarray(_blk, dtype=np.float32) @ _idf_g, dtype=np.float64)
                class _BackedColScale:
                    def __init__(self, base, scale_g):
                        self._base = base; self._s = scale_g; self.shape = base.shape; self.ndim = 2; self.dtype = np.dtype(np.float32)
                    def __getitem__(self, idx):
                        b = self._base[idx]
                        if sp.issparse(b): return b.tocsr().multiply(self._s[None, :]).tocsr()
                        return np.asarray(b, dtype=np.float32) * self._s[None, :]
                _Y_part = _BackedColScale(Y_work, _idf_g)
        else:
            _Y_part = Y_work
            _L_part = L_work
        Z_chart, chart_diag = pooled_hollow_chart(_Y_part, donor_work, D, chunk_size=chunk_size)
        _V_sc_chart = chart_diag.pop("V_sc", None)
        _blk_same_x = False
        if block_id is not None:
            _, _b_inv_x = np.unique(block_id, return_inverse=True)
            _blk_same_x = not bool(np.any(_within_block_center_design(X, _b_inv_x, int(_b_inv_x.max()) + 1) != 0.0))
        _neff_grp_work = block_id[donor_work] if (block_id is not None and _blk_same_x) else donor_work
        strata_work, geo_diag = partition_arm_blind(Z_chart, _L_part, donor_work, Y_raw=_Y_part, V_sc=_V_sc_chart, neff_group=_neff_grp_work)
        del _V_sc_chart, _Y_part, Z_chart
        K = int(geo_diag["K"])
        if n_zero_dropped > 0:
            strata_full = np.full(N_orig, -1, dtype=np.int64)
            strata_full[nz_mask] = strata_work
        else:
            strata_full = strata_work
    stratum_names = [f"state_{k}" for k in range(K)]

    # 2. Sufficient statistics + count validation (advisory binary/non-int/per-donor warnings)
    st_all = compute_strata_sufficient_stats(
        Y_work, donor_work, strata_work, K=K, D=D, backend=backend, chunk_size=chunk_size,
    )
    _pack_state_buffers(st_all)
    C_kdg, L_kd, cnt_kd = st_all["C"], st_all["L"], st_all["count"]

    # 3. Exact raw-(X, L) conditional linear estimability & leave-one-unit support certification
    level_masks = _discrete_contrast_level_masks(X1, D)  # diagnostic display only (not a support gate)
    X_raw_eff = X if X_raw is None else X_raw
    if L_raw is None:
        L_raw_eff = np.zeros((q, X_raw_eff.shape[1]), dtype=np.float64)
        L_raw_eff[:, p0:] = np.eye(q, dtype=np.float64)
    else:
        L_raw_eff = L_raw
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)
    unsupported_summary: list[dict] = []
    unsupported_cells = 0
    stratum_designs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    stratum_support_diag: list[dict] = []

    for k in range(K):
        d_cnt_k = cnt_kd[k]
        has_cells = (L_kd[k] > 0.0) & (d_cnt_k > 0)
        n_cells_k = int(np.sum(d_cnt_k))
        n_act_d = int(np.sum(has_cells))
        if K == 1:
            ok_k = True
            stratum_designs[k] = (X, X0, X1, max(n_act_d - X.shape[1], 1))
            stratum_support_diag.append({"stratum": stratum_names[k], "supported": True, "route": "single_stratum", "rho_min": 1.0, "nuisance_rank": p0, "reason": None})
        else:
            est_k = resolve_stratum_design(X_raw_eff, L_raw_eff, has_cells, block_id=block_id)
            ok_k = bool(est_k["supported"])
            stratum_support_diag.append({
                "stratum": stratum_names[k],
                "supported": ok_k,
                "route": est_k["route"],
                "rho_min": round(float(est_k["rho_min"]), 6),
                "nuisance_rank": int(est_k["p0_stratum"]),
                "reason": est_k["reason"],
            })
            if ok_k:
                Xk = est_k["X_stratum"]
                p0k = int(est_k["p0_stratum"])
                stratum_designs[k] = (Xk, Xk[:, :p0k], Xk[:, p0k:], int(est_k["df_resid_active"]))
        if ok_k:
            valid_strata[k] = True
        else:
            if n_cells_k > 0:
                da_only_strata[k] = True
                unsupported_cells += n_cells_k
                dpl = [int(np.sum(has_cells & lm)) for lm in level_masks] if level_masks is not None else None
                unsupported_summary.append({
                    "stratum": stratum_names[k],
                    "n_cells": n_cells_k,
                    "n_active_donors": n_act_d,
                    "donors_per_level": dpl,
                    "reason": stratum_support_diag[-1]["reason"],
                    "rho_min": stratum_support_diag[-1]["rho_min"],
                })

    if unsupported_summary:
        u_frac = float(unsupported_cells) / float(max(N, 1))
        dpl_str = ", ".join(
            f"{u['stratum']}({u['n_cells']} cells, donors_per_level={u['donors_per_level']})"
            for u in unsupported_summary[:5]
        )
        warnings.warn(
            f"Excluded {len(unsupported_summary)} design-unsupported state(s) covering {100.0 * u_frac:.1f}% of cells "
            f"[{dpl_str}]. Pass strata_key= (or an explicit basis=) if these represent the same cell type undergoing a strong shift.",
            UserWarning,
            stacklevel=3,
        )

    val_k = np.flatnonzero(valid_strata)
    inference_mode = "state_geometry_auto"
    fallback_reason = None
    if len(val_k) == 0 and K > 1:
        warnings.warn(
            f"None of the {K} discovered states met multi-donor design support; falling back to a whole-cohort K=1 test "
            "(diagnostics['inference_mode']='whole_cohort_fallback_no_supported_strata').",
            UserWarning,
            stacklevel=3,
        )
        inference_mode = "whole_cohort_fallback_no_supported_strata"
        fallback_reason = "no_design_supported_strata"
        strata_work = np.zeros(N, dtype=np.int64)
        strata_full = np.full(N_orig, -1, dtype=np.int64)
        if N > 0:
            strata_full[nz_mask] = 0
        K = 1
        stratum_names = ["state_0"]
        st_all = compute_strata_sufficient_stats(
            Y_work, donor_work, strata_work, K=1, D=D, backend=backend, chunk_size=chunk_size, validate_counts=False,
        )
        C_kdg, L_kd, cnt_kd = st_all["C"], st_all["L"], st_all["count"]
        valid_strata = np.array([True], dtype=bool)
        da_only_strata = np.array([False], dtype=bool)
        val_k = np.array([0], dtype=np.int64)
        stratum_designs = {0: (X, X0, X1, max(int(np.sum(L_kd[0] > 0.0)) - X.shape[1], 1))}
    strata = strata_full

    n_sup = len(val_k)
    stratum_lfc = np.full((K, G), np.nan, dtype=np.float64)
    stratum_lfc_s = np.full((K, G), np.nan, dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    stratum_lfsr = np.ones((K, G), dtype=np.float64)
    stratum_df = np.full((K, G), np.nan, dtype=np.float64)

    P_list, LFC_list, LFCS_list, SE_list, STAT_list, LFSR_list, TEST_list, CONV_list = [], [], [], [], [], [], [], []
    VPR_list, VPRE_list, VGG_list = [], [], []
    d0_vals, k4_vals, geff_vals, sup_p_list = [], [], [], []
    block_mode_out = "none"
    block_icc_out = 0.0

    cl_id_glob = None
    n_cl_glob = None
    if block_id is not None:
        _u_blk, cl_id_glob = np.unique(block_id, return_inverse=True)
        n_cl_glob = int(len(_u_blk))

    _bin_pava_map = (
        _compute_binary_pava_stratum_offsets(Y_work, donor_work, D, strata_work, val_k)
        if (_is_bin_work and N > 0) else None
    )
    def _fit_state(k):
        if _bin_pava_map is not None and int(k) in _bin_pava_map:
            C_in, L_in, _off_bin = _bin_pava_map[int(k)]
            kap_in = np.ones(D, dtype=np.float64)
            rho_in = np.where(L_in > 0, 1.0 / np.maximum(L_in, 1.0), 1.0)
            psi_in = np.zeros(G, dtype=np.float64)
            off_in = _off_bin if off_dg is None else (_off_bin + off_dg)
            gam_ov = np.zeros(D, dtype=np.float64)
            kap_dg_k = None
        else:
            C_in = C_kdg[k]
            L_in = L_kd[k]
            kap_in = st_all["kappa"][k]
            rho_in = st_all["rho"][k]
            psi_in = st_all["psi_cell"][k]
            off_in = off_dg
            gam_ov = None
            kap_dg_k = None
            if st_all.get("kappa_kg") is not None and st_all.get("depth_ratio_kd") is not None:
                kap_dg_k = np.maximum(1.0 + st_all["depth_ratio_kd"][k][:, None] * (st_all["kappa_kg"][k][None, :] - 1.0), 1.0)

        X_k, X0_k, X1_k, _df_k = stratum_designs.get(int(k), (X, X0, X1, max(D - X.shape[1], 1)))
        return fit_isocline_atom(
            C_in, L_in, kap_in, rho_in, psi_in,
            X_k, X0_k, X1_k, block_id=block_id, offset_dg=off_in, weights_dg=wt_dg, kappa_dg=kap_dg_k,
            gamma_override=gam_ov,
            lfc_threshold=float(lfc_threshold), run_shrink=(compute_stratum_shrink or n_sup == 1),
            warn_low_df=(n_sup == 1), return_influence=(n_sup > 1 and q == 1),
            cluster_id=cl_id_glob, n_clusters=n_cl_glob, backend=backend,
        )

    marginal = global_sum = None
    if n_sup > 1 and q == 1:
        wm, wg = _state_weight_plan(C_kdg, L_kd, val_k, strata, wt_dg, _bin_pava_map)
        marginal = _InfluenceSum(wm, val_k, _fit_state, normalize=True)
        if _bin_pava_map is None:
            global_sum = _InfluenceSum(wg, val_k, _fit_state, normalize=False)
    for k in val_k:
        sup_p_list.append(int(stratum_designs.get(int(k), (X,))[0].shape[1]))
        am = _fit_state(k)
        stratum_lfc[k] = am["log2fc"]
        stratum_lfc_s[k] = am["log2fc_shrunk"]
        stratum_se[k] = am["se"]
        stratum_p[k] = am["pval"]
        stratum_lfsr[k] = am["lfsr"]
        stratum_df[k] = am["df_total"]

        P_list.append(am["pval"])
        LFC_list.append(am["log2fc"])
        LFCS_list.append(am["log2fc_shrunk"])
        SE_list.append(am["se"])
        STAT_list.append(am["stat"])
        LFSR_list.append(am["lfsr"])
        TEST_list.append(am["tested"])
        CONV_list.append(am["converged"])
        if n_sup > 1 and q == 1 and ("infl_cl" in am):
            marginal.append(am)
            if global_sum is not None:
                global_sum.append(am)
            VPR_list.append(am["v_prior_c"])
            VPRE_list.append(am["v_prior_eff_c"])
            VGG_list.append(am["v_gauge_c"])
        d0_vals.append(float(am["d0_global"]))
        k4_vals.append(float(am["kappa4_donor"]))
        geff_vals.append(float(am["geff_ratio"]))
        block_mode_out = am["block_mode"]
        block_icc_out = max(block_icc_out, float(am["block_icc"]))

    # 4. Combine across supported states: unweighted Simes across all supported states + BH over tested genes!
    if n_sup == 1:
        p_out = P_list[0].copy()
        lfc_out = LFC_list[0].copy()
        lfcs_out = LFCS_list[0].copy()
        se_out = SE_list[0].copy()
        stat_out = STAT_list[0].copy()
        lfsr_out = LFSR_list[0].copy()
        tested_any = TEST_list[0].copy()
        conv_any = CONV_list[0].copy()
        p_global = p_out.copy()
    else:
        P_mat = np.vstack(P_list)        # (n_sup, G)
        LFC_mat = np.vstack(LFC_list)
        LFCS_mat = np.vstack(LFCS_list)
        SE_mat = np.vstack(SE_list)
        STAT_mat = np.vstack(STAT_list)
        LFSR_mat = np.vstack(LFSR_list)
        TEST_mat = np.vstack(TEST_list)
        CONV_mat = np.vstack(CONV_list)

        tested_any = np.any(TEST_mat, axis=0)
        conv_any = np.all(np.where(TEST_mat, CONV_mat, True), axis=0)
        P_eff = np.where(TEST_mat, np.nan_to_num(P_mat, nan=1.0), 1.0)
        p_min = np.min(P_eff, axis=0)
        p_out, _ = _combine_tested_simes(P_mat, TEST_mat)

        # Symmetry-respecting tie-averaged effect/se/stat at winning state(s)
        tied = (P_eff == p_min[None, :]) & TEST_mat
        n_tied = np.sum(tied, axis=0)
        has_tie = n_tied > 0
        def _tie_avg(M_arr, fill_v):
            num = np.sum(np.where(tied, np.nan_to_num(M_arr, nan=0.0), 0.0), axis=0)
            return np.where(has_tie, num / np.maximum(n_tied, 1), fill_v)

        lfc_out = _tie_avg(LFC_mat, 0.0) if q == 1 else np.full(G, np.nan)
        lfcs_out = _tie_avg(LFCS_mat, 0.0) if (q == 1 and compute_stratum_shrink) else lfc_out.copy()
        se_out = _tie_avg(SE_mat, np.nan) if q == 1 else np.full(G, np.nan)
        stat_out = _tie_avg(STAT_mat, 0.0)
        lfsr_out = _tie_avg(LFSR_mat, np.nan) if (q == 1 and compute_stratum_shrink) else np.full(G, np.nan)

        # Calibrated cross-state global summary: for strictly binary 0/1 inputs, aggregate per-stratum counts
        # and per-stratum PAVA expected exposures per donor before fitting one donor-level model (zero Firth accumulation);
        # otherwise use the donor-clustered equal-weight (1/K_sup) cross-state influence summary (q == 1).
        if _bin_pava_map is not None and n_sup > 1:
            _bg_auto = _fit_summed_binary_pava_global(
                _bin_pava_map, val_k, D, G, X, X0, X1, block_id, off_dg, wt_dg, float(lfc_threshold), backend,
            )
            p_global = np.where(_bg_auto["tested"], _bg_auto["pval"], 1.0)
        elif global_sum is not None and global_sum.n == n_sup:
            from .math_core import smyth_phipson_eb
            valid_g = TEST_mat & np.isfinite(SE_mat) & (SE_mat > 1e-12) & np.isfinite(LFC_mat)
            w_raw = valid_g.astype(np.float64)
            w_sum = np.sum(w_raw, axis=0)
            has_g = w_sum > 0.0
            w_norm = np.where(has_g[None, :], w_raw / np.maximum(w_sum[None, :], 1e-30), 0.0)
            b_glob = np.sum(w_norm * np.nan_to_num(LFC_mat, nan=0.0), axis=0)
            v_obs_cl, _ = global_sum.variance(w_norm)
            VPR_mat = np.vstack(VPR_list)
            VPRE_mat = np.vstack(VPRE_list)
            VGG_mat = np.vstack(VGG_list)
            w2 = w_norm * w_norm
            v_pr_glob = np.sum(w2 * VPR_mat, axis=0)
            v_pre_glob = np.sum(w2 * VPRE_mat, axis=0)
            s2_clus_raw = np.where(has_g & (v_pre_glob > 1e-24), v_obs_cl / np.maximum(v_pre_glob, 1e-30), np.nan)
            live_d_mask = np.sum(L_kd[val_k], axis=0) > 0.0
            D_live_glob = max(int(np.sum(live_d_mask)), 1)
            n_cl_live = int(len(np.unique(block_id[live_d_mask]))) if (block_id is not None and np.any(live_d_mask)) else n_cl_glob
            p_glob_eff = float(np.median(sup_p_list)) if sup_p_list else float(X.shape[1])
            if block_id is not None and n_cl_live is not None and block_mode_out == "random_intercept":
                df_cl_nom = max(float(n_cl_live) - p_glob_eff, 1.0)
            elif block_id is not None and n_cl_live is not None and block_mode_out == "fixed_schur":
                df_cl_nom = max(float(D_live_glob - n_cl_live) - max(p_glob_eff - 1.0, 0.0), 1.0)
            else:
                df_cl_nom = max(float(D_live_glob) - p_glob_eff, 1.0)
            k4_med = float(np.median(k4_vals)) if k4_vals else 0.0
            df_cl_arr = np.full(G, max(df_cl_nom / (1.0 + 0.5 * max(k4_med, 0.0)), 0.5), dtype=np.float64)
            C_tot_g = np.sum(C_kdg[val_k], axis=(0, 1), dtype=np.float64)
            lm_g = np.log1p(C_tot_g / float(D_live_glob))
            eb_cl = smyth_phipson_eb(s2_clus_raw, df_cl_arr, log_mean=lm_g, robust=True)
            s2_cl_post = np.maximum(eb_cl["s2_post"], 1.0)
            df_cl_tot = eb_cl["df_total"]
            v_gg_glob = np.sum(w_norm * np.sqrt(np.maximum(VGG_mat, 0.0)), axis=0) ** 2
            se_cl_glob = np.sqrt(np.maximum(s2_cl_post * v_pr_glob + v_gg_glob, 1e-30))
            if lfc_threshold > 0.0:
                abs_b = np.abs(b_glob)
                t_hi = (abs_b - lfc_threshold) / np.maximum(se_cl_glob, 1e-12)
                t_lo = (abs_b + lfc_threshold) / np.maximum(se_cl_glob, 1e-12)
                p_global = np.where(has_g, np.clip(stats.t.sf(t_hi, df_cl_tot) + stats.t.sf(t_lo, df_cl_tot), 0.0, 1.0), 1.0)
            else:
                t_gl = np.abs(b_glob) / np.maximum(se_cl_glob, 1e-12)
                p_global = np.where(has_g, np.clip(2.0 * stats.t.sf(t_gl, df_cl_tot), 0.0, 1.0), 1.0)
        else:
            p_global = p_out.copy()

    padj = _bh_tested_only(p_out, tested_any)
    if _is_bin_work:
        p_disp_auto = np.full(G, np.nan, dtype=np.float64)
        q_disp_auto = np.full(G, np.nan, dtype=np.float64)
    else:
        p_disp_auto, q_disp_auto = fit_companion_dispersion_test(st_all, valid_strata, X, X0.shape[1], tested_any, block_id=block_id, X_raw=X_raw, L_raw=L_raw)
    marg_lfc_auto = lfc_out
    marg_se_auto = se_out
    marg_lfcs_auto = lfcs_out
    marg_lfsr_auto = lfsr_out
    if len(val_k) >= 2 and q == 1:
        cell_cnt_k = np.bincount(strata[strata >= 0], minlength=K).astype(np.float64)[val_k]
        if float(cell_cnt_k.sum()) > 0.0:
            w_cell_k = cell_cnt_k / float(cell_cnt_k.sum())
            slfc_v = stratum_lfc[val_k]
            sse_v = stratum_se[val_k]
            sdf_v = stratum_df[val_k]
            fin_sl = np.isfinite(slfc_v) & np.isfinite(sse_v) & (sse_v > 0.0)
            w_den = np.sum(np.where(fin_sl, w_cell_k[:, None], 0.0), axis=0)
            has_m = w_den > 0.0
            wn = np.where(fin_sl & has_m[None, :], w_cell_k[:, None] / np.maximum(w_den[None, :], 1e-12), 0.0)
            marg_lfc_auto = np.where(has_m, np.sum(wn * np.nan_to_num(slfc_v, nan=0.0), axis=0), lfc_out)
            marg_se_auto = _donor_clustered_marg_se(wn, sse_v, marginal, se_out, has_m, int(len(np.unique(block_id))) if block_id is not None else int(D), int(X.shape[1]), has_block=(block_id is not None))
            marg_df_auto = np.where(has_m, np.sum(wn * np.nan_to_num(sdf_v, nan=1.0), axis=0), np.full(G, 10.0))
            if compute_stratum_shrink or np.any(has_m):
                sh_m, _, lf_m = asymmetric_ash_shrink(marg_lfc_auto, marg_se_auto, np.maximum(marg_df_auto, 0.5), symmetric=True)
                marg_lfcs_auto = np.where(has_m, sh_m, lfcs_out)
                marg_lfsr_auto = np.where(has_m, lf_m, lfsr_out)
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": marg_lfc_auto,
        "log2fc_shrunk": marg_lfcs_auto,
        "peak_log2fc": lfc_out,
        "se": marg_se_auto,
        "stat": stat_out,
        "pval": p_out,
        "padj": padj,
        "lfsr": marg_lfsr_auto,
        "pval_global": p_global,
        "pval_smooth": np.ones(G, dtype=np.float64),
        "pval_rare": p_out,
        "pval_disp": p_disp_auto,
        "padj_disp": q_disp_auto,
        "converged": conv_any,
    })

    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": inference_mode,
            "inference_mode": inference_mode,
            "fallback_reason": fallback_reason,
            "n_zero_total_cells_dropped": n_zero_dropped,
            "block_mode": block_mode_out,
            "block_icc": float(block_icc_out),
            "basis_used": "within_donor_pca",
            "reference_measure_mode": "simes_supported_states",
            "backend": backend,
            "n_cells": N,
            "n_donors": D,
            "n_donors_used_global": int(np.sum(np.sum(L_kd[val_k], axis=0) > 0.0)),
            "n_genes": G,
            "n_genes_tested": int(np.sum(tested_any)),
            "n_nonconverged": int(np.sum(tested_any & ~conv_any)),
            "contrast_cols": coef_cols,
            "d0_global": float(np.median(d0_vals)) if d0_vals else np.nan,
            "kappa4_donor": float(np.median(k4_vals)) if k4_vals else 0.0,
            "geff_ratio": float(np.median(geff_vals)) if geff_vals else 1.0,
            "n_strata_total": int(K),
            "n_strata_identifiable": int(n_sup),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_strata_unsupported": len(unsupported_summary),
            "unsupported_cell_frac": float(unsupported_cells) / max(float(N), 1.0),
            "unsupported_strata_summary": unsupported_summary,
            "stratum_support": stratum_support_diag,
            "state_geometry_rank": int(chart_diag["rank"]),
            "state_geometry_resolved": bool(geo_diag["frame"]["resolved"]),
            "n_components": int(K),
            "has_smooth": False,
            "has_rare": bool(n_sup > 1),
            "k_eff": 0,
            "frac_non_int": float(st_all["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
        stratum_log2fc=pd.DataFrame(stratum_lfc, index=stratum_names, columns=gene_names),
        stratum_log2fc_shrunk=(
            pd.DataFrame(stratum_lfc_s, index=stratum_names, columns=gene_names) if (compute_stratum_shrink or n_sup == 1) else None
        ),
        stratum_pval=pd.DataFrame(stratum_p, index=stratum_names, columns=gene_names),
        stratum_lfsr=(
            pd.DataFrame(stratum_lfsr, index=stratum_names, columns=gene_names) if (compute_stratum_shrink or n_sup == 1) else None
        ),
        _stratum_se=pd.DataFrame(stratum_se, index=stratum_names, columns=gene_names),
        _stratum_df=pd.DataFrame(stratum_df, index=stratum_names, columns=gene_names),
        _obs_names=obs_names,
        _strata=strata,
        _K_coarse=None,
        _valid_strata=valid_strata,
    )


def _pava_isotonic_1d(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact O(B) Pool-Adjacent-Violators Algorithm (non-decreasing weighted isotonic regression, zero external deps)."""
    n = len(y)
    vals = []
    wts = []
    lens = []
    for i in range(n):
        wi = float(w[i])
        if wi <= 0.0:
            vals.append(float(y[i])); wts.append(0.0); lens.append(1)
            continue
        vi = float(y[i])
        li = 1
        while vals and vals[-1] > vi:
            wp = wts.pop(); vp = vals.pop(); lp = lens.pop()
            wt = wp + wi
            vi = (vp * wp + vi * wi) / wt if wt > 0.0 else 0.5 * (vp + vi)
            wi = wt
            li += lp
        vals.append(vi); wts.append(wi); lens.append(li)
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for v, l in zip(vals, lens):
        out[pos:pos + l] = v
        pos += l
    return out


# Shared by the row reference and its batched implementation. These are the
# existing float32 certificate tolerances, not backend-dependent decisions.
_UMI_GAP_REL, _UMI_GAP_FLOOR, _UMI_Q_CAP, _UMI_Q_ATOL, _UMI_Q_RTOL = 1e-4, 1e-12, 0.15, 5e-3, 5e-4
_UMI_TOL = (_UMI_GAP_REL, _UMI_GAP_FLOOR, _UMI_Q_CAP, _UMI_Q_ATOL, _UMI_Q_RTOL)


def _row_umi_step_1d(z: np.ndarray) -> float:
    """Scale-free 1-UMI step estimator s_i = min(min(z), min_pos_diff(sort(z))), filtering float32 rounding jitter."""
    s_min = float(z.min())
    if s_min <= 0.0:
        return 0.0
    if z.size >= 2:
        zs = np.sort(z)
        dz = np.diff(zs)
        pos_dz = dz[dz > _UMI_GAP_REL * np.maximum(zs[:-1], _UMI_GAP_FLOOR)]
        if pos_dz.size > 0:
            d_min = float(pos_dz.min())
            if d_min < s_min:
                s_min = d_min
    return s_min


def _csr_counts(blk_csr, new_data):
    # Conversion preserves every entry. Share the largest structural
    # buffer read-only; only when already canonical, so no later sorting
    # or deduplication can write through to caller-owned storage.
    indices = blk_csr.indices[:blk_csr.nnz]
    if blk_csr.has_canonical_format:
        indices.flags.writeable = False
    else:
        indices = indices.copy()
    return sp.csr_matrix((new_data, indices, blk_csr.indptr.copy()), shape=blk_csr.shape, copy=False)


def _invert_csr_chunk_umi(blk_csr: sp.csr_matrix, is_logged: bool, steps=None, *, native=True) -> sp.csr_matrix:
    """Invert a single CSR row chunk of log1p- or library-normalized UMI counts back to float32 integer UMI counts."""
    if blk_csr.nnz == 0:
        return blk_csr
    if np.count_nonzero(blk_csr.data[:blk_csr.nnz]) != blk_csr.nnz:
        blk_csr = blk_csr.copy()
        blk_csr.eliminate_zeros()
        if blk_csr.nnz == 0:
            return blk_csr
    n_r = blk_csr.shape[0]
    new_data = umi_rows_cpp(blk_csr, is_logged, _UMI_TOL, convert=True, steps=steps) if native else None
    if new_data is not None:
        return _csr_counts(blk_csr, new_data)
    new_data = np.empty(blk_csr.nnz, dtype=np.float32)
    indptr = blk_csr.indptr
    data = blk_csr.data
    for r in range(n_r):
        p0, p1 = int(indptr[r]), int(indptr[r + 1])
        if p1 <= p0:
            continue
        d_row = data[p0:p1].astype(np.float64)
        z = np.expm1(d_row) if is_logged else d_row
        step = _row_umi_step_1d(z)
        new_data[p0:p1] = np.rint(z / step).astype(np.float32) if step > 0.0 else 0.0
    return sp.csr_matrix((new_data, blk_csr.indices[:blk_csr.nnz].copy(), indptr.copy()), shape=blk_csr.shape)


class _BackedRecoveredMatrix:
    """Streaming row-slice wrapper for backed h5ad/Zarr matrices whose UMI counts are recovered chunk-by-chunk."""
    def __init__(self, base, is_logged: bool, steps=None, native=True):
        self._steps = steps
        self._native = native
        self._base = base
        self._is_logged = bool(is_logged)
        self.shape = base.shape
        self.ndim = 2
        self.dtype = np.dtype(np.float32)

    def __getitem__(self, idx):
        blk = self._base[idx]
        steps = self._steps[idx] if self._steps is not None and isinstance(idx, slice) else None
        if sp.issparse(blk):
            if not getattr(blk, 'has_canonical_format', False):
                steps = None
            return _invert_csr_chunk_umi(blk.tocsr(), self._is_logged, steps=steps, native=self._native)
        arr = np.asarray(blk)
        if arr.ndim == 2:
            return _invert_csr_chunk_umi(sp.csr_matrix(arr, dtype=np.float64), self._is_logged, steps=steps, native=self._native)
        return arr


def _fit_summed_binary_pava_global(
    bin_pava_map: dict,
    val_k: np.ndarray,
    D: int,
    G: int,
    X: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    block_id: np.ndarray | None,
    off_dg: np.ndarray | None,
    wt_dg: np.ndarray | None,
    lfc_threshold: float,
    backend: str,
) -> dict:
    """Sum per-stratum binary counts and per-stratum PAVA expected exposures across supported strata per donor
    before fitting one donor-level NB-GLM. Preserves exact cell-type-conditioned PAVA depth adjustment while
    preventing multi-stratum Firth separation bias accumulation in global summaries."""
    C_tot = np.zeros((D, G), dtype=np.float64)
    E_tot = np.zeros((D, G), dtype=np.float64)
    L_tot = np.zeros(D, dtype=np.float64)
    for k in val_k:
        k_i = int(k)
        if k_i not in bin_pava_map:
            continue
        Ck, Lk, offk = bin_pava_map[k_i]
        C_tot += Ck
        L_tot += Lk
        nk_tot = float(Lk.sum())
        if nk_tot >= 4.0:
            ct_g = Ck.sum(axis=0)
            ex_k = (ct_g >= 1.0) & (ct_g <= nk_tot - 1.0)
            if np.any(ex_k):
                E_tot[:, ex_k] += Lk[:, None] * np.exp(offk[:, ex_k])
    off_tot = np.zeros((D, G), dtype=np.float64)
    em = (L_tot[:, None] > 0.0) & (E_tot > 0.0)
    off_tot[em] = np.log(np.maximum(E_tot[em], 1e-12) / np.maximum(L_tot[:, None].repeat(G, axis=1)[em], 1.0))
    if off_dg is not None:
        off_tot = off_tot + off_dg
    kap_tot = np.ones(D, dtype=np.float64)
    rho_tot = np.where(L_tot > 0.0, 1.0 / np.maximum(L_tot, 1.0), 1.0)
    psi_tot = np.zeros(G, dtype=np.float64)
    out_b = fit_isocline_atom(
        C_tot, L_tot, kap_tot, rho_tot, psi_tot,
        X, X0, X1, block_id=block_id, offset_dg=off_tot, weights_dg=wt_dg,
        gamma_override=np.zeros(D, dtype=np.float64),
        lfc_threshold=float(lfc_threshold), run_shrink=True,
        warn_low_df=False, backend=backend,
    )
    out_b["n_donors_used"] = int(np.sum(L_tot > 0.0))
    return out_b


def _is_strictly_binary_matrix(Y) -> bool:
    """Detect strictly binary 0/1 presence-absence count matrices in O(chunk) memory with immediate fast-exit."""
    if sp.issparse(Y):
        if Y.nnz == 0:
            return False
        d = Y.data
        any_nz = False
        for s0 in range(0, d.size, 1_000_000):
            dc = d[s0:min(s0 + 1_000_000, d.size)]
            if not bool(np.all(np.isfinite(dc))):
                return False
            nz = dc[dc != 0]
            if nz.size > 0:
                any_nz = True
                if not bool(np.all(np.abs(nz - 1.0) <= 1e-6)):
                    return False
        return any_nz
    if isinstance(Y, np.ndarray):
        if Y.ndim != 2 or Y.size == 0:
            return False
        if not bool(np.all(np.isfinite(Y))):
            return False
        nz = Y[Y != 0]
        if nz.size == 0:
            return False
        return bool(np.all(np.abs(nz - 1.0) <= 1e-6))
    # Backed AnnData CSRDataset / CSCDataset / h5py.Dataset / Zarr: stream row chunks with O(chunk) memory!
    if hasattr(Y, "shape") and len(Y.shape) == 2 and Y.shape[0] > 0 and Y.shape[1] > 0:
        any_nz = False
        for _, _, blk in iter_row_chunks(Y, chunk_size=16384):
            if sp.issparse(blk):
                d = blk.data
                if d.size == 0:
                    continue
                if not bool(np.all(np.isfinite(d))):
                    return False
                nz = d[d != 0]
            else:
                arr = np.asarray(blk)
                if not bool(np.all(np.isfinite(arr))):
                    return False
                nz = arr[arr != 0]
            if nz.size == 0:
                continue
            any_nz = True
            if not bool(np.all(np.abs(nz - 1.0) <= 1e-6)):
                return False
        return any_nz
    return False


def _scale_csr_columns(X, weights):
    """Multiply by column weights without building an nnz-sized COO matrix."""
    if not X.has_canonical_format:
        return X.multiply(weights[None, :]).tocsr()
    values = np.empty(X.nnz, dtype=np.result_type(X.dtype, weights.dtype))
    for start in range(0, X.nnz, 1_000_000):
        block = slice(start, min(start + 1_000_000, X.nnz))
        np.multiply(X.data[block], weights[X.indices[block]], out=values[block])
    return _csr_counts(X, values)


def _binary_row_sizes(X):
    """Stored zeros don't affect sums, but must not count toward row depth."""
    sizes = np.diff(X.indptr).astype(np.float64)
    for start in range(0, X.nnz, 1_000_000):
        zeros = np.flatnonzero(X.data[start:min(start + 1_000_000, X.nnz)] == 0)
        if len(zeros):
            rows = np.searchsorted(X.indptr, start + zeros, side="right") - 1
            np.add.at(sizes, rows, -1.)
    return sizes


def _binary_group_counts(Y, X, rows, donors, bins, D, nb):
    """Count a stratum by gene, donor and depth bin, without materializing it.

    Keep each contraction in ascending input row order, including for floats
    near (but not exactly) one. SciPy's axis-zero sums promote small integers.
    Backed readers may supply sparse or dense slices; the dense case uses the
    original float32 conversion. Carry sums across chunks, not partial sums.
    """
    n, g = Y.shape
    if X is not None:
        dtype = np.empty(0, dtype=X.dtype).sum().dtype

        def grouped(ids, size):
            selector = sp.csr_matrix((np.ones(len(rows), dtype=dtype), (ids, rows)),
                                     shape=(size, n))
            return (selector @ X).toarray()
        total = grouped(np.zeros(len(rows), dtype=np.int64), 1)[0]
        return total, grouped(donors, D), grouped(bins, nb)

    total = None
    for start, end, block in iter_row_chunks(Y, chunk_size=16384):
        lo, hi = np.searchsorted(rows, (start, end))
        if lo == hi:
            continue
        selected = block if hi - lo == end - start else block[rows[lo:hi] - start]
        part = selected if sp.issparse(selected) else sp.csr_matrix(selected, dtype=np.float32)
        if total is None:
            dtype = np.empty(0, dtype=part.dtype).sum().dtype
            total = np.zeros(g, dtype=dtype)
            by_donor = np.zeros((D, g), dtype=dtype)
            by_bin = np.zeros((nb, g), dtype=dtype)
        lengths = np.diff(part.indptr)
        np.add.at(total, part.indices, part.data)
        for target, ids in ((by_donor, donors), (by_bin, bins)):
            pos = np.repeat(np.asarray(ids[lo:hi], dtype=np.intp) * g, lengths)
            pos += part.indices
            np.add.at(target.ravel(), pos, part.data)
            del pos
    return total, by_donor, by_bin


def _compute_binary_pava_stratum_offsets(
    Y_in,
    donor_idx: np.ndarray,
    D: int,
    strata: np.ndarray,
    val_k: np.ndarray,
    n_bins: int = 16,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Arm-blind continuous piecewise-linear pooled PAVA expected binary counts E_{kdg} per identifiable stratum.

    Supports in-memory CSR/dense AND backed h5ad/Zarr inputs via chunked streaming. Handles nk < 4 cleanly without KeyError.
    Strictly row- and column-permutation invariant.
    """
    N, G = Y_in.shape
    is_inmem_sp = sp.issparse(Y_in)
    is_inmem_dense = isinstance(Y_in, np.ndarray)
    if is_inmem_sp:
        Y_csr = Y_in.tocsr() if not (sp.isspmatrix_csr(Y_in) or isinstance(Y_in, sp.csr_array)) else Y_in
        nnz_i = _binary_row_sizes(Y_csr)
    elif is_inmem_dense:
        Y_csr = sp.csr_matrix(Y_in, dtype=np.float32)
        if Y_csr.nnz > 0 and bool(np.any(Y_csr.data == 0)):
            Y_csr.eliminate_zeros()
        nnz_i = np.diff(Y_csr.indptr).astype(np.float64)
    else:
        # Backed streaming: compute per-cell nnz in O(chunk) memory!
        Y_csr = None
        nnz_i = np.zeros(N, dtype=np.float64)
        for s0, s1, blk in iter_row_chunks(Y_in, chunk_size=16384):
            if sp.issparse(blk):
                if blk.nnz > 0 and bool(np.any(blk.data == 0)):
                    blk = blk.copy(); blk.eliminate_zeros()
                nnz_i[s0:s1] = np.diff(blk.indptr).astype(np.float64)
            else:
                nnz_i[s0:s1] = np.sum(np.asarray(blk) != 0, axis=1).astype(np.float64)

    nnz_safe = np.clip(nnz_i, 0.5, max(float(G) - 0.5, 0.5))
    log_nnz = np.log(nnz_safe)
    out = {}
    for k in val_k:
        k_int = int(k)
        mk = np.flatnonzero(strata == k_int)
        nk = int(len(mk))
        dk = donor_idx[mk]
        L_d_k = np.bincount(dk, minlength=D).astype(np.float64)
        if nk < 4:
            C_dg = np.zeros((D, G), dtype=np.float64)
            # Populate exact binary counts cleanly even for tiny strata (fixes 3-row binary KeyError!)
            if nk > 0:
                if Y_csr is not None:
                    Xk_s = Y_csr[mk]
                    for d_o in np.flatnonzero(L_d_k > 0):
                        C_dg[d_o] = np.asarray(Xk_s[dk == d_o].sum(axis=0)).ravel()
                else:
                    for r_pos, d_o in zip(mk, dk):
                        row_v = Y_in[int(r_pos):int(r_pos) + 1]
                        C_dg[int(d_o)] += (np.asarray(row_v.sum(axis=0)).ravel() if sp.issparse(row_v) else np.asarray(row_v).ravel())
            out[k_int] = (C_dg, L_d_k, np.zeros((D, G), dtype=np.float64))
            continue

        lnz_k = log_nnz[mk]
        ok_d = np.flatnonzero(L_d_k > 0)
        if len(ok_d) < 2:
            out[k_int] = (np.zeros((D, G)), L_d_k, np.zeros((D, G)))
            continue
        nb = min(n_bins, max(nk // 4, 2))
        p_edges = np.quantile(lnz_k, np.linspace(0.0, 1.0, nb + 1))
        pb_id = np.clip(np.searchsorted(p_edges[1:-1], lnz_k), 0, nb - 1)
        pb_cnt = np.bincount(pb_id, minlength=nb).astype(np.float64)
        pb_x = np.array([float(np.mean(lnz_k[pb_id == bi])) if pb_cnt[bi] > 0 else np.nan for bi in range(nb)])
        pb_ok = (pb_cnt >= 1.0) & np.isfinite(pb_x)
        counts, by_donor, by_bin = _binary_group_counts(Y_in, Y_csr, mk, dk, pb_id, D, nb)
        y_tot = counts.astype(np.float64, copy=False)
        # As before, exclude all-zero and all-one genes from rate inversion.
        expr = (y_tot >= 1.0) & (y_tot <= float(nk) - 1.0)
        if not np.any(expr):
            out[k_int] = (np.zeros((D, G)), L_d_k, np.zeros((D, G)))
            del by_donor, by_bin
            continue
        Ge = int(np.sum(expr))
        C_dg = by_donor.astype(np.float64, copy=False)
        C_dg[:, ~expr] = 0.
        Y_pb = by_bin[:, expr].astype(np.float64, copy=False)
        del by_donor, by_bin
        ux, inv_ux = np.unique(pb_x[pb_ok], return_inverse=True)
        w_u = np.bincount(inv_ux, weights=pb_cnt[pb_ok], minlength=len(ux))
        Y_u = np.zeros((len(ux), Ge), dtype=np.float64)
        Y_pb_ok = Y_pb[pb_ok]
        for ii_u in range(len(inv_ux)):
            Y_u[inv_ux[ii_u]] += Y_pb_ok[ii_u]
        p_emp = Y_u / np.maximum(w_u[:, None], 1.0)
        iso_q = np.empty((len(ux), Ge), dtype=np.float64)
        for gi in range(Ge):
            iso_q[:, gi] = np.clip(_pava_isotonic_1d(p_emp[:, gi], w_u), 1e-6, 1.0 - 1e-6)

        E_e = np.zeros((D, Ge), dtype=np.float64)
        if len(ux) >= 2:
            j_hi = np.clip(np.searchsorted(ux, lnz_k, side="right"), 1, len(ux) - 1)
            j_lo = j_hi - 1
            dx = np.maximum(ux[j_hi] - ux[j_lo], 1e-12)
            t_c = np.clip((lnz_k - ux[j_lo]) / dx, 0.0, 1.0)
            for d_orig in ok_d:
                rd = np.flatnonzero(dk == d_orig)
                w_kn = (
                    np.bincount(j_lo[rd], weights=1.0 - t_c[rd], minlength=len(ux))
                    + np.bincount(j_hi[rd], weights=t_c[rd], minlength=len(ux))
                )
                E_e[d_orig] = w_kn @ iso_q
        else:
            for d_orig in ok_d:
                rd = np.flatnonzero(dk == d_orig)
                E_e[d_orig] = float(len(rd)) * iso_q[0]
        # Transform only occupied genes, in the same row-major order. Avoid
        # expanding both expected counts and donor exposures to full width.
        exposure = np.broadcast_to(L_d_k[:, None], E_e.shape)
        em = (exposure > 0.0) & (E_e > 0.0)
        E_e[em] = np.log(np.maximum(E_e[em], 1e-12) / np.maximum(exposure[em], 1.0))
        E_e[~em] = 0.
        off_dg = np.zeros((D, G), dtype=np.float64)
        off_dg[:, expr] = E_e
        del E_e
        out[k_int] = (C_dg, L_d_k, off_dg)
    return out


def _row_totals(data, indptr, tested):
    """Apply the same float64 pairwise sum as each individual np.sum.

    Rows of equal width share calls, keeping the reduction axis contiguous.
    A flat reduceat has a different reduction order at the normalization bound.
    """
    idx = np.flatnonzero(tested)
    if not len(idx):
        return np.empty(0, dtype=np.float64)
    widths = np.diff(indptr)[idx]
    if len(idx) == len(tested) and np.all(widths == widths[0]):
        # Match the scalar cast before summing, even for very wide rows.
        width = int(widths[0])
        slab = data.reshape(len(idx), width)
        rows = max(1, 1_000_000 // width)
        out = np.empty(len(idx), np.float64)
        for pos in range(0, len(idx), rows):
            out[pos:pos+rows] = np.ascontiguousarray(slab[pos:pos+rows], dtype=np.float64).sum(axis=1)
        return out
    order = np.argsort(widths, kind='stable')
    widths = widths[order]
    out = np.empty(len(idx), np.float64)
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(widths)), len(idx)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        width = int(widths[start])
        rows = max(1, 1_000_000 // width)
        offsets = np.arange(width)
        for pos in range(start, end, rows):
            slot = order[pos:min(pos+rows, end)]
            slab = data[indptr[idx[slot], None] + offsets]
            out[slot] = slab.astype(np.float64, copy=False).sum(axis=1)
    return out


def _maybe_recover_log1p_umi_counts(Y, *, native=True):
    """Exact ALL-ROW-validated scale-free inversion of normalize_total(S) + log1p, log1p(raw_counts), OR unlogged
    normalize_total(S) back to raw UMI counts across sparse, dense, AND backed h5ad/Zarr matrices.

    Validates EVERY non-empty row (>= 3 nonzeros) across the full matrix before converting so mixed UMI + TPM
    matrices never corrupt non-UMI rows. Non-invertible continuous matrices (e.g., TPM, log2(x+1), log TPM, or
    mixed matrices) fail the all-row integrality certificate and are returned untouched.
    """
    is_sp = sp.issparse(Y)
    is_dense = isinstance(Y, np.ndarray)
    is_backed = (not is_sp) and (not is_dense)
    if is_dense:
        if Y.ndim != 2 or Y.size == 0 or not np.issubdtype(Y.dtype, np.floating):
            return Y, False
        if not bool(np.all(np.isfinite(Y))) or float(Y.min()) < 0.0:
            return Y, False
        nz_vals = Y[Y > 0]
        if nz_vals.size == 0:
            return Y, False
        frac_ni = float(np.mean(np.abs(nz_vals - np.rint(nz_vals)) > 1e-4))
        max_nz = float(nz_vals.max())
        Y_csr = sp.csr_matrix(Y, dtype=np.float64)
    elif is_sp:
        Y_csr = Y.tocsr() if not (sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array)) else Y
        if Y_csr.nnz == 0 or not np.issubdtype(Y_csr.data.dtype, np.floating):
            return Y, False
        # O(chunk) streaming scan (<= 8 MB peak RAM, zero full-nnz float64 allocation!)
        d_raw = Y_csr.data[:Y_csr.nnz]
        n_nz_tot = 0
        n_ni_tot = 0
        has_exp_zero = False
        max_nz = 0.0
        for s0 in range(0, d_raw.size, 1_000_000):
            dc = d_raw[s0:min(s0 + 1_000_000, d_raw.size)]
            lower = float(dc.min())
            if not bool(np.all(np.isfinite(dc))) or lower < 0.0:
                return Y, False
            nz = dc if lower > 0.0 else dc[dc != 0]
            if nz.size != dc.size:
                has_exp_zero = True
            if nz.size == 0:
                continue
            n_nz_tot += int(nz.size)
            n_ni_tot += int(np.sum(np.abs(nz - np.rint(nz)) > 1e-4))
            cm = float(nz.max())
            if cm > max_nz:
                max_nz = cm
        if n_nz_tot == 0:
            return Y, False
        frac_ni = float(n_ni_tot) / float(n_nz_tot)
        # Fast O(1) pre-check on raw integer sparse matrices (frac_ni < 0.05):
        # unlogged normalize_total(S) MUST have constant row sums across non-empty rows!
        if frac_ni < 0.05:
            _rs_chk = np.asarray(Y_csr.sum(axis=1)).ravel()
            _rs_pos = _rs_chk[_rs_chk > 0.0]
            if _rs_pos.size >= 5:
                _med_c = float(np.median(_rs_pos))
                if float(np.mean(np.abs(_rs_pos - _med_c) <= 0.02 * max(_med_c, 1e-12))) < 0.90:
                    return Y, False
        if has_exp_zero:
            Y_csr = Y_csr.copy()
            Y_csr.eliminate_zeros()
    else:
        if not (hasattr(Y, "shape") and len(Y.shape) == 2 and Y.shape[0] > 0 and Y.shape[1] > 0):
            return Y, False
        if hasattr(Y, "dtype") and not np.issubdtype(np.dtype(Y.dtype), np.floating):
            return Y, False
        # Fast chunked summary pass over backed matrix for finiteness, non-negativity, frac_ni, max_nz
        n_nz_tot = 0
        n_ni_tot = 0
        max_nz = 0.0
        for _, _, blk in iter_row_chunks(Y, chunk_size=16384):
            d = blk.data if sp.issparse(blk) else np.asarray(blk).ravel()
            if d.size == 0:
                continue
            if not np.issubdtype(d.dtype, np.floating):
                return Y, False
            if not bool(np.all(np.isfinite(d))) or float(d.min()) < 0.0:
                return Y, False
            nz = d[d > 0]
            if nz.size == 0:
                continue
            n_nz_tot += int(nz.size)
            n_ni_tot += int(np.sum(np.abs(nz - np.rint(nz)) > 1e-4))
            m_b = float(nz.max())
            if m_b > max_nz:
                max_nz = m_b
        if n_nz_tot == 0:
            return Y, False
        frac_ni = float(n_ni_tot) / float(n_nz_tot)
        Y_csr = None

    # Candidate modes: (1) log1p-normalized (max <= 20), (2) unlogged normalize_total(S) (requires constant row sums S!)
    cands = ([True, False] if max_nz <= 20.0 else [False]) if frac_ni >= 0.05 else [False]
    chosen_logged = None
    candidate_steps = candidate_counts = None
    # Raw integer-valued rows can satisfy every row check yet subsequently
    # fail the matrix-level step test. Defer their full float32 output buffer.
    fuse_counts = not is_backed and frac_ni >= 0.05

    def _validate_all_rows(is_logged: bool) -> bool:
        nonlocal candidate_steps, candidate_counts
        candidate_steps = candidate_counts = None
        n_eval = 0
        n_pass = 0
        n_step_gt1 = 0
        row_sums = []
        chunks_it = [(0, Y_csr.shape[0], Y_csr)] if (Y_csr is not None) else iter_row_chunks(Y, chunk_size=16384)
        cached = np.empty(Y.shape[0], dtype=np.float64) if is_backed and native else None
        for row0, row1, blk in chunks_it:
            b_csr = blk.tocsr() if sp.issparse(blk) else sp.csr_matrix(np.asarray(blk), dtype=np.float64)
            if is_backed and b_csr.nnz > 0 and np.count_nonzero(b_csr.data) != b_csr.nnz:
                b_csr = b_csr.copy(); b_csr.eliminate_zeros()
            indp = b_csr.indptr
            dat = b_csr.data[:b_csr.nnz]
            min_counts, min_fraction = 3, .95
            batched = umi_rows_cpp(
                b_csr, is_logged, _UMI_TOL, convert=fuse_counts,
                certificate=(min_counts, min_fraction),
            ) if native else None
            if batched is False:
                return False
            if batched is not None:
                steps, candidate_counts = batched
                tested = np.diff(indp) >= min_counts
                if not is_logged:
                    row_sums.extend(_row_totals(dat, indp, tested))
                n_eval += int(tested.sum())
                n_pass += int(tested.sum())
                n_step_gt1 += int(np.sum(steps[tested] > 1.01))
                if cached is not None:
                    cached[row0:row1] = steps
                elif not is_backed and not fuse_counts:
                    candidate_steps = steps
                continue
            cached = None
            for r in range(b_csr.shape[0]):
                p0, p1 = int(indp[r]), int(indp[r + 1])
                if p1 - p0 < min_counts:
                    continue
                d_row = dat[p0:p1].astype(np.float64)
                if not is_logged:
                    row_sums.append(float(np.sum(d_row)))
                z = np.expm1(d_row) if is_logged else d_row
                if not bool(np.all(np.isfinite(z))):
                    return False
                step = _row_umi_step_1d(z)
                if step <= 0.0:
                    return False
                n_eval += 1
                if step > 1.01:
                    n_step_gt1 += 1
                q = z / step
                if float(np.mean(np.abs(q - np.rint(q)) < np.minimum(_UMI_Q_CAP, _UMI_Q_ATOL + _UMI_Q_RTOL * np.abs(q)))) >= min_fraction:
                    n_pass += 1
                else:
                    # Strict 100% all-row integrality: reject immediately if ANY non-empty row fails (zero TPM row corruption!)
                    return False
        if is_backed:
            candidate_steps = cached
        if n_eval < 5:
            return False
        if not is_logged:
            rs_arr = np.asarray(row_sums, dtype=np.float64)
            med_s = float(np.median(rs_arr))
            if med_s <= 0.0 or float(np.mean(np.abs(rs_arr - med_s) <= 0.02 * med_s)) < 0.99:
                return False
            # For integer-valued unlogged float matrices (frac_ni < 0.05), only invert when median step > 1.01
            if frac_ni < 0.05 and float(n_step_gt1) / float(n_eval) < 0.50:
                return False
        return True

    for is_logged in cands:
        if _validate_all_rows(is_logged):
            chosen_logged = is_logged
            break

    if chosen_logged is None:
        return Y, False

    kind_msg = (
        "log1p-normalized UMI counts; inverted each cell via expm1(X) / row_step"
        if chosen_logged
        else "library-size-normalized UMI counts; inverted each cell via X / row_step"
    )
    warnings.warn(
        f"Detected {kind_msg} back to raw UMI counts for depth-invariant count modeling. Pass raw UMI counts directly when available.",
        UserWarning,
        stacklevel=3,
    )
    if is_backed:
        return _BackedRecoveredMatrix(Y, chosen_logged, candidate_steps, native=native), True
    Y_rec = (_csr_counts(Y_csr, candidate_counts) if candidate_counts is not None
             else _invert_csr_chunk_umi(Y_csr, chosen_logged, steps=candidate_steps, native=native))
    return (Y_rec if is_sp else Y_rec.toarray()), True

def de(
    adata,
    donor_key: str,
    formula: str,
    contrast,
    basis: str | None = "auto",
    strata_key: str | None = None,
    layer: str | None = None,
    donor_metadata: pd.DataFrame | None = None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    compute_stratum_shrink: bool = False,
    chunk_size: int = 100_000,
    backend: str = "auto",
) -> IsoclineResult:
    """Donor-aware single-cell differential expression across bulk, discrete cell types, or cluster-free cell states.

    With ``basis="auto"`` (default), Isocline partitions cells arm-blind using a within-donor hollow
    correlation chart, a donor-replicated unimodal valley tree, and one-step pooled-within-leaf
    Mahalanobis assignment, then runs calibrated donor-level Firth QLF per design-supported state
    combined by unweighted Simes across all supported states and Benjamini-Hochberg. Unimodal single-population shifts (and two-state
    composition shifts up to ~4 within-state SD apart) stay ``K = 1`` and are tested as global DE;
    pass an explicit embedding (e.g. ``basis="X_pca"``) to absorb continuous abundance gradients,
    or pass ``strata_key=`` when cell-type identity is known (including strong cell-type-specific
    shifts or disjoint condition-specific states). The secondary ``pval_global`` column reports a
    calibrated donor-clustered equal-weight cross-state summary (reducing identically to ``pval``
    when ``K = 1`` or for multi-coefficient contrasts ``q >= 2``), while primary inference uses ``pval`` and ``padj``.

    When ``block`` is given with ``strata_key=`` or an explicit embedding ``basis=`` and at least two usable
    strata, the cohort block mode (``fixed_schur`` vs ``random_intercept``) is resolved once across all active
    ``(stratum, block)`` observations and enforced consistently across per-stratum and joint fits. In such a
    fixed-block cohort, strata without within-block residual degrees of freedom, including those with zero
    complete within-patient pairs, stay marginally untested (``stratum_pval = 1.0``, ``stratum_log2fc = NaN``)
    while still pooling df in the joint global fit. The default ``basis="auto"`` path does neither: each state
    resolves its own block mode from its own donors.
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    from ._windows import RowWindows, row_windows
    Y = canonicalize_sparse_checked(adata.layers[layer] if layer is not None else adata.X)
    _rw_owned = row_windows(Y, chunk_size, native=b == "cpp")
    Y = _rw_owned
    try:
        return _de_impl(
            adata=adata, donor_key=donor_key, formula=formula, contrast=contrast,
            donor_metadata=donor_metadata, block=block, basis=basis, strata_key=strata_key,
            layer=layer, offset=offset, weights=weights, lfc_threshold=lfc_threshold,
            compute_stratum_shrink=compute_stratum_shrink, backend=b, chunk_size=chunk_size,
            Y=Y, t0=t0,
        )
    finally:
        if isinstance(_rw_owned, RowWindows):
            _rw_owned.close()


def _de_impl(
    adata, donor_key, formula, contrast, donor_metadata, block, basis, strata_key,
    layer, offset, weights, lfc_threshold, compute_stratum_shrink, backend, chunk_size,
    Y, t0,
):
    from ._windows import RowWindows
    b = backend
    if not (isinstance(Y, RowWindows) and Y.unit_steps):
        Y, _ = _maybe_recover_log1p_umi_counts(Y, native=b != "numpy")
    N, G = Y.shape
    gene_names = _deduplicate_names([str(g) for g in adata.var_names])
    obs_names = adata.obs_names

    if donor_key not in adata.obs.columns:
        raise ValueError(f"donor_key {donor_key!r} not found in adata.obs.")
    if int((adata.obs.columns == donor_key).sum()) > 1:
        raise ValueError(f"donor_key column {donor_key!r} is duplicated in adata.obs; deduplicate column names first.")
    if adata.obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} contains missing (NaN) values.")
    donor_col = adata.obs[donor_key]

    if donor_metadata is None:
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        sort_ord = np.argsort(uniq_strs)
        uniq_donors = [uniq_strs[i] for i in sort_ord]
        inv_ord = np.empty(len(sort_ord), dtype=np.int64)
        inv_ord[sort_ord] = np.arange(len(sort_ord), dtype=np.int64)
        donor_idx = inv_ord[codes_raw].astype(np.int64)
        D = len(uniq_donors)
        # True O(N) first-row extraction (zero O(N*D) loop!)
        first_pos = _first_occurrence_positions(donor_idx, D)
        meta_donor = adata.obs.iloc[first_pos].copy()
        meta_donor.index = uniq_donors
        block_id = None
        if block is not None:
            if block not in meta_donor.columns:
                raise ValueError(f"block column {block!r} not found in donor metadata.")
            if int((meta_donor.columns == block).sum()) > 1:
                raise ValueError(f"block column {block!r} is duplicated in donor metadata; deduplicate column names first.")
            if meta_donor[block].isna().any():
                raise ValueError(f"block column {block!r} contains missing (NaN) values.")
            block_id, _ = pd.factorize(meta_donor[block], sort=True)
            block_id = block_id.astype(np.int32)
        meta_donor_design = _snap_block_constant_metadata(
            meta_donor, block_id, exclude_cols={donor_key} | ({block} if block is not None else set()), formula=formula
        )
        X, X0, X1, coef_cols, factor_keys, X_raw_d, L_raw_d = build_design_and_contrast_full(meta_donor_design, formula, contrast)
        formula_tokens = set()
        for fk in factor_keys:
            formula_tokens.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(fk.name())))
        if block is not None:
            formula_tokens.add(block)
        seen_obs_cols = set()
        for j_c in range(adata.obs.shape[1]):
            col_c = adata.obs.columns[j_c]
            if col_c in seen_obs_cols:
                continue
            seen_obs_cols.add(col_c)
            if col_c == donor_key or col_c not in formula_tokens:
                continue
            vals_c = adata.obs.iloc[:, j_c]
            c_codes, _ = pd.factorize(vals_c, use_na_sentinel=True)
            first_c = c_codes[first_pos]
            if np.any(c_codes != first_c[donor_idx]):
                bad_mask = c_codes != first_c[donor_idx]
                bad_d = [uniq_donors[i] for i in np.unique(donor_idx[bad_mask])[:3]]
                raise ValueError(
                    f"Design covariate {col_c!r} varies within donor_key={donor_key!r} (e.g. donors {bad_d}). "
                    "For paired/repeated-measures within-donor designs, pass a sample-level donor_key (e.g. "
                    "`sample_id`) and pass `block='patient'` for O(G*D*p^2) block-Schur or random-intercept modeling."
                )
    else:
        meta_ids = donor_metadata.index.astype(str)
        if meta_ids.has_duplicates:
            dups = pd.Index(meta_ids[meta_ids.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"donor_metadata.index contains duplicate donor IDs: {dups}.")
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        present_set = set(uniq_strs)
        missing = sorted(present_set - set(meta_ids))[:5]
        if missing:
            raise ValueError(f"Donors in adata.obs[{donor_key!r}] missing from donor_metadata.index: {missing}.")
        present_mask = np.fromiter((d in present_set for d in meta_ids), dtype=bool, count=len(meta_ids))
        uniq_donors = [d for d, keep in zip(meta_ids, present_mask) if keep]
        d_map = {d: i for i, d in enumerate(uniq_donors)}
        remap = np.array([d_map[u] for u in uniq_strs], dtype=np.int64)
        donor_idx = remap[codes_raw]
        D = len(uniq_donors)
        meta_donor = _drop_unused_categories(donor_metadata.iloc[np.flatnonzero(present_mask)])
        meta_donor.index = uniq_donors
        offset = _subset_optional_dg_matrix(offset, present_mask, uniq_donors, len(meta_ids), G)
        weights = _subset_optional_dg_matrix(weights, present_mask, uniq_donors, len(meta_ids), G)
        block_id = None
        if block is not None:
            if block not in meta_donor.columns:
                raise ValueError(f"block column {block!r} not found in donor metadata.")
            if int((meta_donor.columns == block).sum()) > 1:
                raise ValueError(f"block column {block!r} is duplicated in donor metadata; deduplicate column names first.")
            if meta_donor[block].isna().any():
                raise ValueError(f"block column {block!r} contains missing (NaN) values.")
            block_id, _ = pd.factorize(meta_donor[block], sort=True)
            block_id = block_id.astype(np.int32)
        meta_donor_design = _snap_block_constant_metadata(
            meta_donor, block_id, exclude_cols={donor_key} | ({block} if block is not None else set()), formula=formula
        )
        X, X0, X1, coef_cols, _, X_raw_d, L_raw_d = build_design_and_contrast_full(meta_donor_design, formula, contrast)
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]

    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)

    # Exact Bulk / Global Pseudobulk limit when N == D or both basis and strata_key are None!
    if strata_key is None and (N == D or basis is None):
        st = compute_strata_sufficient_stats(
            Y, donor_idx, np.zeros(N, dtype=np.int64), K=1, D=D, backend=b, chunk_size=chunk_size,
        )
        kap_dg_0 = None
        if st.get("kappa_kg") is not None and st.get("depth_ratio_kd") is not None:
            kap_dg_0 = np.maximum(1.0 + st["depth_ratio_kd"][0][:, None] * (st["kappa_kg"][0][None, :] - 1.0), 1.0)
        _is_bin_bnone = _is_strictly_binary_matrix(Y)
        if _is_bin_bnone:
            _bp = _compute_binary_pava_stratum_offsets(Y, donor_idx, D, np.zeros(N, dtype=np.int64), np.array([0], dtype=np.int64))
            _Cb, _Lb, _ob = _bp[0]
            res = fit_isocline_atom(
                _Cb, _Lb, np.ones(D, dtype=np.float64), np.where(_Lb > 0, 1.0 / np.maximum(_Lb, 1.0), 1.0),
                np.zeros(G, dtype=np.float64), X, X0, X1, block_id=block_id,
                offset_dg=(_ob if off_dg is None else (_ob + off_dg)), weights_dg=wt_dg,
                gamma_override=np.zeros(D, dtype=np.float64),
                lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
            )
            p_disp_bnone = np.full(G, np.nan, dtype=np.float64)
            q_disp_bnone = np.full(G, np.nan, dtype=np.float64)
        else:
            res = fit_isocline_atom(
                st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
                X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg, kappa_dg=kap_dg_0,
                lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
            )
            p_disp_bnone, q_disp_bnone = fit_companion_dispersion_test(st, np.array([True]), X, X0.shape[1], res["tested"], block_id=block_id, X_raw=X_raw_d, L_raw=L_raw_d)
        padj = _bh_tested_only(res["pval"], res["tested"])
        table = pd.DataFrame({
            "gene": gene_names,
            "log2fc": res["log2fc"], "log2fc_shrunk": res["log2fc_shrunk"],
            "se": res["se"], "stat": res["stat"], "pval": res["pval"], "padj": padj, "lfsr": res["lfsr"],
            "pval_global": res["pval"], "pval_smooth": np.ones(G), "pval_rare": np.ones(G),
            "pval_disp": p_disp_bnone, "padj_disp": q_disp_bnone,
            "converged": res["converged"],
        })
        return IsoclineResult(
            table=table,
            diagnostics={
                "mode": "bulk_unified" if N == D else "global_pseudobulk",
                "block_mode": res["block_mode"],
                "block_icc": float(res["block_icc"]),
                "backend": b, "n_cells": N, "n_donors": D, "n_genes": G,
                "n_genes_tested": int(np.sum(res["tested"])),
                "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
                "contrast_cols": coef_cols, "d0_global": float(res["d0_global"]),
                "kappa4_donor": float(res["kappa4_donor"]), "geff_ratio": float(res["geff_ratio"]),
                "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
            },
        )

    # Build continuous manifold OR discrete cell-type strata
    if strata_key is not None:
        if strata_key not in adata.obs.columns:
            raise ValueError(f"strata_key {strata_key!r} not found in adata.obs.")
        # Fast O(N) vectorized factorization (zero string sort on 50M cells!)
        codes_s, uniques_s = pd.factorize(adata.obs[strata_key], sort=False)
        if np.any(codes_s < 0):
            raise ValueError(f"strata_key {strata_key!r} contains missing (NaN) values.")
        s_strs = [str(u) for u in uniques_s]
        s_ord = np.argsort(s_strs)
        stratum_names = [s_strs[i] for i in s_ord]
        inv_s = np.empty(len(s_ord), dtype=np.int64)
        inv_s[s_ord] = np.arange(len(s_ord), dtype=np.int64)
        strata = inv_s[codes_s].astype(np.int64)
        K = len(stratum_names)
        mf = {"strata": strata, "K_strata": K, "K_coarse_full": None, "n_comp": K, "k_eff": 0}
        mode_name = "discrete_strata"
        basis_used = f"strata:{strata_key}"
    else:
        if basis in ("auto", "within_donor_pca"):
            return _run_state_geometry_de(
                Y, donor_idx, D, X, X0, X1, coef_cols, gene_names, obs_names,
                block_id, off_dg, wt_dg, float(lfc_threshold), bool(compute_stratum_shrink),
                b, chunk_size, t0, X_raw=X_raw_d, L_raw=L_raw_d,
            )
        elif basis in adata.obsm:
            Z = np.asarray(adata.obsm[basis], dtype=np.float64)
            if not np.all(np.isfinite(Z)):
                raise ValueError(f"Embedding adata.obsm[{basis!r}] contains NaN or Inf values.")
            basis_used = f"obsm:{basis}"
        else:
            raise KeyError(
                f"Requested basis {basis!r} not found in adata.obsm (available: {list(adata.obsm.keys())}). "
                "Pass basis='within_donor_pca', basis='auto', or basis=None for global mode."
            )
        if Z.shape[1] == 0:
            mf = {"strata": np.zeros(N, dtype=np.int64), "K_strata": 1, "K_coarse_full": None, "n_comp": 1, "comp_labels": np.zeros(N, dtype=np.int64), "k_eff": 1}
        else:
            mf = build_pure_graph_manifold(Z, donor_idx, D, X, p0=p0)
        strata = mf["strata"]
        K = mf["K_strata"]
        stratum_names = [f"stratum_{k}" for k in range(K)]
        mode_name = "continuous_manifold"

    # Step 1: Streaming 2-pass zero-copy sufficient statistics
    st_all = compute_strata_sufficient_stats(
        Y, donor_idx, strata, K=K, D=D, backend=b, chunk_size=chunk_size,
    )
    _pack_state_buffers(st_all)
    C_kdg = st_all["C"]
    L_kd, kappa_kd, rho_kd, psi_kg = st_all["L"], st_all["kappa"], st_all["rho"], st_all["psi_cell"]
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)
    stratum_designs_sup: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k_i in range(K):
        has_k = L_kd[k_i] > 0.0
        if not np.any(has_k):
            continue
        est_k = resolve_stratum_design(X_raw_d, L_raw_d, has_k, block_id=block_id, require_replication=False)
        if est_k["supported"]:
            valid_strata[k_i] = True
            Xk = est_k["X_stratum"]
            p0k = int(est_k["p0_stratum"])
            stratum_designs_sup[k_i] = (Xk, Xk[:, :p0k], Xk[:, p0k:])
        else:
            da_only_strata[k_i] = True
    val_k = np.where(valid_strata)[0]
    Kv = len(val_k)

    # Precompute rotation-invariant smooth spectral eigenspace blocks on val_k
    R_s = 0
    U_sm_sub = None
    pi_sm = None
    sm_blocks = []
    if mf["K_coarse_full"] is not None and Kv >= 3:
        Kc = mf["K_coarse_full"][np.ix_(val_k, val_k)]
        dc = np.maximum(Kc.sum(axis=1), 1e-12)
        Sc = Kc / np.sqrt(np.outer(dc, dc))
        evals_c, evecs_c = np.linalg.eigh(Sc)
        order = np.argsort(evals_c)[::-1]
        evals_c, evecs_c = evals_c[order], evecs_c[:, order]
        lam_c = np.maximum(0.0, 1.0 - evals_c[1:])
        R_cand = min(int(np.sum(lam_c < 0.95)), 6)
        while R_cand > 0 and R_cand < len(lam_c) and R_cand < 12 and abs(float(lam_c[R_cand] - lam_c[R_cand - 1])) < 1e-3:
            R_cand += 1
        if R_cand > 0:
            pi_sm = L_kd[val_k].sum(axis=1)
            pi_sm = pi_sm / max(float(pi_sm.sum()), 1e-12)
            Phi_raw = evecs_c[:, 1:1 + R_cand] / np.sqrt(np.maximum(dc, 1e-12))[:, None]
            Phi_c = Phi_raw - (pi_sm @ Phi_raw)[None, :]
            lam_sel = lam_c[:R_cand]
            raw_blocks = []
            b_start = 0
            for b_i in range(1, R_cand):
                if abs(float(lam_sel[b_i] - lam_sel[b_i - 1])) >= 1e-2:
                    raw_blocks.append((b_start, b_i))
                    b_start = b_i
            raw_blocks.append((b_start, R_cand))
            U_parts = []
            col_cur = 0
            for bs, be in raw_blocks:
                Pb = Phi_c[:, bs:be]
                Wb = Pb * np.sqrt(np.maximum(pi_sm, 0.0))[:, None]
                Gb = Wb.T @ Wb
                ev_b, V_b = np.linalg.eigh(0.5 * (Gb + Gb.T))
                kp_b = ev_b > 1e-10 * max(float(ev_b[-1]), 1e-12)
                if np.any(kp_b):
                    Ub = Pb @ (V_b[:, kp_b] / np.sqrt(ev_b[kp_b])[None, :])
                    mb = int(Ub.shape[1])
                    U_parts.append(Ub)
                    sm_blocks.append((col_cur, col_cur + mb, float(np.mean(lam_sel[bs:be]))))
                    col_cur += mb
            if U_parts:
                U_sm_sub = np.hstack(U_parts)
                R_s = int(U_sm_sub.shape[1])

    # Cluster IDs for donor/block-clustered cross-stratum influence aggregation
    if block_id is not None:
        _, cl_id = np.unique(block_id, return_inverse=True)
        cl_id = cl_id.astype(np.int64)
        B_cl = int(np.max(cl_id)) + 1
    else:
        cl_id = np.arange(D, dtype=np.int64)
        B_cl = D

    # Accumulators for influence-function smooth spectral modes (zero extra IRLS calls!)
    need_smooth_inf = (R_s > 0) and (Kv >= 3)
    if need_smooth_inf:
        W_sm_g = np.zeros(G, dtype=np.float64)
        U_sm_g = np.zeros((R_s, G), dtype=np.float64)
        B_sm0 = np.zeros((q, G), dtype=np.float64)
        B_sm = np.zeros((R_s, q, G), dtype=np.float64)
        Psi_sm0 = np.zeros((q, B_cl, G), dtype=np.float64)
        Psi_sm = np.zeros((R_s, q, B_cl, G), dtype=np.float64)
        Vp_sm0 = np.zeros(G, dtype=np.float64)
        Vp_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vp_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)
        Vpe_sm0 = np.zeros(G, dtype=np.float64)
        Vpe_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vpe_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)
        Vg_sm0 = np.zeros(G, dtype=np.float64)
        Vg_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vg_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)
        info_sm = np.zeros(B_cl, dtype=bool)

    # Step 2: Per-stratum native-count fits
    stratum_lfc = np.full((K, G), np.nan, dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_df = np.ones((K, G), dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    stratum_tested = np.zeros((K, G), dtype=bool)
    stratum_lfc_s = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None
    stratum_lfsr = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None
    tested_any = np.zeros(G, dtype=bool)

    gamma_k = np.zeros((Kv, D), dtype=np.float64)
    v_donor_k = np.zeros((Kv, D), dtype=np.float64)
    tau2_k = np.full((Kv, G), 0.05, dtype=np.float64)
    k4_list, geff_list = [], []
    block_mode_stratum = "none"
    if block_id is not None and Kv > 0:
        _, d_obs, blk_obs = stratum_block_observations(L_kd, val_k, cl_id)
        block_mode_stratum = resolve_block_mode(
            X0[d_obs], X1[d_obs], blk_obs, cl_id[d_obs] if Kv >= 2 else None,
        )
    p_rmg = np.ones((max(Kv, 1), G), dtype=np.float64)
    lfc_rmg = np.zeros((max(Kv, 1), G), dtype=np.float64)
    ran_k = np.zeros(max(Kv, 1), dtype=bool)
    am_single = None

    _is_bin_sup = _is_strictly_binary_matrix(Y)
    _bin_pava_sup = None
    if _is_bin_sup and Kv > 0:
        _bin_pava_sup = _compute_binary_pava_stratum_offsets(Y, donor_idx, D, strata, val_k)

    def _fit_state(k):
        X_k, X0_k, X1_k = stratum_designs_sup.get(int(k), (X, X0, X1))
        if _bin_pava_sup is not None and int(k) in _bin_pava_sup:
            _Cb_s, _Lb_s, _ob_s = _bin_pava_sup[int(k)]
            _off_s = _ob_s if off_dg is None else (_ob_s + off_dg)
            return fit_isocline_atom(
                _Cb_s, _Lb_s, np.ones(D, dtype=np.float64), np.where(_Lb_s > 0, 1.0 / np.maximum(_Lb_s, 1.0), 1.0),
                np.zeros(G, dtype=np.float64),
                X_k, X0_k, X1_k, block_id=block_id, offset_dg=_off_s, weights_dg=wt_dg,
                gamma_override=np.zeros(D, dtype=np.float64),
                lfc_threshold=float(lfc_threshold),
                run_shrink=(compute_stratum_shrink or (Kv == 1)),
                warn_low_df=(Kv == 1),
                backend=b,
                return_influence=(need_smooth_inf or (Kv >= 2 and q == 1)),
                cluster_id=cl_id,
                n_clusters=B_cl,
                cohort_block_mode=block_mode_stratum if Kv >= 2 else None,
            )
        else:
            kap_dg_s = None
            if st_all.get("kappa_kg") is not None and st_all.get("depth_ratio_kd") is not None:
                kap_dg_s = np.maximum(1.0 + st_all["depth_ratio_kd"][k][:, None] * (st_all["kappa_kg"][k][None, :] - 1.0), 1.0)
            return fit_isocline_atom(
                C_kdg[k], L_kd[k], kappa_kd[k], rho_kd[k], psi_kg[k],
                X_k, X0_k, X1_k, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg, kappa_dg=kap_dg_s,
                lfc_threshold=float(lfc_threshold),
                run_shrink=(compute_stratum_shrink or (Kv == 1)),
                warn_low_df=(Kv == 1),
                backend=b,
                return_influence=(need_smooth_inf or (Kv >= 2 and q == 1)),
                cluster_id=cl_id,
                n_clusters=B_cl,
                cohort_block_mode=block_mode_stratum if Kv >= 2 else None,
            )

    marginal = None
    if Kv >= 2 and q == 1:
        wm, _ = _state_weight_plan(C_kdg, L_kd, val_k, strata, wt_dg, _bin_pava_sup)
        marginal = _InfluenceSum(wm, val_k, _fit_state, normalize=True)
    for i_m, k in enumerate(val_k):
        am = _fit_state(k)
        tested_any |= am["tested"]
        ran_k[i_m] = np.any(am["tested"])
        p_rmg[i_m] = am["pval"]
        lfc_rmg[i_m] = np.nan_to_num(am["log2fc"], nan=0.0)
        stratum_lfc[k] = am["log2fc"]
        stratum_se[k] = am["se"]
        stratum_df[k] = am["df_total"]
        stratum_p[k] = am["pval"]
        stratum_tested[k] = am["tested"]
        if compute_stratum_shrink:
            stratum_lfc_s[k] = am["log2fc_shrunk"]
            stratum_lfsr[k] = am["lfsr"]
        gamma_k[i_m] = am["gamma"]
        v_donor_k[i_m] = am["v_donor"]
        if "tau2_trend" in am:
            tau2_k[i_m] = am["tau2_trend"]
        if ran_k[i_m]:
            k4_list.append(float(am["kappa4_donor"]))
            geff_list.append(float(am["geff_ratio"]))
        if Kv == 1:
            am_single = am
        if Kv >= 2 and q == 1 and ('infl_cl' in am):
            marginal.append(am)
        if need_smooth_inf and "infl_cl" in am:
            info_sm |= am["info_cl"]
            tm = am["tested"] & np.isfinite(am["v_prior_c"]) & (am["v_prior_c"] > 1e-20)
            v_tot_k = np.maximum(am["v_prior_c"] + am["v_gauge_c"], 1e-12)
            wk = float(pi_sm[i_m]) * np.where(tm, 1.0 / v_tot_k, 0.0)
            wk2 = wk * wk
            u_k = U_sm_sub[i_m]
            uu_k = np.outer(u_k, u_k)
            bc_k = am["beta_c"]
            inf_k = am["infl_cl"]
            vp_k = wk2 * np.where(tm, am["v_prior_c"], 0.0)
            vpe_k = wk2 * np.where(tm, am["v_prior_eff_c"], 0.0)
            vg_k = wk2 * np.where(tm, am["v_gauge_c"], 0.0)
            wb_k = wk[None, :] * bc_k
            wi_k = wk[None, None, :] * inf_k
            W_sm_g += wk
            U_sm_g += u_k[:, None] * wk[None, :]
            B_sm0 += wb_k
            B_sm += u_k[:, None, None] * wb_k[None, :, :]
            Psi_sm0 += wi_k
            Psi_sm += u_k[:, None, None, None] * wi_k[None, :, :, :]
            Vp_sm0 += vp_k
            Vp_sm1 += u_k[:, None] * vp_k[None, :]
            Vp_sm2 += uu_k[:, :, None] * vp_k[None, None, :]
            Vpe_sm0 += vpe_k
            Vpe_sm1 += u_k[:, None] * vpe_k[None, :]
            Vpe_sm2 += uu_k[:, :, None] * vpe_k[None, None, :]
            Vg_sm0 += vg_k
            Vg_sm1 += u_k[:, None] * vg_k[None, :]
            Vg_sm2 += uu_k[:, :, None] * vg_k[None, None, :]

    # Step 3: Global test via joint stratum-blocked Firth QLF (zero synthetic direct-standardized pooling!)
    res_glob = None
    reference_measure_mode = "joint_stratum_blocked"
    n_donors_used_global = int(np.sum(L_kd[val_k].sum(axis=0) > 0)) if Kv >= 1 else int(np.sum(L_kd.sum(axis=0) > 0))
    if Kv == 1 and am_single is not None:
        res_glob = am_single
        reference_measure_mode = "single_stratum"
    elif Kv >= 2:
        k4_med = float(np.median(k4_list)) if k4_list else 0.0
        geff_med = float(np.median(geff_list)) if geff_list else 1.0
        if _bin_pava_sup is not None:
            res_glob = _fit_summed_binary_pava_global(
                _bin_pava_sup, val_k, D, G, X, X0, X1, block_id, off_dg, wt_dg, float(lfc_threshold), b,
            )
        else:
            res_glob = fit_joint_stratum_global(
                val_k, st_all, gamma_k, v_donor_k, tau2_k, X, X0, X1,
                block_id=block_id, block_mode_stratum=block_mode_stratum,
                offset_dg=off_dg, weights_dg=wt_dg, lfc_threshold=float(lfc_threshold),
                run_shrink=True, kappa4_prior=k4_med, geff_prior=geff_med, backend=b,
            )
        if res_glob is not None:
            n_donors_used_global = int(res_glob["n_donors_used"])
    if res_glob is None:
        warnings.warn(
            "No identifiable micro-stratum spans full donor design rank; "
            "falling back to unstandardized global donor counts for the global test.",
            UserWarning,
            stacklevel=2,
        )
        mode_name = f"{mode_name}_global_fallback"
        reference_measure_mode = "global_unstandardized_fallback"
        C_g = C_kdg.sum(axis=0, dtype=np.float64)
        L_g = L_kd.sum(axis=0)
        k_g = np.ones(D, dtype=np.float64)
        r_g = np.where(L_g > 0, np.sum(rho_kd * (L_kd ** 2), axis=0) / np.maximum(L_g ** 2, 1e-30), 1.0)
        psi_g = np.mean(psi_kg, axis=0)
        n_donors_used_global = int(np.sum(L_g > 0))
        res_glob = fit_isocline_atom(
            C_g, L_g, k_g, r_g, psi_g, X, X0, X1,
            block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
            lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
        )
    p_global = res_glob["pval"]
    tested_any |= res_glob["tested"]

    # Step 4: Exact O(m)-rotation-invariant eigenvalue-block smooth F-tests + Weighted Simes combination
    p_smooth = np.ones(G, dtype=np.float64)
    has_smooth = False
    if need_smooth_inf and sm_blocks:
        ok_g = W_sm_g > 1e-12
        if np.any(ok_g):
            fixed_blk = block_mode_stratum == "fixed_schur"
            B_sm_cl = int(np.sum(info_sm)) if fixed_blk else B_cl
            p_cl_sm = min(p - (1 if fixed_blk else 0), max(B_sm_cl - 1, 0))
            df_cl_sm = max(float(B_sm_cl - p_cl_sm), 1.0)
            k4_med = float(np.median(k4_list)) if k4_list else 0.0
            df_base_sm = max(df_cl_sm / (1.0 + 0.5 * k4_med), 0.5)

            wg = W_sm_g[ok_g]
            inv_w = 1.0 / wg
            inv_w2 = inv_w * inv_w
            ubar = U_sm_g[:, ok_g] * inv_w[None, :]
            theta_all = (B_sm[:, :, ok_g] - ubar[:, None, :] * B_sm0[None, :, ok_g]) * inv_w[None, None, :]
            psi_all = (Psi_sm[:, :, :, ok_g] - ubar[:, None, None, :] * Psi_sm0[None, :, :, ok_g]) * inv_w[None, None, None, :]
            ub_g = ubar.T
            Vp_1_all = Vp_sm1[:, ok_g].T; Vpe_1_all = Vpe_sm1[:, ok_g].T; Vg_1_all = Vg_sm1[:, ok_g].T
            Vp_2_all = Vp_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vpe_2_all = Vpe_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vg_2_all = Vg_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vp_0_o = Vp_sm0[ok_g]; Vpe_0_o = Vpe_sm0[ok_g]; Vg_0_o = Vg_sm0[ok_g]

            p_blk_list, w_blk_list = [], []
            for bs, be, lam_b in sm_blocks:
                mb = be - bs
                ub_b = ub_g[:, bs:be]
                ub_out = ub_b[:, :, None] * ub_b[:, None, :]
                th_b = theta_all[bs:be]
                ps_b = psi_all[bs:be]
                Vp_b = (Vp_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vp_1_all[:, None, bs:be] - Vp_1_all[:, bs:be, None] * ub_b[:, None, :] + Vp_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vpe_b = (Vpe_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vpe_1_all[:, None, bs:be] - Vpe_1_all[:, bs:be, None] * ub_b[:, None, :] + Vpe_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vg_b = (Vg_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vg_1_all[:, None, bs:be] - Vg_1_all[:, bs:be, None] * ub_b[:, None, :] + Vg_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vp_b = 0.5 * (Vp_b + Vp_b.transpose(0, 2, 1))
                Vpe_b = 0.5 * (Vpe_b + Vpe_b.transpose(0, 2, 1))
                Vg_b = 0.5 * (Vg_b + Vg_b.transpose(0, 2, 1))
                V_cl_b = np.einsum("rqcg,sqcg->grs", ps_b, ps_b) / float(q)

                ev_pe, U_pe = np.linalg.eigh(Vpe_b)
                ev_pe_max = np.maximum(ev_pe[:, -1], 0.0)
                keep_pe = ev_pe > (1e-8 * np.maximum(ev_pe_max, 1e-30))[:, None]
                r_eff_pe = np.sum(keep_pe, axis=1)
                inv_ev_pe = np.where(keep_pe, 1.0 / np.maximum(ev_pe, 1e-30), 0.0)
                u_vc_u = np.einsum("gri,grs,gsi->gi", U_pe, V_cl_b, U_pe)
                s2_b = np.where(r_eff_pe > 0, np.sum(inv_ev_pe * u_vc_u, axis=1) / np.maximum(r_eff_pe.astype(np.float64), 1.0), np.nan)
                df_b_vec = np.maximum(np.full(int(np.sum(ok_g)), df_base_sm, dtype=np.float64) * np.maximum(r_eff_pe.astype(np.float64), 1.0) / float(mb), 0.5)
                eb_b = smyth_phipson_eb(s2_b, df_b_vec, robust=True)
                s2_post_b = eb_b["s2_post"]
                df_tot_b = eb_b["df_total"]

                V_tot_b = s2_post_b[:, None, None] * Vp_b + Vg_b
                V_tot_b = 0.5 * (V_tot_b + V_tot_b.transpose(0, 2, 1))
                ev_t, U_t = np.linalg.eigh(V_tot_b)
                ev_t_max = np.maximum(ev_t[:, -1], 0.0)
                keep_t = ev_t > (1e-8 * np.maximum(ev_t_max, 1e-30))[:, None]
                r_eff_t = np.sum(keep_t, axis=1)
                inv_ev_t = np.where(keep_t, 1.0 / np.maximum(ev_t, 1e-30), 0.0)

                proj_t = np.einsum("gri,rqg->giq", U_t, th_b)
                q_form = np.sum(inv_ev_t[:, :, None] * (proj_t * proj_t), axis=(1, 2))
                if lfc_threshold > 0.0:
                    tr_inv_t = np.sum(inv_ev_t, axis=1)
                    tau_rad = float(lfc_threshold) * np.sqrt(np.maximum(tr_inv_t, 0.0))
                    q_form = np.maximum(np.sqrt(np.maximum(q_form, 0.0)) - tau_rad, 0.0) ** 2
                df1_b = np.maximum(r_eff_t.astype(np.float64) * float(q), 1.0)
                f_b = np.where(r_eff_t > 0, q_form / df1_b, 0.0)
                pm_b = np.ones(G, dtype=np.float64)
                pm_b[ok_g] = np.where(
                    r_eff_t > 0,
                    np.clip(np.nan_to_num(stats.f.sf(np.maximum(f_b, 0.0), df1_b, df_tot_b), nan=1.0), 0.0, 1.0),
                    1.0,
                )
                p_blk_list.append(pm_b)
                w_blk_list.append(float(mb) / (1.0 + lam_b))
            if p_blk_list:
                has_smooth = True
                p_smooth = combine_weighted_simes(np.vstack(p_blk_list), np.array(w_blk_list, dtype=np.float64))

    # Step 5: Fine Micro-Strata / Rare Niche DE (Weighted Simes)
    p_rare = np.ones(G, dtype=np.float64)
    has_rare = False
    peak_lfc = res_glob["log2fc"].copy()
    if Kv > 1 and np.any(ran_k):
        has_rare = True
        p_rmg, lfc_rmg = p_rmg[ran_k], lfc_rmg[ran_k]
        p_rare = combine_weighted_simes(p_rmg, weights=None)
        best_r = np.argmin(p_rmg, axis=0)
        best_r_p = p_rmg[best_r, np.arange(G)]
        if q == 1:
            peak_lfc = np.where(best_r_p < p_global, lfc_rmg[best_r, np.arange(G)], res_glob["log2fc"])

    if has_smooth:
        active_p = [p_global, p_smooth]
        if has_rare:
            active_p.append(p_rare)
        p_omni = combine_weighted_simes(np.vstack(active_p), weights=None)
    elif Kv >= 2 and np.any(ran_k):
        _ws_k = val_k[ran_k]
        _p_ws, _has_ws = _combine_tested_simes(stratum_p[_ws_k], stratum_tested[_ws_k])
        _p_comb = combine_weighted_simes(np.vstack([p_global, _p_ws]), weights=None)
        p_omni = np.where(_has_ws, _p_comb, p_global)
    else:
        p_omni = p_global
    padj = _bh_tested_only(p_omni, tested_any)

    if _is_bin_sup:
        p_disp_exp = np.full(G, np.nan, dtype=np.float64)
        q_disp_exp = np.full(G, np.nan, dtype=np.float64)
    else:
        p_disp_exp, q_disp_exp = fit_companion_dispersion_test(st_all, valid_strata, X, X0.shape[1], tested_any, block_id=block_id, X_raw=X_raw_d, L_raw=L_raw_d)
    # Exact cell-fraction-weighted marginal log2fc across identifiable strata when Kv >= 2 and q == 1
    # (matches bulk marginal fold-change on multi-state cohorts without changing any p-value or null!).
    marg_lfc = res_glob["log2fc"]
    marg_se = res_glob["se"]
    marg_lfcs = res_glob["log2fc_shrunk"]
    marg_lfsr = res_glob["lfsr"]
    if Kv >= 2 and q == 1:
        cell_cnt_k = np.bincount(strata[strata >= 0], minlength=K).astype(np.float64)[val_k]
        if float(cell_cnt_k.sum()) > 0.0:
            w_cell_k = cell_cnt_k / float(cell_cnt_k.sum())
            slfc_v = stratum_lfc[val_k]
            sse_v = stratum_se[val_k]
            sdf_v = stratum_df[val_k]
            fin_sl = np.isfinite(slfc_v) & np.isfinite(sse_v) & (sse_v > 0.0)
            w_den = np.sum(np.where(fin_sl, w_cell_k[:, None], 0.0), axis=0)
            has_m = w_den > 0.0
            wn = np.where(fin_sl & has_m[None, :], w_cell_k[:, None] / np.maximum(w_den[None, :], 1e-12), 0.0)
            marg_lfc = np.where(has_m, np.sum(wn * np.nan_to_num(slfc_v, nan=0.0), axis=0), res_glob["log2fc"])
            marg_se = _donor_clustered_marg_se(wn, sse_v, marginal, res_glob["se"], has_m, int(len(np.unique(block_id))) if block_id is not None else int(D), int(X.shape[1]), has_block=(block_id is not None))
            marg_df = np.where(has_m, np.sum(wn * np.nan_to_num(sdf_v, nan=1.0), axis=0), np.full(G, 10.0))
            sh_m, _, lf_m = asymmetric_ash_shrink(marg_lfc, marg_se, np.maximum(marg_df, 0.5), symmetric=True)
            marg_lfcs = np.where(has_m, sh_m, res_glob["log2fc_shrunk"])
            marg_lfsr = np.where(has_m, lf_m, res_glob["lfsr"])
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": marg_lfc,
        "log2fc_shrunk": marg_lfcs,
        "peak_log2fc": peak_lfc,
        "se": marg_se,
        "stat": res_glob["stat"],
        "pval": p_omni,
        "padj": padj,
        "lfsr": marg_lfsr,
        "pval_global": p_global,
        "pval_smooth": p_smooth,
        "pval_rare": p_rare,
        "pval_disp": p_disp_exp,
        "padj_disp": q_disp_exp,
        "converged": res_glob["converged"],
    })

    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": mode_name,
            "block_mode": res_glob["block_mode"],
            "block_icc": float(res_glob["block_icc"]),
            "basis_used": basis_used,
            "reference_measure_mode": reference_measure_mode,
            "backend": b,
            "n_cells": N,
            "n_donors": D,
            "n_donors_used_global": n_donors_used_global,
            "n_genes": G,
            "n_genes_tested": int(np.sum(tested_any)),
            "n_nonconverged": int(np.sum(res_glob["tested"] & ~res_glob["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res_glob["d0_global"]),
            "kappa4_donor": float(res_glob["kappa4_donor"]),
            "geff_ratio": float(res_glob["geff_ratio"]),
            "n_strata_total": int(K),
            "n_strata_identifiable": int(len(val_k)),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_components": int(mf["n_comp"]),
            "has_smooth": has_smooth,
            "has_rare": has_rare,
            "k_eff": int(mf["k_eff"]),
            "frac_non_int": float(st_all["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
        stratum_log2fc=pd.DataFrame(stratum_lfc, index=stratum_names, columns=gene_names),
        stratum_log2fc_shrunk=(
            pd.DataFrame(stratum_lfc_s, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        stratum_pval=pd.DataFrame(stratum_p, index=stratum_names, columns=gene_names),
        stratum_lfsr=(
            pd.DataFrame(stratum_lfsr, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        _stratum_se=pd.DataFrame(stratum_se, index=stratum_names, columns=gene_names),
        _stratum_df=pd.DataFrame(stratum_df, index=stratum_names, columns=gene_names),
        _obs_names=obs_names,
        _strata=strata,
        _K_coarse=mf["K_coarse_full"],
        _valid_strata=valid_strata,
    )
