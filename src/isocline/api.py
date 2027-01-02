"""Public interface of Isocline: `bulk` for samples, `de` for single cells.

Both bring their input to counts per donor (and cell state) and hand them to the one model in `evidence`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ast
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

from ._pbx import is_pbx_input, load_pbx_as_anndata, load_pbx_matrix
from . import evidence as _ev
from ._backends import csr_scan_cpp, force_numpy_backend, resolve_backend, scanned_once, scoped_threads
from ._design import build_design_and_contrast, snap_block_constant_metadata
from ._scale import _is_strictly_binary_matrix, linear_scale, scale_csr_columns
from .manifold import build_pure_graph_manifold, diffuse_stratum_fields, interpolate_cell_isoclines
from ._windows import RowWindows, in_memory, read_once, row_windows
from .math_core import _StatePlanes, _statistics, canonicalize_sparse_checked, compute_strata_sufficient_stats, iter_row_chunks
from .state_geometry import find_states, pooled_hollow_chart, strays


@dataclass
class IsoclineResult:
    """Result of `isocline.bulk()` and `isocline.de()`.

    table: one row per gene (`evidence` orders genes, `pval` and `padj` say which to believe; `pval_global` tests the average over cell states,
    `pval_disp` the variation between the cells of a donor); stratum_*: the same quantities by cell state (states x genes).
    """
    table: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    stratum_log2fc: pd.DataFrame | None = None
    stratum_log2fc_shrunk: pd.DataFrame | None = None
    stratum_pval: pd.DataFrame | None = None
    stratum_padj: pd.DataFrame | None = None
    stratum_se: pd.DataFrame | None = None
    stratum_lfsr: pd.DataFrame | None = None
    _obs_names: object | None = field(default=None, repr=False)
    _strata: np.ndarray | None = field(default=None, repr=False)
    _K_coarse: np.ndarray | None = field(default=None, repr=False)
    _valid_strata: np.ndarray | None = field(default=None, repr=False)
    _backend: str = field(default="auto", repr=False)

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
        src = self.stratum_log2fc_shrunk if (shrunk and self.stratum_log2fc_shrunk is not None) else self.stratum_log2fc
        if genes is None:
            sig_mask = self.table["padj"].notna() & (self.table["padj"] < 0.05)
            sig = self.table.loc[sig_mask, "gene"].tolist()
            genes = sig[:50] if sig else self.table.nsmallest(min(20, len(self.table)), "pval")["gene"].tolist()
        genes = [str(g) for g in genes]
        sub = src.loc[:, genes].values

        with force_numpy_backend(self._backend == "numpy"):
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
        with force_numpy_backend(self._backend == "numpy"):
            cell_mat = interpolate_cell_isoclines(sub, self._strata, self._valid_strata, self._K_coarse, n_smooth=smooth_steps)
        idx_out = [str(x) for x in self._obs_names] if self._obs_names is not None else None
        return pd.DataFrame(cell_mat, index=idx_out, columns=genes)

    def to_long_df(self) -> pd.DataFrame:
        """Return tidy long-format `(stratum, gene, log2fc, log2fc_shrunk, se, stat, pval, padj, lfsr)` DataFrame
        compatible with `decoupler`, `fgsea`, `GSEApy`, `muscat`, and `dreamlet`."""
        if self.stratum_log2fc is None or self.stratum_pval is None:
            t = self.table
            out = pd.DataFrame({
                "stratum": "all",
                "gene": t["gene"].values,
                "log2fc": t["log2fc"].values,
                "log2fc_shrunk": t["log2fc_shrunk"].values if "log2fc_shrunk" in t.columns else t["log2fc"].values,
                "se": t["se"].values,
                "stat": t["stat"].values,
                "pval": t["pval"].values,
                "padj": t["padj"].values,
                "lfsr": t["lfsr"].values if "lfsr" in t.columns else np.nan,
            })
            return out
        strata = list(self.stratum_log2fc.index)
        genes = list(self.stratum_log2fc.columns)
        K, G = len(strata), len(genes)
        lfc = self.stratum_log2fc.to_numpy(dtype=np.float64)
        lfc_s = self.stratum_log2fc_shrunk.to_numpy(dtype=np.float64) if self.stratum_log2fc_shrunk is not None else lfc
        se = self.stratum_se.to_numpy(dtype=np.float64) if self.stratum_se is not None else np.full((K, G), np.nan)
        pv = self.stratum_pval.to_numpy(dtype=np.float64)
        if self.stratum_padj is not None:
            qa = self.stratum_padj.to_numpy(dtype=np.float64)
        else:
            qa = np.full((K, G), np.nan)
            for k in range(K):
                ok = np.isfinite(lfc[k]) & np.isfinite(pv[k])
                qa[k] = _bh(pv[k], ok)
        lf = self.stratum_lfsr.to_numpy(dtype=np.float64) if self.stratum_lfsr is not None else np.full((K, G), np.nan)
        q_dim = int(self.diagnostics.get("q", 1))
        st_arr = _stat_from_pval_and_wald(pv.ravel(), lfc.ravel(), se.ravel(), None, q=q_dim).reshape(K, G)
        return pd.DataFrame({
            "stratum": np.repeat(strata, G),
            "gene": np.tile(genes, K),
            "log2fc": lfc.ravel(),
            "log2fc_shrunk": lfc_s.ravel(),
            "se": se.ravel(),
            "stat": st_arr.ravel(),
            "pval": pv.ravel(),
            "padj": qa.ravel(),
            "lfsr": lf.ravel(),
        })

    def to_anndata(self, adata, key_added: str = "isocline", *, inplace: bool = True):
        """Attach Isocline results to `adata.uns[key_added]` and per-gene columns to `adata.var`."""
        target = adata if inplace else adata.copy()
        clean_diag = {}
        for k, v in self.diagnostics.items():
            if isinstance(v, (str, int, float, bool, np.integer, np.floating, np.bool_)):
                clean_diag[str(k)] = v.item() if isinstance(v, np.generic) else v
            elif isinstance(v, np.ndarray) and v.dtype != object:
                clean_diag[str(k)] = v
            elif isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool)) for x in v):
                clean_diag[str(k)] = np.asarray(v)
        payload = {
            "table": self.table.copy(),
            "diagnostics": clean_diag,
        }
        for attr in ("stratum_log2fc", "stratum_log2fc_shrunk", "stratum_se", "stratum_pval", "stratum_padj", "stratum_lfsr"):
            val = getattr(self, attr, None)
            if val is not None:
                payload[attr] = val.copy()
        target.uns[key_added] = payload
        idx_tab = self.table.drop_duplicates(subset=["gene"]).set_index("gene")
        aligned = idx_tab.reindex([str(g) for g in target.var_names])
        for col in ("log2fc", "log2fc_shrunk", "se", "stat", "pval", "padj", "baseMean", "AveExpr"):
            if col in aligned.columns:
                target.var[f"{key_added}_{col}"] = aligned[col].to_numpy()
        return target



# ---------------------------------------------------------------------------
# Tables and arguments
# ---------------------------------------------------------------------------
def _bh(p, use):
    """Benjamini-Hochberg over the tested genes; NaN for the others."""
    q = np.full(len(p), np.nan)
    if np.any(use):
        q[use] = multipletests(p[use], method="fdr_bh")[1]
    return q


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


def _block_of(meta, block):
    """Integer code of the block of every sample."""
    if block is None:
        return None
    if block not in meta.columns:
        raise ValueError(f"block column {block!r} not found in the metadata.")
    if int((meta.columns == block).sum()) > 1:
        raise ValueError(f"block column {block!r} is duplicated in the metadata; deduplicate column names first.")
    if meta[block].isna().any():
        raise ValueError(f"block column {block!r} contains missing (NaN) values.")
    return pd.factorize(meta[block], sort=True)[0].astype(np.int32)


def _test(st, states, X0, X1, block_id, off, wt, lfc_threshold, cells, backend):
    """Level test on the given states."""
    r = _ev.infer(st, states, X0, X1, block=block_id, off=off, wt=wt, delta=float(lfc_threshold) * _ev.LN2, cells=cells, backend=backend)
    repeated = block_id is not None and len(np.unique(block_id)) < len(X1)
    r["block_mode"] = "_and_".join(kind for kind in ("within", "between", "apart") if repeated and kind in r["kinds"]) or "none"
    if not r["nodes"]:
        warnings.warn("No residual degrees of freedom to learn how much donors vary (returning pval=1.0).", UserWarning, stacklevel=4)
    return r


def _spread(st, states, X0, X1, block_id, wt, tested, binary, backend):
    """P-values for a change in the variation between the cells of a donor (NaN without counts of single cells)."""
    p = np.full(len(tested), np.nan)
    if not (binary or st.get("squares") is None or float(st["frac_non_int"]) > 1e-4):
        g = _ev.infer(st, states, X0, X1, block=block_id, wt=wt, spread=True, backend=backend)["gene"]
        use = g["tested"] & tested
        p[use] = np.clip(g["pval"][use], 0.0, 1.0)
    return p, _bh(p, np.isfinite(p))


_LN_2PI = float(np.log(2.0 * np.pi))
_LN_2 = float(np.log(2.0))


def _norm_isf_from_log_sf(log_sf: np.ndarray) -> np.ndarray:
    """Exact upper-tail standard normal quantile z = Phi^{-1}(1 - exp(log_sf)) with zero underflow down to log_sf = -1e30."""
    ls = np.asarray(log_sf, dtype=np.float64)
    out = np.zeros_like(ls, dtype=np.float64)
    mid = np.isfinite(ls) & (ls < 0.0) & (ls > -680.0)
    if np.any(mid):
        out[mid] = stats.norm.isf(np.exp(ls[mid]))
    ext = np.isfinite(ls) & (ls <= -680.0)
    if np.any(ext):
        # Asymptotic inversion of log(erfc(z/sqrt(2))/2) = -0.5*z^2 - log(z) - 0.5*log(2*pi) + log(1 - z^-2 + 3*z^-4 - 15*z^-6)
        u = -2.0 * ls[ext] - _LN_2PI
        z = np.sqrt(np.maximum(u - np.log(np.maximum(u, 1.0)), 1.0))
        for _ in range(4):
            inv2 = 1.0 / (z * z)
            s = 1.0 - inv2 * (1.0 - inv2 * (3.0 - 15.0 * inv2))
            ds = inv2 / z * (2.0 - inv2 * (12.0 - 90.0 * inv2))
            f = -0.5 * z * z - np.log(z) - 0.5 * _LN_2PI + np.log(np.maximum(s, 1e-300)) - ls[ext]
            df = -z - 1.0 / z + ds / np.maximum(s, 1e-300)
            z = np.maximum(z - f / df, 1.0)
        out[ext] = z
    out[ls >= 0.0] = 0.0
    out[~np.isfinite(ls)] = np.nan
    return out


def _stat_from_log_pval(log_pval, sign, q: int = 1) -> np.ndarray:
    """Exact signed normal quantile (q=1) or chi2 quantile (q>1) directly from natural log(p) with zero saturation at p < 1e-300."""
    lp = np.asarray(log_pval, dtype=np.float64)
    if q > 1:
        out = np.zeros_like(lp, dtype=np.float64)
        mid = np.isfinite(lp) & (lp < 0.0) & (lp > -680.0)
        if np.any(mid):
            out[mid] = stats.chi2.isf(np.exp(lp[mid]), q)
        ext = np.isfinite(lp) & (lp <= -680.0)
        if np.any(ext):
            # Exact asymptotic chi2_q upper tail: log P(chi2_q > x) = -x/2 + (q/2 - 1)*log(x/2) - log Gamma(q/2) + O(1/x)
            from scipy.special import gammaln
            k2 = 0.5 * float(q)
            lg = float(gammaln(k2))
            x = np.maximum(-2.0 * lp[ext], float(q))
            for _ in range(4):
                f = -0.5 * x + (k2 - 1.0) * np.log(0.5 * x) - lg - lp[ext]
                df = -0.5 + (k2 - 1.0) / x
                x = np.maximum(x - f / df, float(q))
            out[ext] = x
        out[~np.isfinite(lp)] = np.nan
        return out
    sgn = np.asarray(sign, dtype=np.float64)
    return sgn * _norm_isf_from_log_sf(lp - _LN_2)


def _stat_from_pval_and_wald(p, lfc, se, evidence, q: int = 1, peak_lfc=None) -> np.ndarray:
    """Unclamped test statistic: exact norm/chi2 isf for p > 1e-290, and seamless exact tail continuation beyond float64 underflow."""
    p = np.asarray(p, dtype=np.float64)
    lfc = np.asarray(lfc, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    if peak_lfc is not None:
        sign = np.sign(np.where(lfc == 0.0, peak_lfc, lfc))
    else:
        sign = np.sign(lfc)
    # Use exact log(p) wherever float64 p has not underflowed; seamlessly continue using exact Wald / evidence z^2 below 1e-290!
    ok_p = np.isfinite(p) & (p > 1e-290)
    lp = np.full_like(p, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp[ok_p] = np.log(np.clip(p[ok_p], 1e-300, 1.0))
    ext = np.isfinite(p) & (p <= 1e-290)
    if np.any(ext):
        # Underflowed tail (p <= 1e-290): compute exact continuous log_pval from finite evidence and/or Wald |lfc|/se!
        z_floor = float(stats.norm.isf(0.5e-290))  # exact Phi^{-1}(1 - 0.5e-290) = 36.439744...
        z_wald = np.where(np.isfinite(lfc[ext]) & np.isfinite(se[ext]) & (se[ext] > 0.0), np.abs(lfc[ext]) / np.where(se[ext] > 0.0, se[ext], 1.0), 0.0)
        if evidence is not None:
            ev_ext = np.asarray(evidence, dtype=np.float64)[ext]
            z_ev = np.sqrt(np.maximum(np.where(np.isfinite(ev_ext), ev_ext, 0.0), 0.0))
            z_use = np.maximum(np.maximum(z_ev, z_wald), z_floor)
        else:
            z_use = np.maximum(z_wald, z_floor)
        if q == 1:
            # Invertible exact normal log two-sided tail so _stat_from_log_pval recovers z_use seamlessly!
            lp[ext] = _LN_2 - 0.5 * z_use * z_use - np.log(z_use) - 0.5 * _LN_2PI + np.log(1.0 - 1.0 / (z_use * z_use))
        else:
            from scipy.special import gammaln
            x_use = np.maximum(z_use * z_use, float(stats.chi2.isf(1e-290, q)))
            k2 = 0.5 * float(q)
            lp[ext] = -0.5 * x_use + (k2 - 1.0) * np.log(0.5 * x_use) - float(gammaln(k2))
    out = _stat_from_log_pval(lp, sign, q=q)
    out = np.where(np.isfinite(p) & (p >= 1.0), 0.0, out)
    return out


def _abundance_summary(st, states, Y=None, *, gamma=None):
    """Compute DESeq2-style baseMean, limma-style AveExpr (log2 CPM), pct_expressed, and n_donors_detected."""
    L_mat = np.asarray(st["L"], dtype=np.float64)
    D = L_mat.shape[1]
    G = int(st["C"].shape[2]) if hasattr(st["C"], "shape") and len(st["C"].shape) == 3 else int(np.asarray(st["C"][int(states[0])]).shape[1])
    C_d = np.zeros((D, G), dtype=np.float64)
    L_d = np.zeros(D, dtype=np.float64)
    for k in states:
        ki = int(k)
        C_d += st["C"][ki]
        L_d += L_mat[ki]
    active = L_d > 0.0
    G = C_d.shape[1]
    if not np.any(active):
        return {
            "baseMean": np.zeros(G, dtype=np.float64),
            "AveExpr": np.full(G, np.log2(0.5), dtype=np.float64),
            "pct_expressed": np.zeros(G, dtype=np.float64),
            "n_donors_detected": np.zeros(G, dtype=np.int64),
        }
    L_a = L_d[active]
    if gamma is not None and len(gamma) == len(L_d):
        sf = np.exp(np.asarray(gamma, dtype=np.float64)[active]) * (L_a / max(float(np.mean(L_a)), 1e-300))
    else:
        sf = L_a / max(float(np.mean(L_a)), 1e-300)
    sf = np.maximum(sf, 1e-300)
    base_mean, ave_expr, n_don_det = np.zeros(G), np.zeros(G), np.zeros(G, dtype=np.int64)
    for d, size, per_million in zip(np.flatnonzero(active), sf, 1e6 / np.maximum(L_a, 1e-300)):  # one donor after the other: no further donors x genes arrays
        base_mean += C_d[d] / size
        ave_expr += np.log2(C_d[d] * per_million + 0.5)
        n_don_det += C_d[d] > 0.0
    base_mean /= len(L_a)
    ave_expr /= len(L_a)
    if Y is not None and Y.shape[0] > 0:
        N = int(Y.shape[0])
        _SLICE_NNZ = 1_000_000  # <= 8 MiB temp int64 cast in np.bincount (zero peak-RSS spike!)

        def _add_csr_pos(mat, acc):
            if mat.has_canonical_format:
                n_el = int(mat.nnz)
                idx_arr = mat.indices[:n_el]
                val_arr = mat.data[:n_el]
                for pos in range(0, n_el, _SLICE_NNZ):
                    end = min(pos + _SLICE_NNZ, n_el)
                    vs = val_arr[pos:end]
                    ix_s = idx_arr[pos:end]
                    if np.all(vs > 0.0):
                        acc += np.bincount(ix_s, minlength=G)
                    else:
                        acc += np.bincount(ix_s[vs > 0.0], minlength=G)
            else:
                # Non-canonical CSR may contain duplicate (row, col) indices; deduplicate in bounded 8k-row chunks without mutating caller!
                n_rows = int(mat.shape[0])
                for r0 in range(0, n_rows, 8_192):
                    sub = mat[r0 : min(r0 + 8_192, n_rows)].copy().tocsr()
                    sub.sum_duplicates()
                    n_el = int(sub.nnz)
                    if n_el > 0:
                        vs = sub.data[:n_el]
                        ix_s = sub.indices[:n_el]
                        acc += np.bincount(ix_s[vs > 0.0], minlength=G)

        if sp.issparse(Y) and Y.format == "csr":
            nnz_g = np.zeros(G, dtype=np.int64)
            _add_csr_pos(Y, nnz_g)
            pct = nnz_g.astype(np.float64) / float(N)
        elif isinstance(Y, RowWindows) and getattr(Y, "_pages", None) is not None and getattr(Y, "_row_mask", None) is None:
            # Read compact spilled pages directly (~16 MiB/page, zero 100k-row CSR allocation!)
            nnz_g = np.zeros(G, dtype=np.int64)
            for pi in range(len(Y._pages)):
                ptr, ix, val = Y._read(pi)
                tot = int(ptr[-1])
                for pos in range(0, tot, _SLICE_NNZ):
                    end = min(pos + _SLICE_NNZ, tot)
                    vs = val[pos:end]
                    ix_s = ix[pos:end]
                    if np.all(vs > 0.0):
                        nnz_g += np.bincount(ix_s, minlength=G)
                    else:
                        nnz_g += np.bincount(ix_s[vs > 0.0], minlength=G)
            pct = nnz_g.astype(np.float64) / float(N)
        elif isinstance(Y, np.ndarray):
            pct = np.mean(Y > 0.0, axis=0).astype(np.float64)
        else:
            # Backed HDF5 without RowWindows (zero-spill fallback) or row-masked RowWindows: bounded 8k-row streaming!
            nnz_g = np.zeros(G, dtype=np.int64)
            for _, _, blk in iter_row_chunks(Y, chunk_size=8_192):
                if sp.issparse(blk):
                    _add_csr_pos(blk.tocsr(), nnz_g)
                else:
                    nnz_g += np.sum(np.asarray(blk) > 0.0, axis=0)
            pct = nnz_g.astype(np.float64) / float(N)
    else:
        pct = n_don_det / len(L_a)
    return {
        "baseMean": base_mean,
        "AveExpr": ave_expr,
        "pct_expressed": np.clip(pct, 0.0, 1.0),
        "n_donors_detected": n_don_det,
    }


def _table(gene_names, r, spread=None, abundance=None):
    g, t = r["gene"], r["gene"]["tested"]
    p = np.clip(np.where(t, g["pval"], 1.0), 0.0, 1.0)
    tab = {
        "gene": gene_names, "log2fc": g["log2fc"], "log2fc_shrunk": g["shrunk"], "peak_log2fc": g["peak_log2fc"], "se": g["se"],
        "stat": _stat_from_pval_and_wald(p, g["log2fc"], g["se"], g["evidence"], q=r["q"], peak_lfc=g["peak_log2fc"]),
        "evidence": g["evidence"], "pval": p, "padj": _bh(p, t), "lfsr": g["lfsr"], "pval_global": np.clip(np.where(t, g["pval_global"], 1.0), 0.0, 1.0),
    }
    if abundance is not None:
        for k in ("baseMean", "AveExpr", "pct_expressed", "n_donors_detected"):
            tab[k] = abundance[k]
    if spread is not None:
        tab["pval_disp"], tab["padj_disp"] = spread
    return pd.DataFrame(tab)


def _state_tables(r, states, K, names, gene_names):
    """Per-state tables on the full list of states (NaN or 1 where a state was not used)."""
    out = {}
    st_idx = np.asarray(states, dtype=int)
    for name, fill in (("log2fc", np.nan), ("shrunk", np.nan), ("se", np.nan), ("pval", 1.0), ("lfsr", 1.0)):
        M = np.full((K, len(gene_names)), fill)
        M[st_idx] = np.where(r["tested_states"], r["states"][name], fill)
        out[name] = pd.DataFrame(M, index=names, columns=gene_names)
    Q = np.full((K, len(gene_names)), np.nan)
    for row_i, k in enumerate(st_idx):
        use = r["tested_states"][row_i]
        pv = np.clip(np.where(use, r["states"]["pval"][row_i], 1.0), 0.0, 1.0)
        Q[k] = _bh(pv, use)
    out["padj"] = pd.DataFrame(Q, index=names, columns=gene_names)
    return out


# ---------------------------------------------------------------------------
# Bulk
# ---------------------------------------------------------------------------
def bulk(
    counts,
    metadata: pd.DataFrame | None,
    formula: str,
    contrast,
    gene_names=None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    backend: str = "auto",
    n_threads: int | None = None,
) -> IsoclineResult:
    with force_numpy_backend(str(backend).lower() == "numpy"), scoped_threads(n_threads):
        res = _bulk_impl(counts, metadata, formula, contrast, gene_names=gene_names, block=block, offset=offset, weights=weights, lfc_threshold=lfc_threshold, backend=backend)
        res._backend = str(backend).lower()
        return res


def _bulk_impl(
    counts,
    metadata: pd.DataFrame | None,
    formula: str,
    contrast,
    gene_names=None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    backend: str = "auto",
) -> IsoclineResult:
    """Differential expression between bulk samples, with no settings to tune.

    formula, contrast: the design and what to test in it (a column or factor name, a list of them, `("factor", "B", "C")`, or a matrix `L` for `L @ beta = 0`).
    block: column that names the patient (animal, plate) of every sample. A patient is one unit: samples under different conditions are compared inside the
    patient, patients under one condition with each other, and repeated samples under one condition count once.
    A DataFrame of counts needs a unique sample ID in every row; name the patient of repeated samples with `block`.
    offset: log exposures (samples x genes), for example transcript lengths; weights: relative precision of the samples; lfc_threshold: test for a log2 fold
    change larger than this.
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    if is_pbx_input(counts):
        Y, pbx_obs, pbx_genes = load_pbx_matrix(counts)
        if gene_names is None:
            gene_names = pbx_genes
        if metadata is None:
            meta = _drop_unused_categories(pbx_obs)
        else:
            if len(metadata) != Y.shape[0]:
                raise ValueError(f'metadata has {len(metadata)} rows, expected {Y.shape[0]} to match .pbx samples.')
            meta = _drop_unused_categories(metadata)
    elif isinstance(counts, pd.DataFrame):
        if gene_names is None:
            gene_names = [str(g) for g in counts.columns]
        if metadata.index.has_duplicates:
            dups = pd.Index(metadata.index[metadata.index.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"metadata.index contains duplicate sample IDs: {dups}.")
        if counts.index.has_duplicates:
            dups = counts.index[counts.index.duplicated()].unique().tolist()[:5]
            raise ValueError(f"counts.index contains duplicate sample IDs: {dups}.")
        sample_ids = list(counts.index)
        if not set(sample_ids).issubset(set(metadata.index)):
            if counts.shape[1] == len(metadata) and set(counts.columns).issubset(set(metadata.index)):
                raise ValueError(
                    f"counts appears to be oriented as genes x samples ({counts.shape[0]} x {counts.shape[1]}) "
                    f"while metadata has {len(metadata)} samples; pass counts.T to supply samples x genes."
                )
            missing = sorted(set(sample_ids) - set(metadata.index))[:5]
            raise ValueError(f"counts sample index does not match metadata.index (e.g. missing {missing}).")
        meta = _drop_unused_categories(metadata.loc[sample_ids])
        Y = counts.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        Y = canonicalize_sparse_checked(counts)
        meta = _drop_unused_categories(metadata)
        gene_names = [f"G{g}" for g in range(Y.shape[1])] if gene_names is None else [str(g) for g in gene_names]
    if Y.shape[0] != len(meta):
        hint = (
            f" counts appears to be oriented as genes x samples ({Y.shape[0]} x {Y.shape[1]}); pass counts.T to supply samples x genes."
            if Y.shape[1] == len(meta)
            else ""
        )
        raise ValueError(f"counts has {Y.shape[0]} samples but metadata has {len(meta)} rows.{hint}")
    Y = linear_scale(Y, native=b != "numpy", single_cells=False)
    gene_names = _deduplicate_names(gene_names)
    D, G = Y.shape
    off = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)
    block_id = _block_of(meta, block)
    design = snap_block_constant_metadata(meta, block_id, exclude_cols={block} if block is not None else None, formula=formula)
    X0, X1, coef_cols, _ = build_design_and_contrast(design, formula, contrast)

    st = compute_strata_sufficient_stats(Y, np.arange(D), np.zeros(D, dtype=np.int64), K=1, D=D, backend=b)
    r = _test(st, [0], X0, X1, block_id, off, wt, lfc_threshold, None, b)
    gamma = np.zeros(D)
    if r["nodes"] and len(r["nodes"][0]["log_size"]) == D:
        gamma = r["nodes"][0]["log_size"] - np.log(np.maximum(st["L"][0], 1e-300))
        gamma -= gamma.mean()
    ab = _abundance_summary(st, [0], gamma=gamma)
    return IsoclineResult(
        table=_table(gene_names, r, abundance=ab),
        diagnostics={
            "mode": "bulk", "block_mode": r["block_mode"], "backend": b, "q": int(r["q"]), "n_samples": D, "n_genes": G, "n_genes_tested": int(np.sum(r["gene"]["tested"])),
            "contrast_cols": coef_cols, "gamma": gamma, "effect_prior": r["nodes"][0]["effect_prior"] if r["nodes"] else None,
            "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
        },
    )


def _pack_state_buffers(stats):
    """Use integer *storage* only where it saves more than a decoded plane.

    All arithmetic still uses double. A fractional value anywhere vetoes the
    cast; packing depends only on representability and storage, never on a fit.
    The extra bound guarantees that even the largest cross-plane count sum
    stays an exact integer when accumulated as float64.
    """
    for name in ("C",):
        a = stats[name]
        if a.size == 0 or a.shape[0] == 1:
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


# ---------------------------------------------------------------------------
# Cell states
# ---------------------------------------------------------------------------
class _ScaledColumns:
    """Row slices of a matrix on disk with every column multiplied by a weight."""
    def __init__(self, base, weights):
        self._base, self._w = base, weights
        self.shape, self.ndim, self.dtype = base.shape, 2, np.dtype(np.float32)

    def __getitem__(self, idx):
        b = self._base[idx]
        if sp.issparse(b):
            return b.tocsr().multiply(self._w[None, :]).tocsr()
        return np.asarray(b, dtype=np.float32) * self._w[None, :]


def _cell_totals(Y, chunk_size):
    """Total count of every cell; the input is checked on the way."""
    if isinstance(Y, RowWindows) and Y.lengths is not None:
        return Y.lengths.copy()
    scan = csr_scan_cpp(Y) if sp.issparse(Y) and Y.format == "csr" and Y.nnz else None
    if scan is not None:
        total, (finite, lowest, *_) = scan
        if not finite:
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if lowest < -1e-9:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        return total
    total = np.empty(Y.shape[0])
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size if sp.issparse(Y) else min(chunk_size, 4096)):
        values = blk.data if sp.issparse(blk) else np.asarray(blk)
        if values.size and not np.all(np.isfinite(values)):
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if values.size and float(values.min()) < -1e-9:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        total[s:e] = np.asarray(blk.astype(np.float64).sum(axis=1)).ravel()
    return total


def _rare_genes_first(Y, chunk_size):
    """0/1 detections weighted by the log of the inverse share of cells that show the gene, and the weighted total of every cell."""
    N, G = Y.shape
    if sp.issparse(Y) or isinstance(Y, np.ndarray):
        Y = Y.tocsr() if sp.issparse(Y) else sp.csr_matrix(Y, dtype=np.float32)
        w = np.log1p(N / np.maximum(np.asarray(Y.sum(axis=0)).ravel().astype(np.float64), 1.0)).astype(np.float32)
        Y = scale_csr_columns(Y, w)
        return Y, np.asarray(Y.sum(axis=1)).ravel().astype(np.float64)
    seen = np.zeros(G)
    for _, _, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        seen += np.asarray((blk != 0).sum(axis=0)).ravel()
    w = np.log1p(N / np.maximum(seen, 1.0)).astype(np.float32)
    total = np.zeros(N)
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        total[s:e] = np.asarray(blk @ w.astype(np.float64)).ravel()
    return _ScaledColumns(Y, w), total


def _automatic_states(Y, donor_idx, D, X, block_id, total, binary, chunk_size, native=True):
    """States of cells, found without looking at the arms: correlations between genes within donors give a chart, splits that many donors share give the
    states. Patients, not their samples, vote when all samples of a patient have the same design."""
    if Y.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), 1, {"state_geometry_rank": 0, "state_geometry_resolved": True}
    if binary:
        Y, total = _rare_genes_first(Y, chunk_size)
    chart, info = pooled_hollow_chart(Y, donor_idx, D, chunk_size=chunk_size)
    voter = donor_idx
    if block_id is not None:
        _, first, inv = np.unique(block_id, return_index=True, return_inverse=True)
        if np.array_equal(X, X[first[inv.ravel()]]):
            voter = block_id[donor_idx]
    states, K = find_states(Y, chart, total, voter, axes=info.get("V_sc"), chunk_size=chunk_size, native=native)
    return states, K, {"state_geometry_rank": int(info["rank"]), "state_geometry_resolved": True}


def _donors_per_level(X1, here):
    """Donors of a state at every level of the tested factor (None for a continuous covariate)."""
    level, inv = np.unique(np.round(X1, 8), axis=0, return_inverse=True)
    if not 2 <= len(level) <= max(2, len(X1) // 2):
        return None
    return np.bincount(inv.ravel()[here], minlength=len(level)).tolist()


# ---------------------------------------------------------------------------
# Single cells
# ---------------------------------------------------------------------------
def _extract_factor_columns(factors, extra=None) -> set[str]:
    """Extract referenced column names from Patsy EvalFactor ASTs without matching literal level strings or helper names."""
    cols: set[str] = set()
    if extra is not None:
        cols.add(extra)
    for f in factors:
        code = getattr(f, "code", None) or str(f.name())
        try:
            tree = ast.parse(code, mode="eval")
        except SyntaxError:
            cols.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(f.name())))
            continue
        call_funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Q":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    cols.add(node.args[0].value)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and id(node) not in call_funcs:
                cols.add(node.id)
    return cols


class _BackedColumnView:
    """Streaming column-subsetting view over backed AnnData/HDF5 matrices (CSRDataset/CSCDataset/h5py.Dataset)."""

    def __init__(self, base, col_idx: np.ndarray):
        self._base = base
        self._idx = np.asarray(col_idx, dtype=np.int64)
        self.shape = (int(base.shape[0]), int(self._idx.size))
        self.dtype = getattr(base, "dtype", np.float32)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            rows, cols = item
            sub = self._base[rows]
            sub = sub[:, self._idx].tocsr() if sp.issparse(sub) else np.asarray(sub)[:, self._idx]
            return sub[:, cols]
        sub = self._base[item]
        return sub[:, self._idx].tocsr() if sp.issparse(sub) else np.asarray(sub)[:, self._idx]


def _resolve_adata_layer(adata, layer: str | None):
    """Resolve `layer` (including `layer='raw'` -> `adata.raw.X` aligned to `adata.var_names`) with actionable negative-X hints."""
    if layer is None:
        return adata.X, [str(g) for g in adata.var_names]
    layers = getattr(adata, "layers", None)
    if layers is not None and layer in layers:
        return layers[layer], [str(g) for g in adata.var_names]
    if layer == "raw":
        raw = getattr(adata, "raw", None)
        if raw is None:
            raise KeyError("layer='raw' requested, but adata.raw is None and 'raw' is not in adata.layers.")
        raw_X = raw.X
        raw_vars = [str(g) for g in raw.var_names]
        cur_vars = [str(g) for g in adata.var_names]
        if raw_vars == cur_vars:
            return raw_X, cur_vars
        pos = {g: i for i, g in enumerate(raw_vars)}
        if all(g in pos for g in cur_vars):
            idx = np.array([pos[g] for g in cur_vars], dtype=np.int64)
            if sp.issparse(raw_X):
                return raw_X[:, idx].tocsr(), cur_vars
            if isinstance(raw_X, np.ndarray):
                return raw_X[:, idx], cur_vars
            return _BackedColumnView(raw_X, idx), cur_vars
        return raw_X, raw_vars
    raise KeyError(f"Layer {layer!r} not found in adata.layers (available: {list(layers.keys()) if layers is not None else []}).")


def _negative_x_hint(adata, layer: str | None) -> str:
    if layer is not None:
        return ""
    hints = []
    layers = getattr(adata, "layers", None)
    if layers is not None and "counts" in layers:
        hints.append("layer='counts'")
    if getattr(adata, "raw", None) is not None:
        hints.append("layer='raw'")
    if hints:
        return f" Found raw-count candidate(s) in adata ({', '.join(hints)}); pass {' or '.join(hints)}."
    return ""

def _donors(adata, donor_key, formula, contrast, donor_metadata, block, offset, weights):
    """Donor of every cell, and the design over donors (in the order of their names, or of `donor_metadata`)."""
    obs = adata.obs
    if donor_key not in obs.columns:
        raise ValueError(f"donor_key {donor_key!r} not found in adata.obs.")
    if int((obs.columns == donor_key).sum()) > 1:
        raise ValueError(f"donor_key column {donor_key!r} is duplicated in adata.obs; deduplicate column names first.")
    if obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} contains missing (NaN) values.")
    codes, names = pd.factorize(obs[donor_key], sort=False)
    names = [str(u) for u in names]
    exclude = {donor_key} | ({block} if block is not None else set())
    if donor_metadata is None:
        order = np.argsort(names)
        place = np.empty(len(order), dtype=np.int64)
        place[order] = np.arange(len(order))
        donor_idx, D = place[codes].astype(np.int64), len(names)
        first = _first_occurrence_positions(donor_idx, D)
        meta = obs.iloc[first].copy()
        meta.index = [names[i] for i in order]
    else:
        ids = donor_metadata.index.astype(str)
        if ids.has_duplicates:
            dups = pd.Index(ids[ids.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"donor_metadata.index contains duplicate donor IDs: {dups}.")
        missing = sorted(set(names) - set(ids))[:5]
        if missing:
            raise ValueError(f"Donors in adata.obs[{donor_key!r}] missing from donor_metadata.index: {missing}.")
        present = np.isin(np.asarray(ids), names)
        kept = [d for d, keep in zip(ids, present) if keep]
        place = {d: i for i, d in enumerate(kept)}
        donor_idx, D = np.array([place[u] for u in names], dtype=np.int64)[codes], len(kept)
        meta = _drop_unused_categories(donor_metadata.iloc[np.flatnonzero(present)])
        meta.index = kept
        offset = _subset_optional_dg_matrix(offset, present, kept, len(ids), adata.n_vars)
        weights = _subset_optional_dg_matrix(weights, present, kept, len(ids), adata.n_vars)
    block_id = _block_of(meta, block)
    design = snap_block_constant_metadata(meta, block_id, exclude_cols=exclude, formula=formula)
    X0, X1, coef_cols, factors = build_design_and_contrast(design, formula, contrast)
    if donor_metadata is None:  # what the design uses has to be a property of the donor
        used = _extract_factor_columns(factors, extra=block)
        for j in np.flatnonzero(~obs.columns.duplicated()):
            col = obs.columns[j]
            if col == donor_key or col not in used:
                continue
            c = pd.factorize(obs.iloc[:, j], use_na_sentinel=True)[0]
            bad = c != c[first][donor_idx]
            if np.any(bad):
                raise ValueError(
                    f"Design covariate {col!r} varies within donor_key={donor_key!r} (e.g. donors {[meta.index[i] for i in np.unique(donor_idx[bad])[:3]]}). "
                    "For paired/repeated-measures within-donor designs, pass a sample-level donor_key (e.g. `sample_id`) and `block='patient'`."
                )
    return donor_idx, D, X0, X1, coef_cols, block_id, offset, weights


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
    chunk_size: int = 100_000,
    backend: str = "auto",
    compute_stratum_shrink: bool | None = None,
    n_threads: int | None = None,
    temp_dir: str | os.PathLike | None = None,
) -> IsoclineResult:
    if compute_stratum_shrink is not None:
        warnings.warn(
            "compute_stratum_shrink is deprecated in isocline 1.0.0 (stratum empirical-Bayes shrinkage is always computed) and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
    with force_numpy_backend(str(backend).lower() == "numpy"), scoped_threads(n_threads), scanned_once():
        res = _de_impl(adata, donor_key, formula, contrast, basis=basis, strata_key=strata_key, layer=layer, donor_metadata=donor_metadata, block=block, offset=offset, weights=weights, lfc_threshold=lfc_threshold, chunk_size=chunk_size, backend=backend, temp_dir=temp_dir)
        res._backend = str(backend).lower()
        return res


def _de_impl(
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
    chunk_size: int = 100_000,
    backend: str = "auto",
    temp_dir: str | os.PathLike | None = None,
) -> IsoclineResult:
    """Differential expression between donors from single cells, with no settings to tune.

    Cells are grouped into states, each state is compared between donors, and the evidence of a gene is summed over states. States come from
    `strata_key` (a column of cell types), from an embedding (`basis="X_pca"`), or, by default, from the data: `basis="auto"` splits cells where the
    distribution within many donors has a valley, without looking at the arms. A population that shifts as a whole stays one state. `basis=None` adds up
    all cells of a donor. A state counts if its donors allow the comparison; with automatic states also when any one donor is left out.

    Counts, 0/1 detections, logs of any base and normalised values are recognised from the matrix (`layer` or `adata.X`, in memory or on disk).
    donor_key: the sample a cell comes from; block: the patient a sample comes from, when patients gave several samples (see `bulk`);
    donor_metadata: covariates by donor, if they are not columns of `adata.obs`.
    """
    b = resolve_backend(backend)
    if is_pbx_input(adata):
        adata = load_pbx_as_anndata(adata)
    raw_mat, resolved_genes = _resolve_adata_layer(adata, layer)
    if b != "numpy":
        whole = in_memory(raw_mat, chunk_size)
        raw_mat = raw_mat if whole is None else whole
        del whole
    raw_mat = canonicalize_sparse_checked(raw_mat)
    if sp.issparse(raw_mat) and not sp.isspmatrix_csr(raw_mat):  # by rows once, not anew in every pass; a CSR array is the same data under another name
        raw_mat = sp.csr_matrix(raw_mat)
    store, again = row_windows(raw_mat, chunk_size, native=b != "numpy", temp_dir=temp_dir), None
    del raw_mat
    try:
        try:
            Y = linear_scale(store, native=b != "numpy", single_cells=adata.obs[donor_key].duplicated().any() if donor_key in adata.obs.columns else True)
            if b != "numpy":
                Y = again = read_once(Y, chunk_size, temp_dir)
            if not isinstance(store, RowWindows):
                store = None
            return _de(adata, Y, donor_key, formula, contrast, basis, strata_key, donor_metadata, block, offset, weights, lfc_threshold, chunk_size, b, resolved_genes=resolved_genes)
        except ValueError as exc:
            if "negative" in str(exc).lower():
                hint = _negative_x_hint(adata, layer)
                if hint:
                    raise ValueError(f"{exc}{hint}") from exc
            raise
    finally:
        for copy in (store, again):
            if isinstance(copy, RowWindows):
                copy.close()  # the copy of a matrix on disk in row order


def _de(adata, Y, donor_key, formula, contrast, basis, strata_key, donor_metadata, block, offset, weights, lfc_threshold, chunk_size, b, resolved_genes=None):
    t0 = time.perf_counter()
    N, G = Y.shape
    gene_names = _deduplicate_names(resolved_genes if resolved_genes is not None else [str(g) for g in adata.var_names])
    donor_idx, D, X0, X1, coef_cols, block_id, offset, weights = _donors(adata, donor_key, formula, contrast, donor_metadata, block, offset, weights)
    off = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)
    binary = _is_strictly_binary_matrix(Y)

    # states of cells; -1: a cell without counts
    keep, graph, info, auto = slice(None), None, {}, False
    if strata_key is not None:
        if strata_key not in adata.obs.columns:
            raise ValueError(f"strata_key {strata_key!r} not found in adata.obs.")
        codes, names = pd.factorize(adata.obs[strata_key], sort=False)
        if np.any(codes < 0):
            raise ValueError(f"strata_key {strata_key!r} contains missing (NaN) values.")
        names = [str(u) for u in names]
        order = np.argsort(names)
        place = np.empty(len(order), dtype=np.int64)
        place[order] = np.arange(len(order))
        strata, K, names, mode, basis_used = place[codes], len(order), [names[i] for i in order], "discrete_strata", f"strata:{strata_key}"
    elif N == D or basis is None:
        strata, K, names, mode, basis_used = np.zeros(N, dtype=np.int64), 1, ["all"], "bulk_unified" if N == D else "global_pseudobulk", None
    elif basis in ("auto", "within_donor_pca"):
        auto, mode, basis_used = True, "state_geometry_auto", "within_donor_pca"
        total = _cell_totals(Y, chunk_size)
        full = total > 0.0
        info["n_zero_total_cells_dropped"] = int(np.sum(~full))
        if not full.all():
            warnings.warn(
                f"Dropped {np.sum(~full)} zero-total (all-zero) cells ({100.0 * np.mean(~full):.2f}%) before arm-blind state partitioning.", UserWarning, stacklevel=3)
            keep = np.flatnonzero(full)
            Y, donor_idx, total = Y[keep], donor_idx[keep], total[keep]
        strata, K, found = _automatic_states(Y, donor_idx, D, np.column_stack([X0, X1]), block_id, total, binary, chunk_size, native=(b != 'numpy'))
        info.update(found)
        names = [f"state_{k}" for k in range(K)]
    elif basis in adata.obsm:
        Z = np.asarray(adata.obsm[basis], dtype=np.float64)
        if not np.all(np.isfinite(Z)):
            raise ValueError(f"Embedding adata.obsm[{basis!r}] contains NaN or Inf values.")
        mode, basis_used = "continuous_manifold", f"obsm:{basis}"
        if Z.shape[1] == 0:
            strata, K = np.zeros(N, dtype=np.int64), 1
        else:
            mf = build_pure_graph_manifold(Z, donor_idx, D, np.column_stack([X0, X1]), p0=X0.shape[1])
            strata, K, graph = mf["strata"], mf["K_strata"], mf["K_coarse_full"]
        names = [f"stratum_{k}" for k in range(K)]
    else:
        raise KeyError(
            f"Requested basis {basis!r} not found in adata.obsm (available: {list(adata.obsm.keys())}). "
            "Pass basis='auto', an embedding, or basis=None for all cells of a donor together."
        )

    def add_up():
        st = _statistics(Y, donor_idx, strata, K, D, b, chunk_size, auto)
        if auto and K > 1:
            strays(st, strata, donor_idx, native=(b != 'numpy'))
        if not isinstance(st["C"], _StatePlanes):
            _pack_state_buffers(st)
        return st

    st = add_up()
    here = np.asarray(st["L"]) > 0.0
    usable = np.array([K == 1 or _ev.testable(X0[h], X1[h], None if block_id is None else block_id[h], replicated=auto) for h in here])
    n_cells = np.asarray(st["count"]).sum(axis=1)
    left_out = [
        {"stratum": names[k], "n_cells": int(n_cells[k]), "n_active_donors": int(here[k].sum()), "donors_per_level": _donors_per_level(X1, here[k])}
        for k in np.flatnonzero(~usable) if n_cells[k] > 0
    ]
    info.update(
        n_strata_total=int(K), n_strata_da_only=len(left_out), n_strata_unsupported=len(left_out), unsupported_strata_summary=left_out,
        unsupported_cell_frac=float(sum(u["n_cells"] for u in left_out)) / max(float(n_cells.sum()), 1.0),
    )
    if left_out and auto:
        listed = ", ".join(f"{u['stratum']} ({u['n_cells']} cells, donors_per_level={u['donors_per_level']})" for u in left_out[:5])
        warnings.warn(
            f"Excluded {len(left_out)} design-unsupported state(s) covering {100.0 * info['unsupported_cell_frac']:.1f}% of cells [{listed}]. "
            "Pass strata_key= (or an explicit basis=) if these represent the same cell type undergoing a strong shift.", UserWarning, stacklevel=3)
    fallback = None
    if not usable.any():
        warnings.warn(f"None of the {K} states has donors enough for the comparison; all cells of a donor are added up instead.", UserWarning, stacklevel=3)
        fallback, strata, K, names, graph, usable = "no_design_supported_strata", np.zeros(len(strata), dtype=np.int64), 1, ["all"], None, np.array([True])
        st = add_up()
    states = [int(k) for k in np.flatnonzero(usable)]

    cells = (strata, donor_idx, st["ell"]) if binary and N > D else None
    r = _test(st, states, X0, X1, block_id, off, wt, lfc_threshold, cells, b)
    r["nodes"].clear()  # the tables of every state: nothing below reads them
    _ev.release_scratch(_ev._lib(b))
    spread = _spread(st, states, X0, X1, block_id, wt, r["gene"]["tested"], binary, b)
    per_state = {}
    if mode not in ("bulk_unified", "global_pseudobulk"):
        t = _state_tables(r, states, K, names, gene_names)
        code = strata
        if not isinstance(keep, slice):
            code = np.full(N, -1, dtype=np.int64)
            code[keep] = strata
        per_state = dict(
            stratum_log2fc=t["log2fc"], stratum_log2fc_shrunk=t["shrunk"], stratum_se=t["se"], stratum_pval=t["pval"], stratum_padj=t["padj"], stratum_lfsr=t["lfsr"],
            _obs_names=adata.obs_names, _strata=code, _K_coarse=graph, _valid_strata=usable,
        )
    ab = _abundance_summary(st, states, Y=Y)
    return IsoclineResult(
        table=_table(gene_names, r, spread, abundance=ab),
        diagnostics={
            "mode": mode, "inference_mode": mode if fallback is None else "whole_cohort_fallback_no_supported_strata", "fallback_reason": fallback,
            "block_mode": r["block_mode"], "basis_used": basis_used, "backend": b, "q": int(r["q"]), "n_cells": int(Y.shape[0]), "n_donors": D,
            "n_donors_used_global": int(np.sum(np.asarray(st["L"])[states].sum(axis=0) > 0.0)), "n_genes": G, "n_genes_tested": int(np.sum(r["gene"]["tested"])),
            "contrast_cols": coef_cols, "n_strata_identifiable": len(r["used"]), **info, "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
        },
        **per_state,
    )
