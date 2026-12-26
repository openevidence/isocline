"""Hardware backends for Isocline v0.2.0: prebuilt/cached C++17+OpenMP, optional CUDA, and chunked NumPy."""
from __future__ import annotations
import ctypes
import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
import warnings
import numpy as np
import scipy.special as special

_CPP_LIB = None
_CPP_TRIED = False
_NP_NB_TABLE = None


def _find_cxx_compilers() -> list[str]:
    cands = []
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        cands.append(env_cxx)
    for name in ("g++", "clang++", "c++"):
        p = shutil.which(name)
        if p and p not in cands:
            cands.append(p)
    return cands


def _cache_dir() -> str:
    base = os.environ.get("ISOCLINE_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME")
    if base:
        d = os.path.join(base, "isocline")
    else:
        home = os.path.expanduser("~")
        if home and os.path.isdir(home) and os.access(home, os.W_OK):
            d = os.path.join(home, ".cache", "isocline")
        else:
            d = os.path.join(tempfile.gettempdir(), "isocline_cache")
    os.makedirs(d, exist_ok=True)
    return d


class _PqlTile(ctypes.Structure):
    """Native PqlTile layout. Every array is aligned and kept alive in _pql_score."""
    _fields_ = [(name, ctypes.c_int64) for name in ("D", "G", "B", "p", "paired")] + [
        (name, ctypes.c_void_p) for name in (
            "group", "counts", "kappa", "phi", "precision", "sigma", "design",
            "u", "mu", "w", "root", "r", "score", "info", "raw", "block_x", "xw", "leverage",
        )
    ]


class _RowPage(ctypes.Structure):
    """ABI shared with RowPage in the native sparse kernels."""

    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("indices", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("stride", ctypes.c_int64),
    ]


def _arguments(fn, buffers):
    """Match trailing array arguments to their registered native pointer types."""
    expected = fn.argtypes[-len(buffers):]
    for a, t in zip(buffers, expected):
        if a is None or isinstance(a, ctypes.Array):
            yield a
            continue
        if not a.flags.c_contiguous or not a.flags.aligned:
            raise ValueError('expected contiguous, aligned native arrays')
        if t is not ctypes.c_void_p and t._type_ is not ctypes.c_char:
            if a.dtype != np.dtype(t._type_):
                raise TypeError(f'expected {np.dtype(t._type_)} array, got {a.dtype}')
        yield a.ctypes.data_as(t)


def _configure_c_abi(lib):
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_vp = ctypes.c_void_p

    lib.solve_firth_qlf_c.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_u8p,
    ]
    lib.solve_block_firth_qlf_c.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_u8p,
    ]
    lib.expected_deviance_moments_c.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.expected_deviance_moments_serial_c.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.expected_deviance_moments_serial_c.restype = None
    lib.pairwise_shifts_c.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_i32p, c_dp, c_dp,
    ]
    lib.csr_matvec_c.argtypes = [
        ctypes.c_int64, c_i64p, c_i32p, c_dp, c_dp, c_dp,
    ]
    c_f32p = ctypes.POINTER(ctypes.c_float)
    for fn_name, idx_p, dt_p in (
        ("csr_donor_moments_f32_i32_c", c_i32p, c_f32p),
        ("csr_donor_moments_f64_i32_c", c_i32p, c_dp),
        ("csr_donor_moments_f32_i64_c", c_i64p, c_f32p),
        ("csr_donor_moments_f64_i64_c", c_i64p, c_dp),
    ):
        getattr(lib, fn_name).argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_i64p, idx_p, dt_p,
            c_i32p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
    for fn_name, idx_p, dt_p in (
        ("csr_scaled_ata_f32_i32_c", c_i32p, c_f32p),
        ("csr_scaled_ata_f64_i32_c", c_i32p, c_dp),
        ("csr_scaled_ata_f32_i64_c", c_i64p, c_f32p),
        ("csr_scaled_ata_f64_i64_c", c_i64p, c_dp),
    ):
        getattr(lib, fn_name).argtypes = [
            ctypes.c_int64, ctypes.c_int64, c_i64p, idx_p, dt_p, c_dp, c_dp, c_dp, c_dp,
        ]
    for fn_name, idx_p, dt_p in (
        ("csr_scaled_proj_dense_f32_i32_c", c_i32p, c_f32p),
        ("csr_scaled_proj_dense_f64_i32_c", c_i32p, c_dp),
        ("csr_scaled_proj_dense_f32_i64_c", c_i64p, c_f32p),
        ("csr_scaled_proj_dense_f64_i64_c", c_i64p, c_dp),
    ):
        getattr(lib, fn_name).argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_i64p, idx_p, dt_p,
            c_dp, c_dp, c_dp, c_dp,
        ]
    lib.proposals_search_batch_c.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_dp, c_dp, c_i64p, ctypes.c_double, ctypes.c_int64, c_dp, c_i64p, c_i64p, c_u8p,
    ]
    lib.accumulate_csr_chunk_c.argtypes = [
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int,
        c_vp, c_vp, c_i64p, c_i32p, c_i32p,
        c_dp, c_dp, c_dp, c_dp, c_i64p, c_dp,
        c_i64p, c_i64p, c_i64p, c_i64p,
    ]
    lib.accumulate_psi_chunk_c.argtypes = [
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int,
        c_vp, c_vp, c_i64p, c_i32p, c_i32p, c_dp,
        c_dp, c_dp, c_dp, c_i64p, c_dp, c_i64p, c_dp, c_dp,
    ]
    for fn_name, idx_p, dt_p in (
        ("csr_scaled_ata_block_f32_i32_c", c_i32p, c_f32p),
        ("csr_scaled_ata_block_f64_i32_c", c_i32p, c_dp),
        ("csr_scaled_ata_block_f32_i64_c", c_i64p, c_f32p),
        ("csr_scaled_ata_block_f64_i64_c", c_i64p, c_dp),
    ):
        getattr(lib, fn_name).argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_i64p, idx_p, dt_p,
            c_dp, c_dp, c_dp, c_dp,
        ]
    for fn_name, idx_p, dt_p in (
        ("csr_shot_var_batch_f32_i32_c", c_i32p, c_f32p),
        ("csr_shot_var_batch_f64_i32_c", c_i32p, c_dp),
        ("csr_shot_var_batch_f32_i64_c", c_i64p, c_f32p),
        ("csr_shot_var_batch_f64_i64_c", c_i64p, c_dp),
    ):
        getattr(lib, fn_name).argtypes = [
            ctypes.c_int64, ctypes.c_int64, c_i64p, idx_p, dt_p,
            c_i64p, c_dp, c_dp, c_dp,
        ]
    lib.csr_forensic_amp_stats_c.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        c_vp, c_vp, c_i64p, c_i32p,
        c_dp, c_i64p, c_i64p, c_i64p, c_dp, c_dp, c_dp,
    ]
    lib.radix_argsort_f64_c.argtypes = [ctypes.c_int64, c_dp, c_i64p]
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    if hasattr(lib, "cut_1d_em_c"):
        lib.cut_1d_em_c.argtypes = [ctypes.c_int64, c_dp, c_dp, ctypes.c_int64, ctypes.c_int]
        lib.cut_1d_em_c.restype = ctypes.c_int64
    if hasattr(lib, "pair1d_eb_qda_vote_c"):
        lib.pair1d_eb_qda_vote_c.argtypes = [
            ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp,
            c_i32p, c_i32p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
            c_i8p, c_i64p,
        ]
        lib.pair1d_eb_qda_vote_c.restype = None
    for _fn_ls, _dt_ls, _it_ls in (
        ("csr_weighted_leaf_sum_f32_i32_c", c_f32p, c_i32p),
        ("csr_weighted_leaf_sum_f32_i64_c", c_f32p, c_i64p),
        ("csr_weighted_leaf_sum_f64_i32_c", c_dp, c_i32p),
        ("csr_weighted_leaf_sum_f64_i64_c", c_dp, c_i64p),
    ):
        if hasattr(lib, _fn_ls):
            getattr(lib, _fn_ls).argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                _dt_ls, _it_ls, c_i64p, c_i32p, c_dp, c_dp,
            ]
            getattr(lib, _fn_ls).restype = None
    for _fn_dt, _dt_dt, _it_dt in (
        ("csr_accum_disp_tile_f32_i32_c", c_f32p, c_i32p),
        ("csr_accum_disp_tile_f32_i64_c", c_f32p, c_i64p),
        ("csr_accum_disp_tile_f64_i32_c", c_dp, c_i32p),
        ("csr_accum_disp_tile_f64_i64_c", c_dp, c_i64p),
    ):
        if hasattr(lib, _fn_dt):
            getattr(lib, _fn_dt).argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
                _dt_dt, _it_dt, c_i64p, c_i32p, c_i32p, c_dp, c_u8p, c_dp, c_dp,
            ]
            getattr(lib, _fn_dt).restype = None
    if hasattr(lib, 'pql_workers_c') and hasattr(lib, 'pql_worker_init_c'):
        lib.pql_workers_c.argtypes = []
        lib.pql_workers_c.restype = ctypes.c_int
        lib.pql_worker_init_c.argtypes = []
        lib.pql_worker_init_c.restype = None
    if hasattr(lib, "pql_size_c"):
        lib.pql_size_c.argtypes = []
        lib.pql_size_c.restype = ctypes.c_int64
        for name, args in (
            ("predict", [c_dp, ctypes.c_int]), ("moments", [ctypes.c_int]),
            ("whiten", []), ("response", [ctypes.c_int]), ("finish", []),
        ):
            fn = getattr(lib, f"pql_{name}_c")
            fn.argtypes = [ctypes.POINTER(_PqlTile), *args]
            fn.restype = None
    if hasattr(lib, 'umi_rows_c'):
        lib.umi_rows_c.argtypes = [
            ctypes.c_int64, c_i64p, c_dp, c_dp, c_dp, c_dp, c_f32p,
            *([ctypes.c_double] * 5),
        ]
        lib.umi_rows_c.restype = None
    if hasattr(lib, 'iso_window_project'):
        i64 = ctypes.c_int64
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        c_buf = ctypes.POINTER(ctypes.c_char)
        page = ctypes.POINTER(_RowPage)
        for name, args in (
            ('iso_window_project', [i64, i64, page, c_i64p, c_dp, c_dp]),
            ('iso_window_append', [i64, i64, c_i64p, c_i32p, c_buf, c_i64p, c_i32p, c_buf]),
            ('iso_window_moments', [i64] * 4 + [page, c_i32p] + [c_dp] * 6),
            ('iso_reduce_counts', [i64] * 7 + [
                page, c_i64p, c_i64p, c_dp, c_dp, c_u8p, c_u32p, c_dp, c_dp,
                c_dp, c_i64p, c_i64p, c_dp,
            ]),
            ('iso_level_contraction', [i64, i64, page, c_i32p, c_dp, c_dp]),
            ('iso_leaf_signal', [i64] * 5 + [page, c_i64p, c_i64p, c_dp, c_dp]),
            ('iso_line_gram', [i64] * 5 + [page, c_i64p] + [c_dp] * 4),
        ):
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = None
        lib.isocline_stars.argtypes = [i64] * 8 + [
            c_i64p, c_vp, c_vp, c_dp, c_dp, c_dp, c_dp, c_dp,
            c_i32p, c_i32p, c_dp, c_i8p, c_i64p,
        ]
        lib.isocline_stars.restype = i64
    return lib


def _load_cpp_lib():
    global _CPP_LIB, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_LIB
    _CPP_TRIED = True

    here = os.path.dirname(os.path.abspath(__file__))

    # 1. Prefer prebuilt native wheel extension (_native*.so / .pyd / .dylib) if shipped
    for pat in ("_native*.so", "_native*.pyd", "_native*.dylib"):
        matches = sorted(glob.glob(os.path.join(here, pat)))
        for mp in matches:
            try:
                _CPP_LIB = _configure_c_abi(ctypes.CDLL(mp))
                return _CPP_LIB
            except OSError:
                pass

    # 2. On-demand cached C++17+OpenMP compile from bundled _core_cpp.cpp
    cpp_path = os.path.join(here, "_core_cpp.cpp")
    if not os.path.exists(cpp_path):
        warnings.warn(
            "Isocline native C++17 library not found; falling back to pure NumPy backend (slower).",
            RuntimeWarning,
            stacklevel=3,
        )
        return None

    with open(cpp_path, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    compilers = _find_cxx_compilers()
    cache = _cache_dir()
    so_path = None
    last_err = None

    for cxx in compilers:
        cxx_tag = hashlib.sha256(cxx.encode("utf-8")).hexdigest()[:8]
        cand_so = os.path.join(cache, f"libisocline_v031_{src_hash}_{cxx_tag}.so")
        if os.path.exists(cand_so):
            so_path = cand_so
            break
        tmp_so = f"{cand_so}.{os.getpid()}.tmp"
        compiled = False
        cxx_dir = os.path.dirname(os.path.realpath(cxx))
        sib_lib = os.path.abspath(os.path.join(cxx_dir, "..", "lib"))
        rpath_flags = [f"-Wl,-rpath,{sib_lib}", f"-L{sib_lib}"] if os.path.isdir(sib_lib) else []
        for omp_flags in (["-fopenmp"], []):
            cmd = [cxx, "-O3", "-std=c++17", *omp_flags, "-shared", "-fPIC", cpp_path, "-o", tmp_so, *rpath_flags]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                os.replace(tmp_so, cand_so)
                so_path = cand_so
                compiled = True
                if not omp_flags:
                    warnings.warn(
                        f"Compiled Isocline C++17 engine with {os.path.basename(cxx)} without OpenMP (single-threaded).",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                break
            except Exception as exc:
                last_err = exc
                if os.path.exists(tmp_so):
                    try:
                        os.remove(tmp_so)
                    except OSError:
                        pass
        if compiled:
            break

    if so_path and os.path.exists(so_path):
        try:
            _CPP_LIB = _configure_c_abi(ctypes.CDLL(so_path))
            return _CPP_LIB
        except OSError as exc:
            last_err = exc

    warnings.warn(
        f"Isocline could not load/compile its C++17 engine ({last_err}); falling back to pure NumPy backend.",
        RuntimeWarning,
        stacklevel=3,
    )
    _CPP_LIB = None
    return None


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_backend(backend: str = "auto") -> str:
    b = backend.lower()
    if b == "auto":
        return "cpp" if _load_cpp_lib() is not None else "numpy"
    if b == "cpp":
        if _load_cpp_lib() is None:
            raise RuntimeError("C++17/OpenMP backend requested but could not compile/load native engine.")
        return "cpp"
    if b == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA backend requested but PyTorch with CUDA is not available.")
        return "cuda"
    if b == "numpy":
        return "numpy"
    raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpp', 'cuda', or 'numpy'.")


def _orthonormalize_design(X: np.ndarray, X0: np.ndarray):
    """Exact block-QR orthonormalization X = Q @ R (X0 = Q0 @ R0) for condition number 1.0."""
    D, p = X.shape
    p0 = X0.shape[1]
    X1 = X[:, p0:]
    s = np.sqrt(float(D))
    if p0 > 0:
        Q0, R0 = np.linalg.qr(X0, mode="reduced")
        M01 = Q0.T @ X1
        X1_orth = X1 - Q0 @ M01
        M01_2 = Q0.T @ X1_orth
        X1_orth = X1_orth - Q0 @ M01_2
        M01 = M01 + M01_2
        Q1, R1 = np.linalg.qr(X1_orth, mode="reduced")
        sgn1 = np.where(np.diag(R1) < 0.0, -1.0, 1.0)
        Q1 = Q1 * sgn1[None, :]
        R1 = R1 * sgn1[:, None]
        Q = np.hstack([Q0, Q1]) * s
        Q0_s = Q[:, :p0]
        R = np.zeros((p, p), dtype=np.float64)
        R[:p0, :p0] = R0 / s
        R[:p0, p0:] = M01 / s
        R[p0:, p0:] = R1 / s
    else:
        Q1, R1 = np.linalg.qr(X1, mode="reduced")
        Q = Q1 * s
        Q0_s = np.empty((D, 0), dtype=np.float64)
        R = R1 / s
    return Q, Q0_s, R


def _backtransform_cov(R_inv: np.ndarray, cov_gpp: np.ndarray) -> np.ndarray:
    """Exact O(G * p^3) two-GEMM covariance back-transform R_inv @ Cov_g @ R_inv.T (replaces O(G * p^4) einsum!)."""
    # cov_gpp has shape (G, p, p); R_inv has shape (p, p)
    return (R_inv @ cov_gpp) @ R_inv.T


def _nb_quasi_deviance_np(C, mu, kappa, phi):
    mu_s = np.maximum(mu, 1e-12)
    k_s = np.maximum(kappa, 1e-12)
    p_s = np.maximum(phi, 1e-8)
    r = k_s / p_s
    t1 = np.where(C > 0, C * np.log(np.maximum(C, 1e-300) / mu_s), 0.0)
    t2 = (C + r) * np.log((C + r) / (mu_s + r))
    return np.maximum(0.0, 2.0 * (t1 - t2) / k_s)


def solve_firth_qlf(
    C, L, k, phi, X, X0,
    max_iter: int = 25,
    offset_dg: np.ndarray | None = None,
    weights_dg: np.ndarray | None = None,
    backend: str = "auto",
):
    """Dispatch Full-p Heinze-Schemper Firth QLF IRLS with block-QR scaling and optional offset/weights."""
    b = resolve_backend(backend)
    D, G = C.shape
    p = X.shape[1]
    p0 = X0.shape[1]
    Xs, X0s, R_mat = _orthonormalize_design(X, X0)

    if b == "cpp":
        lib = _load_cpp_lib()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        Cc = np.ascontiguousarray(C, dtype=np.float64)
        Lc = np.ascontiguousarray(L, dtype=np.float64)
        kc = np.ascontiguousarray(k, dtype=np.float64)
        phic = np.ascontiguousarray(phi, dtype=np.float64)
        Xc = np.ascontiguousarray(Xs, dtype=np.float64)
        X0c = np.ascontiguousarray(X0s, dtype=np.float64)
        off_c = np.ascontiguousarray(offset_dg, dtype=np.float64) if offset_dg is not None else None
        wt_c = np.ascontiguousarray(weights_dg, dtype=np.float64) if weights_dg is not None else None

        beta_o = np.empty((p, G), dtype=np.float64)
        mu_o = np.empty((D, G), dtype=np.float64)
        w_o = np.empty((D, G), dtype=np.float64)
        h_o = np.empty((D, G), dtype=np.float64)
        finv_o = np.empty((G, p, p), dtype=np.float64)
        dev_o = np.empty((D, G), dtype=np.float64)
        dd_o = np.empty(G, dtype=np.float64)
        conv_o = np.empty(G, dtype=np.uint8)

        lib.solve_firth_qlf_c(
            D, G, p, p0, max_iter,
            Cc.ctypes.data_as(c_dp), Lc.ctypes.data_as(c_dp), kc.ctypes.data_as(c_dp),
            phic.ctypes.data_as(c_dp), Xc.ctypes.data_as(c_dp), X0c.ctypes.data_as(c_dp),
            off_c.ctypes.data_as(c_dp) if off_c is not None else None,
            wt_c.ctypes.data_as(c_dp) if wt_c is not None else None,
            beta_o.ctypes.data_as(c_dp), mu_o.ctypes.data_as(c_dp), w_o.ctypes.data_as(c_dp),
            h_o.ctypes.data_as(c_dp), finv_o.ctypes.data_as(c_dp), dev_o.ctypes.data_as(c_dp),
            dd_o.ctypes.data_as(c_dp), conv_o.ctypes.data_as(c_u8p),
        )
        res = {
            "beta": beta_o, "mu": mu_o, "w": w_o, "h": h_o,
            "Finv": finv_o, "dev": dev_o, "delta_D": dd_o, "converged": conv_o.astype(bool),
        }
    elif b == "cuda":
        res = _solve_firth_qlf_cuda(C, L, k, phi, Xs, X0s, max_iter, offset_dg, weights_dg)
    else:
        res = _solve_firth_qlf_numpy(C, L, k, phi, Xs, X0s, max_iter, offset_dg, weights_dg)

    R_inv = np.linalg.solve(R_mat, np.eye(p, dtype=np.float64))
    res["beta"] = R_inv @ res["beta"]
    res["Finv"] = _backtransform_cov(R_inv, res["Finv"])
    return res


def _solve_firth_qlf_numpy(C, L, k, phi, X, X0, max_iter: int = 25, offset_dg=None, weights_dg=None):
    D, G = C.shape
    p = X.shape[1]
    log_L = np.log(np.maximum(L, 1e-12))[:, None]
    off = 0.0 if offset_dg is None else np.asarray(offset_dg, dtype=np.float64)
    ow = 1.0 if weights_dg is None else np.maximum(np.asarray(weights_dg, dtype=np.float64), 0.0)
    y0 = np.log((C + 0.5 * k[:, None]) / np.maximum(L, 1e-12)[:, None]) - off

    def _irls(X_fit):
        pf = X_fit.shape[1]
        beta = np.linalg.lstsq(X_fit, y0, rcond=None)[0]
        conv = np.zeros(G, dtype=bool)
        for _ in range(max_iter):
            eta = np.clip(log_L + off + X_fit @ beta, -25.0, 25.0)
            mu = np.exp(eta)
            denom = np.maximum(k[:, None] + phi * mu, 1e-12)
            w = ow * (mu / denom)
            F_full = np.einsum("di,dj,dg->gij", X, X, w, optimize=True)
            tr_f = np.maximum(1e-12 * np.trace(F_full, axis1=1, axis2=2) / p, 1e-15)
            F_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
            F_inv = np.linalg.inv(F_full)
            h_full = np.clip(w * np.einsum("di,gij,dj->dg", X, F_inv, X, optimize=True), 0.0, 0.999)
            score_d = ow * ((C - mu) / denom) + 0.5 * h_full * (k[:, None] / denom)
            if pf == p:
                F_fit_inv = F_inv
            else:
                F_fit = np.einsum("di,dj,dg->gij", X_fit, X_fit, w, optimize=True)
                tr_0 = np.maximum(1e-12 * np.trace(F_fit, axis1=1, axis2=2) / pf, 1e-15)
                F_fit[:, np.arange(pf), np.arange(pf)] += tr_0[:, None]
                F_fit_inv = np.linalg.inv(F_fit)
            grad = X_fit.T @ score_d
            step = np.einsum("gij,jg->ig", F_fit_inv, grad, optimize=True)
            ms = np.max(np.abs(step), axis=0, keepdims=True)
            damp = np.where(ms > 2.0, 2.0 / np.maximum(ms, 1e-12), 1.0)
            upd = step * damp
            beta = beta + upd
            conv = np.max(np.abs(upd), axis=0) < 1e-10
            if bool(np.all(conv)):
                break
        eta = np.clip(log_L + off + X_fit @ beta, -25.0, 25.0)
        mu = np.exp(eta)
        denom = np.maximum(k[:, None] + phi * mu, 1e-12)
        w = ow * (mu / denom)
        F_full = np.einsum("di,dj,dg->gij", X, X, w, optimize=True)
        tr_f = np.maximum(1e-12 * np.trace(F_full, axis1=1, axis2=2) / p, 1e-15)
        F_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
        _, logdet = np.linalg.slogdet(F_full)
        F_inv = np.linalg.inv(F_full)
        h_full = np.clip(w * np.einsum("di,gij,dj->dg", X, F_inv, X, optimize=True), 0.0, 0.999)
        dev = ow * _nb_quasi_deviance_np(C, mu, k[:, None], phi)
        Dstar = np.sum(dev, axis=0) - logdet
        return beta, mu, w, h_full, F_inv, dev, Dstar, conv

    beta_f, mu_f, w_f, h_f, finv_f, dev_f, Dstar_f, cf = _irls(X)
    _, _, _, _, _, _, Dstar_0, c0 = _irls(X0)
    return {
        "beta": beta_f, "mu": mu_f, "w": w_f, "h": h_f,
        "Finv": finv_f, "dev": dev_f, "delta_D": np.maximum(0.0, Dstar_0 - Dstar_f),
        "converged": cf & c0,
    }


def _solve_firth_qlf_cuda(C, L, k, phi, X, X0, max_iter: int = 25, offset_dg=None, weights_dg=None):
    import torch
    dev = torch.device("cuda")
    D, G = C.shape
    p = X.shape[1]
    p0 = X0.shape[1]

    Xt = torch.as_tensor(X, dtype=torch.float64, device=dev)
    X0t = torch.as_tensor(X0, dtype=torch.float64, device=dev)
    Lt = torch.as_tensor(np.maximum(L, 1e-12), dtype=torch.float64, device=dev)
    kt = torch.as_tensor(k, dtype=torch.float64, device=dev)
    log_Lt = torch.log(Lt).unsqueeze(1)
    pinv_X = torch.linalg.pinv(Xt)
    pinv_X0 = torch.linalg.pinv(X0t)
    eye_p = torch.eye(p, dtype=torch.float64, device=dev).unsqueeze(0)
    eye_p0 = torch.eye(p0, dtype=torch.float64, device=dev).unsqueeze(0)

    blk = 4096
    beta_o = np.empty((p, G), dtype=np.float64)
    mu_o = np.empty((D, G), dtype=np.float64)
    w_o = np.empty((D, G), dtype=np.float64)
    h_o = np.empty((D, G), dtype=np.float64)
    finv_o = np.empty((G, p, p), dtype=np.float64)
    dev_o = np.empty((D, G), dtype=np.float64)
    dd_o = np.empty(G, dtype=np.float64)
    conv_o = np.empty(G, dtype=bool)

    def _dev_t(Ct, mut, kt_col, phit):
        mu_s = torch.clamp(mut, min=1e-12)
        k_s = torch.clamp(kt_col, min=1e-12)
        p_s = torch.clamp(phit, min=1e-8)
        r = k_s / p_s
        t1 = torch.where(Ct > 0, Ct * torch.log(torch.clamp(Ct, min=1e-300) / mu_s), torch.zeros_like(Ct))
        t2 = (Ct + r) * torch.log((Ct + r) / (mu_s + r))
        return torch.clamp(2.0 * (t1 - t2) / k_s, min=0.0)

    def _irls_t(Ct, phit, offt, owt, X_fit, pinv_fit, eye_fit):
        pf = X_fit.shape[1]
        y0 = torch.log((Ct + 0.5 * kt.unsqueeze(1)) / Lt.unsqueeze(1)) - offt
        beta = pinv_fit @ y0
        conv = torch.zeros(Ct.shape[1], dtype=torch.bool, device=dev)
        for _ in range(max_iter):
            eta = torch.clamp(log_Lt + offt + X_fit @ beta, -25.0, 25.0)
            mu = torch.exp(eta)
            denom = torch.clamp(kt.unsqueeze(1) + phit * mu, min=1e-12)
            w = owt * (mu / denom)
            F_full = torch.einsum("di,dj,dg->gij", Xt, Xt, w)
            tr_f = torch.clamp(1e-12 * torch.diagonal(F_full, dim1=1, dim2=2).sum(dim=1) / p, min=1e-15)
            F_full = F_full + tr_f[:, None, None] * eye_p
            F_inv = torch.linalg.inv(F_full)
            h_full = torch.clamp(w * torch.einsum("di,gij,dj->dg", Xt, F_inv, Xt), 0.0, 0.999)
            score_d = owt * ((Ct - mu) / denom) + 0.5 * h_full * (kt.unsqueeze(1) / denom)
            if pf == p:
                F_fit_inv = F_inv
            else:
                F_fit = torch.einsum("di,dj,dg->gij", X_fit, X_fit, w)
                tr_0 = torch.clamp(1e-12 * torch.diagonal(F_fit, dim1=1, dim2=2).sum(dim=1) / pf, min=1e-15)
                F_fit = F_fit + tr_0[:, None, None] * eye_fit
                F_fit_inv = torch.linalg.inv(F_fit)
            grad = X_fit.T @ score_d
            step = torch.einsum("gij,jg->ig", F_fit_inv, grad)
            ms = torch.max(torch.abs(step), dim=0, keepdim=True).values
            damp = torch.where(ms > 2.0, 2.0 / torch.clamp(ms, min=1e-12), torch.ones_like(ms))
            upd = step * damp
            beta = beta + upd
            conv = torch.max(torch.abs(upd), dim=0).values < 1e-10
            if bool(torch.all(conv).item()):
                break
        eta = torch.clamp(log_Lt + offt + X_fit @ beta, -25.0, 25.0)
        mu = torch.exp(eta)
        denom = torch.clamp(kt.unsqueeze(1) + phit * mu, min=1e-12)
        w = owt * (mu / denom)
        F_full = torch.einsum("di,dj,dg->gij", Xt, Xt, w)
        tr_f = torch.clamp(1e-12 * torch.diagonal(F_full, dim1=1, dim2=2).sum(dim=1) / p, min=1e-15)
        F_full = F_full + tr_f[:, None, None] * eye_p
        _, logdet = torch.linalg.slogdet(F_full)
        F_inv = torch.linalg.inv(F_full)
        h_full = torch.clamp(w * torch.einsum("di,gij,dj->dg", Xt, F_inv, Xt), 0.0, 0.999)
        dv = owt * _dev_t(Ct, mu, kt.unsqueeze(1), phit)
        Dstar = torch.sum(dv, dim=0) - logdet
        return beta, mu, w, h_full, F_inv, dv, Dstar, conv

    with torch.no_grad():
        for s in range(0, G, blk):
            e = min(G, s + blk)
            Ct = torch.as_tensor(C[:, s:e], dtype=torch.float64, device=dev)
            phit = torch.as_tensor(phi[:, s:e], dtype=torch.float64, device=dev)
            offt = torch.as_tensor(offset_dg[:, s:e], dtype=torch.float64, device=dev) if offset_dg is not None else torch.zeros_like(Ct)
            owt = torch.clamp(torch.as_tensor(weights_dg[:, s:e], dtype=torch.float64, device=dev), min=0.0) if weights_dg is not None else torch.ones_like(Ct)
            bf, muf, wf, hf, finvf, dvf, dsf, cf = _irls_t(Ct, phit, offt, owt, Xt, pinv_X, eye_p)
            _, _, _, _, _, _, ds0, c0 = _irls_t(Ct, phit, offt, owt, X0t, pinv_X0, eye_p0)
            beta_o[:, s:e] = bf.cpu().numpy()
            mu_o[:, s:e] = muf.cpu().numpy()
            w_o[:, s:e] = wf.cpu().numpy()
            h_o[:, s:e] = hf.cpu().numpy()
            finv_o[s:e] = finvf.cpu().numpy()
            dev_o[:, s:e] = dvf.cpu().numpy()
            dd_o[s:e] = torch.clamp(ds0 - dsf, min=0.0).cpu().numpy()
            conv_o[s:e] = (cf & c0).cpu().numpy()

    return {"beta": beta_o, "mu": mu_o, "w": w_o, "h": h_o, "Finv": finv_o, "dev": dev_o, "delta_D": dd_o, "converged": conv_o}


def solve_block_firth_qlf(
    C, L, k, phi, X, X0, block_id: np.ndarray,
    max_iter: int = 60,
    offset_dg: np.ndarray | None = None,
    weights_dg: np.ndarray | None = None,
    backend: str = "auto",
):
    """Exact O(G * D * p^2) Generalized Block-Schur Firth QLF for arbitrary block sizes m_b >= 1."""
    plan = _block_firth_design(X, X0, block_id)
    return _fit_block_genes(C, L, k, phi, plan, max_iter, offset_dg, weights_dg, backend)


def _block_firth_design(X, X0, block_id):
    """Prepare the orthogonal basis once for every gene in a blocked fit."""
    bid = np.ascontiguousarray(block_id, dtype=np.int32)
    B = int(np.max(bid)) + 1
    # Keep the row order inside each block, including the reduction order of
    # NumPy's column means. A mask scan per block would cost O(D * B).
    order = np.argsort(bid, kind="stable")
    start = 0
    X_bc = X.copy()
    for end in np.cumsum(np.bincount(bid, minlength=B)):
        if end > start:
            rows = order[start:end]
            X_bc[rows] -= X_bc[rows].mean(axis=0, keepdims=True)
            start = end
    Xs, X0s, R_mat = _orthonormalize_design(X_bc, X_bc[:, :X0.shape[1]])
    R_inv = np.linalg.solve(R_mat, np.eye(X.shape[1], dtype=np.float64))
    return Xs, X0s, bid, B, R_inv


def _fit_block_genes(C, L, k, phi, plan, max_iter, offset_dg, weights_dg, backend):
    """Fit a gene slab using the same row layout as its prepared design."""
    b = resolve_backend(backend)
    D, G = C.shape
    Xs, X0s, bid, B, R_inv = plan
    p, p0 = Xs.shape[1], X0s.shape[1]
    if D != len(Xs) or bid.shape != (D,):
        raise ValueError("Blocked observations do not match the prepared design.")

    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        Cc = np.ascontiguousarray(C, dtype=np.float64)
        Lc = np.ascontiguousarray(L, dtype=np.float64)
        kc = np.ascontiguousarray(k, dtype=np.float64)
        phic = np.ascontiguousarray(phi, dtype=np.float64)
        Xc = np.ascontiguousarray(Xs, dtype=np.float64)
        X0c = np.ascontiguousarray(X0s, dtype=np.float64) if p0 > 0 else None
        off_c = np.ascontiguousarray(offset_dg, dtype=np.float64) if offset_dg is not None else None
        wt_c = np.ascontiguousarray(weights_dg, dtype=np.float64) if weights_dg is not None else None

        beta_o = np.empty((p, G), dtype=np.float64)
        mu_o = np.empty((D, G), dtype=np.float64)
        w_o = np.empty((D, G), dtype=np.float64)
        h_o = np.empty((D, G), dtype=np.float64)
        sinv_o = np.empty((G, p, p), dtype=np.float64)
        dev_o = np.empty((D, G), dtype=np.float64)
        dd_o = np.empty(G, dtype=np.float64)
        conv_o = np.empty(G, dtype=np.uint8)

        lib.solve_block_firth_qlf_c(
            D, G, B, p, p0, max_iter,
            bid.ctypes.data_as(c_i32p),
            Cc.ctypes.data_as(c_dp), Lc.ctypes.data_as(c_dp), kc.ctypes.data_as(c_dp),
            phic.ctypes.data_as(c_dp), Xc.ctypes.data_as(c_dp),
            X0c.ctypes.data_as(c_dp) if X0c is not None else None,
            off_c.ctypes.data_as(c_dp) if off_c is not None else None,
            wt_c.ctypes.data_as(c_dp) if wt_c is not None else None,
            beta_o.ctypes.data_as(c_dp), mu_o.ctypes.data_as(c_dp), w_o.ctypes.data_as(c_dp),
            h_o.ctypes.data_as(c_dp), sinv_o.ctypes.data_as(c_dp), dev_o.ctypes.data_as(c_dp),
            dd_o.ctypes.data_as(c_dp), conv_o.ctypes.data_as(c_u8p),
        )
        res = {
            "beta": beta_o, "mu": mu_o, "w": w_o, "h": h_o,
            "Finv": sinv_o, "dev": dev_o, "delta_D": dd_o, "converged": conv_o.astype(bool),
        }
    else:
        res = _solve_block_firth_qlf_numpy(C, L, k, phi, Xs, X0s, bid, B, max_iter, offset_dg, weights_dg)

    res["beta"] = R_inv @ res["beta"]
    res["Finv"] = _backtransform_cov(R_inv, res["Finv"])
    return res


def _solve_block_firth_qlf_numpy(C, L, k, phi, X, X0, bid, B, max_iter=60, offset_dg=None, weights_dg=None):
    D, G = C.shape
    p = X.shape[1]
    log_L = np.log(np.maximum(L, 1e-12))[:, None]
    off = 0.0 if offset_dg is None else np.asarray(offset_dg, dtype=np.float64)
    ow = np.ones((D, G), dtype=np.float64) if weights_dg is None else np.maximum(np.asarray(weights_dg, dtype=np.float64), 0.0)
    y0 = np.log((C + 0.5 * k[:, None]) / np.maximum(L, 1e-12)[:, None]) - off
    B_ind = np.zeros((B, D), dtype=np.float64)
    B_ind[bid, np.arange(D)] = 1.0
    b_cnt = np.maximum(B_ind.sum(axis=1, keepdims=True), 1.0)

    blk_csum = B_ind @ np.where(ow > 0.0, C, 0.0)
    blk_act = (blk_csum > 0.0)
    blk_act_f = blk_act.astype(np.float64)
    row_act = blk_act[bid]
    row_act_f = row_act.astype(np.float64)
    gene_act = np.any(blk_act, axis=0)

    def _run(Xf):
        pf = Xf.shape[1]
        alpha = np.where(blk_act, (B_ind @ y0) / b_cnt, 0.0)
        if pf > 0:
            xbm = (B_ind @ Xf) / b_cnt
            Xf_bc = Xf - xbm[bid]
            yc = (y0 - alpha[bid]) * row_act_f
            XtX_g = np.einsum("dg,di,dj->gij", row_act_f, Xf_bc, Xf_bc, optimize=True)
            tr_x = np.maximum(1e-12 * np.trace(XtX_g, axis1=1, axis2=2) / pf, 1e-15)
            XtX_g[:, np.arange(pf), np.arange(pf)] += tr_x[:, None]
            rhs_g = np.einsum("di,dg->gi", Xf_bc, yc, optimize=True)
            beta = np.clip(np.linalg.solve(XtX_g, rhs_g[:, :, None])[:, :, 0].T, -10.0, 10.0)
            beta = np.where(gene_act[None, :], beta, 0.0)
        else:
            beta = np.empty((0, G))
        conv = ~gene_act
        for _ in range(max_iter):
            xb = (Xf @ beta) if pf > 0 else 0.0
            eta = np.clip(log_L + off + alpha[bid] + xb, -25.0, 25.0)
            mu = np.where(row_act, np.exp(eta), 0.0)
            denom = np.maximum(k[:, None] + phi * mu, 1e-12)
            w = np.where(row_act, ow * (mu / denom), 0.0)
            A_b = np.maximum(B_ind @ w, 1e-15)
            xbar = np.einsum("bd,dg,di->bgi", B_ind, w, X, optimize=True) / A_b[:, :, None]
            xt = X[:, None, :] - xbar[bid]
            S_full = np.einsum("dg,dgi,dgj->gij", w, xt, xt, optimize=True)
            tr_f = np.maximum(1e-12 * np.trace(S_full, axis1=1, axis2=2) / p, 1e-15)
            S_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
            S_inv = np.linalg.inv(S_full)
            qf = np.einsum("dgi,gij,dgj->dg", xt, S_inv, xt, optimize=True)
            h_full = np.where(row_act, np.clip(w / A_b[bid] + w * qf, 0.0, 0.999), 0.0)
            sc = np.where(row_act, ow * ((C - mu) / denom) + 0.5 * h_full * (k[:, None] / denom), 0.0)
            sum_sc = B_ind @ sc
            if pf > 0:
                if pf == p:
                    xt_f, Sfit_inv = xt, S_inv
                else:
                    xbar_f = np.einsum("bd,dg,di->bgi", B_ind, w, Xf, optimize=True) / A_b[:, :, None]
                    xt_f = Xf[:, None, :] - xbar_f[bid]
                    S_n = np.einsum("dg,dgi,dgj->gij", w, xt_f, xt_f, optimize=True)
                    tr_0 = np.maximum(1e-12 * np.trace(S_n, axis1=1, axis2=2) / pf, 1e-15)
                    S_n[:, np.arange(pf), np.arange(pf)] += tr_0[:, None]
                    Sfit_inv = np.linalg.inv(S_n)
                grad_b = np.einsum("dgi,dg->ig", xt_f, sc, optimize=True)
                step_b = np.einsum("gij,jg->ig", Sfit_inv, grad_b, optimize=True)
                sum_wxb = B_ind @ (w * (Xf @ step_b))
                max_s = np.max(np.abs(step_b), axis=0, keepdims=True)
            else:
                step_b = np.empty((0, G))
                sum_wxb = 0.0
                max_s = np.zeros((1, G))
            step_a = np.where(blk_act, (sum_sc - sum_wxb) / A_b, 0.0)
            max_a = np.max(np.abs(step_a), axis=0, keepdims=True)
            mtot = np.maximum(max_s, max_a)
            damp = np.where(mtot > 2.0, 2.0 / np.maximum(mtot, 1e-12), 1.0)
            if pf > 0:
                beta = np.where(gene_act[None, :], beta + step_b * damp, 0.0)
            alpha = np.where(blk_act, alpha + step_a * damp, 0.0)
            conv = (~gene_act) | ((max_s[0] * damp[0] < 1e-8) & (max_a[0] * damp[0] < 1e-7))
            if bool(np.all(conv)):
                break
        xb = (Xf @ beta) if pf > 0 else 0.0
        eta = np.clip(log_L + off + alpha[bid] + xb, -25.0, 25.0)
        mu = np.where(row_act, np.exp(eta), 0.0)
        denom = np.maximum(k[:, None] + phi * mu, 1e-12)
        w = np.where(row_act, ow * (mu / denom), 0.0)
        A_b = np.maximum(B_ind @ w, 1e-15)
        xbar = np.einsum("bd,dg,di->bgi", B_ind, w, X, optimize=True) / A_b[:, :, None]
        xt = X[:, None, :] - xbar[bid]
        S_full = np.einsum("dg,dgi,dgj->gij", w, xt, xt, optimize=True)
        tr_f = np.maximum(1e-12 * np.trace(S_full, axis1=1, axis2=2) / p, 1e-15)
        S_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
        _, ld_S = np.linalg.slogdet(S_full)
        S_inv = np.linalg.inv(S_full)
        S_inv = np.where(gene_act[:, None, None], S_inv, 0.0)
        qf = np.einsum("dgi,gij,dgj->dg", xt, S_inv, xt, optimize=True)
        h_full = np.where(row_act, np.clip(w / A_b[bid] + w * qf, 0.0, 0.999), 0.0)
        dev = np.where(row_act, ow * _nb_quasi_deviance_np(C, np.maximum(mu, 1e-12), k[:, None], phi), 0.0)
        sum_logA = np.sum(blk_act_f * np.log(A_b), axis=0)
        Dstar = np.where(gene_act, np.sum(dev, axis=0) - (sum_logA + ld_S), 0.0)
        return beta, mu, w, h_full, S_inv, dev, Dstar, conv

    bf, muf, wf, hf, sinvf, devf, dsf, cf = _run(X)
    _, _, _, _, _, _, ds0, c0 = _run(X0)
    return {
        "beta": bf, "mu": muf, "w": wf, "h": hf, "Finv": sinvf,
        "dev": devf, "delta_D": np.where(gene_act, np.maximum(0.0, ds0 - dsf), 0.0), "converged": cf & c0,
    }


def solve_paired_firth_qlf(Cn, Cp, Ln, Lp, kn, kp, phin, phip, X, X0, max_iter: int = 60, backend: str = "auto"):
    """Exact Block-Schur Paired 2-Pole Firth QLF (delegates cleanly to generalized solve_block_firth_qlf!)."""
    Db, G = Cn.shape
    p = X.shape[1]
    p0 = X0.shape[1]
    C_2 = np.vstack([Cn, Cp])
    L_2 = np.concatenate([Ln, Lp])
    k_2 = np.concatenate([kn, kp])
    phi_2 = np.vstack([phin, phip])
    # Pole indicator: neg pole has X_row = 0, pos pole has X_row = X[d] -> identical to 2-pole model!
    X_2 = np.vstack([-0.5 * X, 0.5 * X])
    X0_2 = np.vstack([-0.5 * X0, 0.5 * X0])
    bid = np.concatenate([np.arange(Db, dtype=np.int32), np.arange(Db, dtype=np.int32)])
    res = solve_block_firth_qlf(C_2, L_2, k_2, phi_2, X_2, X0_2, bid, max_iter=max_iter, backend=backend)
    wn = res["w"][:Db]
    wp = res["w"][Db:]
    w_pair = (wn * wp) / np.maximum(wn + wp, 1e-15)
    return {
        "beta": res["beta"],
        "mu_n": res["mu"][:Db], "mu_p": res["mu"][Db:],
        "w_pair": w_pair,
        "h_n": res["h"][:Db], "h_p": res["h"][Db:],
        "Sinv": res["Finv"],
        "dev_n": res["dev"][:Db], "dev_p": res["dev"][Db:],
        "delta_D": res["delta_D"],
        "converged": res["converged"],
    }


def _build_np_nb_table():
    """Build exact 121 x 91 continuous NB deviance-moment table matching C++17 NbMomentsTable."""
    global _NP_NB_TABLE
    if _NP_NB_TABLE is not None:
        return _NP_NB_TABLE
    lm_grid = np.linspace(-6.0, 6.0, 121)
    lp_grid = np.linspace(-6.0, 3.0, 91)
    gl_x, gl_w = np.polynomial.legendre.leggauss(32)
    logE = np.empty((len(lm_grid), len(lp_grid)), dtype=np.float64)
    logV = np.empty((len(lm_grid), len(lp_grid)), dtype=np.float64)
    ks_atom = np.arange(33, dtype=np.float64)

    for i, lm in enumerate(lm_grid):
        mu = 10.0 ** lm
        for j, lp in enumerate(lp_grid):
            ph = 10.0 ** lp
            r = 1.0 / ph
            sd = np.sqrt(mu + ph * mu * mu)
            log_p = -np.log1p(mu / r)
            log_q = -np.log1p(r / mu)
            lg_r = float(special.gammaln(r))
            if sd <= 45.0:
                # Heavy-tailed NB (r < 2) decays like q^k with rate -log(q) ~ r/mu; 40/-log(q) covers < 1e-17 tail
                k_lo = max(0, int(np.floor(mu - 14.0 * sd)) - 5)
                if r < 2.0:
                    k_hi = max(1500, min(int(np.ceil(40.0 / max(-log_q, 1e-6))) + 50, 200000))
                else:
                    k_hi = int(np.ceil(mu + 14.0 * sd)) + 50
                ks = np.arange(k_lo, max(k_hi, k_lo + 2), dtype=np.float64)
                lpmf = special.gammaln(ks + r) - lg_r - special.gammaln(ks + 1.0) + r * log_p + ks * log_q
                pmf = np.exp(np.clip(lpmf, -700.0, 0.0))
                t1 = np.where(ks > 0, ks * np.log(np.maximum(ks, 1e-300) / mu), 0.0)
                t2 = (ks + r) * np.log((ks + r) / (mu + r))
                dv = np.maximum(0.0, 2.0 * (t1 - t2))
                mass = float(pmf.sum())
                e1 = float((pmf * dv).sum()) / max(mass, 1e-30)
                e2 = float((pmf * dv * dv).sum()) / max(mass, 1e-30)
            else:
                lpmf_a = special.gammaln(ks_atom + r) - lg_r - special.gammaln(ks_atom + 1.0) + r * log_p + ks_atom * log_q
                pmf_a = np.exp(np.clip(lpmf_a, -700.0, 0.0))
                t1_a = np.where(ks_atom > 0, ks_atom * np.log(np.maximum(ks_atom, 1e-300) / mu), 0.0)
                dv_a = np.maximum(0.0, 2.0 * (t1_a - (ks_atom + r) * np.log((ks_atom + r) / (mu + r))))
                e1 = float((pmf_a * dv_a).sum())
                e2 = float((pmf_a * dv_a * dv_a).sum())
                mass = float(pmf_a.sum())
                y0 = 32.5
                y_mid = max(y0 + 1.0, mu)
                y_left = max(y0, y_mid - 8.0 * sd)
                if y_left <= y0 + 1e-9:
                    la, lb = np.log(y0), np.log(y_mid)
                    u = 0.5 * (la + lb) + 0.5 * (lb - la) * gl_x
                    yA = np.exp(u)
                    wA = 0.5 * (lb - la) * gl_w * yA * np.exp(np.clip(special.gammaln(yA + r) - lg_r - special.gammaln(yA + 1.0) + r * log_p + yA * log_q, -700.0, 0.0))
                    dvA = np.maximum(0.0, 2.0 * (yA * np.log(yA / mu) - (yA + r) * np.log((yA + r) / (mu + r))))
                else:
                    la, lb = np.log(y0), np.log(y_left)
                    u = 0.5 * (la + lb) + 0.5 * (lb - la) * gl_x
                    yA1 = np.exp(u)
                    wA1 = 0.5 * (lb - la) * gl_w * yA1 * np.exp(np.clip(special.gammaln(yA1 + r) - lg_r - special.gammaln(yA1 + 1.0) + r * log_p + yA1 * log_q, -700.0, 0.0))
                    dvA1 = np.maximum(0.0, 2.0 * (yA1 * np.log(yA1 / mu) - (yA1 + r) * np.log((yA1 + r) / (mu + r))))
                    e1 += float((wA1 * dvA1).sum()); e2 += float((wA1 * dvA1 * dvA1).sum()); mass += float(wA1.sum())
                    yA = 0.5 * (y_left + y_mid) + 0.5 * (y_mid - y_left) * gl_x
                    wA = 0.5 * (y_mid - y_left) * gl_w * np.exp(np.clip(special.gammaln(yA + r) - lg_r - special.gammaln(yA + 1.0) + r * log_p + yA * log_q, -700.0, 0.0))
                    dvA = np.maximum(0.0, 2.0 * (yA * np.log(yA / mu) - (yA + r) * np.log((yA + r) / (mu + r))))
                tB = 0.5 + 0.5 * gl_x
                omt = 1.0 - tB
                yB = y_mid + sd * (tB / omt)
                wB = 0.5 * gl_w * sd / (omt * omt) * np.exp(np.clip(special.gammaln(yB + r) - lg_r - special.gammaln(yB + 1.0) + r * log_p + yB * log_q, -700.0, 0.0))
                dvB = np.maximum(0.0, 2.0 * (yB * np.log(yB / mu) - (yB + r) * np.log((yB + r) / (mu + r))))
                e1 += float((wA * dvA).sum() + (wB * dvB).sum())
                e2 += float((wA * dvA * dvA).sum() + (wB * dvB * dvB).sum())
                mass += float(wA.sum() + wB.sum())
                e1 /= max(mass, 1e-30)
                e2 /= max(mass, 1e-30)
            logE[i, j] = np.log(max(e1, 1e-12))
            logV[i, j] = np.log(max(e2 - e1 * e1, 1e-12))
    _NP_NB_TABLE = (lm_grid, lp_grid, logE, logV)
    return _NP_NB_TABLE


def _catmull_rom_np(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    return 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)


def expected_deviance_moments(mu, k, phi, backend: str = "auto", serial: bool = False):
    b = resolve_backend(backend)
    D, G = mu.shape
    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dp = ctypes.POINTER(ctypes.c_double)
        muc = np.ascontiguousarray(mu, dtype=np.float64)
        kc = np.ascontiguousarray(k, dtype=np.float64)
        phic = np.ascontiguousarray(phi, dtype=np.float64)
        e_o = np.empty((D, G), dtype=np.float64)
        v_o = np.empty((D, G), dtype=np.float64)
        fn = lib.expected_deviance_moments_serial_c if serial else lib.expected_deviance_moments_c
        fn(
            D, G, muc.ctypes.data_as(c_dp), kc.ctypes.data_as(c_dp), phic.ctypes.data_as(c_dp),
            e_o.ctypes.data_as(c_dp), v_o.ctypes.data_as(c_dp),
        )
        return e_o, v_o

    # Chunked exact 121 x 91 Catmull-Rom table lookup in NumPy (<5 MB RAM even at D=500, G=30,000; exact C++ parity!)
    lm_g, lp_g, logE, logV = _build_np_nb_table()
    nm, np_ = len(lm_g), len(lp_g)
    inv_dm = (nm - 1) / (lm_g[-1] - lm_g[0])
    inv_dp = (np_ - 1) / (lp_g[-1] - lp_g[0])
    e_d = np.empty((D, G), dtype=np.float64)
    v_d = np.empty((D, G), dtype=np.float64)
    k_col = np.maximum(k[:, None], 1e-12)
    blk = 2048
    for s in range(0, G, blk):
        e = min(G, s + blk)
        mu_e = np.maximum(mu[:, s:e] / k_col, 1e-12)
        phi_e = np.maximum(phi[:, s:e], 1e-10)
        fm = np.clip((np.log10(mu_e) - lm_g[0]) * inv_dm, 0.0, nm - 1.000001)
        fp = np.clip((np.log10(phi_e) - lp_g[0]) * inv_dp, 0.0, np_ - 1.000001)
        im = fm.astype(np.int64); ip = fp.astype(np.int64)
        tm = fm - im; tp = fp - ip
        i0 = np.maximum(im - 1, 0); i1 = im; i2 = im + 1; i3 = np.minimum(im + 2, nm - 1)
        j0 = np.maximum(ip - 1, 0); j1 = ip; j2 = ip + 1; j3 = np.minimum(ip + 2, np_ - 1)
        er = [_catmull_rom_np(logE[ii, j0], logE[ii, j1], logE[ii, j2], logE[ii, j3], tp) for ii in (i0, i1, i2, i3)]
        vr = [_catmull_rom_np(logV[ii, j0], logV[ii, j1], logV[ii, j2], logV[ii, j3], tp) for ii in (i0, i1, i2, i3)]
        e_d[:, s:e] = np.exp(_catmull_rom_np(er[0], er[1], er[2], er[3], tm))
        v_d[:, s:e] = np.exp(_catmull_rom_np(vr[0], vr[1], vr[2], vr[3], tm))
    return e_d, v_d


def pairwise_shifts(C, L, k, phi, pairs: np.ndarray, offset_dg: np.ndarray | None = None, backend: str = "auto"):
    b = resolve_backend(backend)
    D, G = C.shape
    P = len(pairs)
    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        Cc = np.ascontiguousarray(C, dtype=np.float64)
        Lc = np.ascontiguousarray(L, dtype=np.float64)
        kc = np.ascontiguousarray(k, dtype=np.float64)
        phic = np.ascontiguousarray(phi, dtype=np.float64)
        off_c = np.ascontiguousarray(offset_dg, dtype=np.float64) if offset_dg is not None else None
        pc = np.ascontiguousarray(pairs, dtype=np.int32)
        d_o = np.empty(P, dtype=np.float64)
        i_o = np.empty(P, dtype=np.float64)
        lib.pairwise_shifts_c(
            D, G, P, Cc.ctypes.data_as(c_dp), Lc.ctypes.data_as(c_dp),
            kc.ctypes.data_as(c_dp), phic.ctypes.data_as(c_dp),
            off_c.ctypes.data_as(c_dp) if off_c is not None else None,
            pc.ctypes.data_as(c_i32p),
            d_o.ctypes.data_as(c_dp), i_o.ctypes.data_as(c_dp),
        )
        return d_o, i_o

    slab_vars = np.array([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0], dtype=np.float64)
    d_o = np.zeros(P, dtype=np.float64)
    i_o = np.zeros(P, dtype=np.float64)
    for pi_idx in range(P):
        d1, d2 = int(pairs[pi_idx, 0]), int(pairs[pi_idx, 1])
        L1, L2 = float(L[d1]), float(L[d2])
        if L1 <= 0 or L2 <= 0:
            continue
        y1, y2 = C[d1], C[d2]
        S = y1 + y2
        act = S > 0
        if int(np.sum(act)) < 5:
            continue
        y1a, y2a, Sa = y1[act], y2[act], S[act]
        ph1 = np.maximum(phi[d1, act], 1e-6)
        ph2 = np.maximum(phi[d2, act], 1e-6)
        odiff = (offset_dg[d1, act] - offset_dg[d2, act]) if offset_dg is not None else None
        both = (y1a > 0) & (y2a > 0)
        delta = 0.0
        if int(np.sum(both)) >= 10:
            x = np.sort(np.log((y1a[both] / L1) / (y2a[both] / L2)) - (odiff[both] if odiff is not None else 0.0))
            n = len(x)
            while n > 3:
                h = (n + 1) // 2
                j = int(np.argmin(x[h - 1:] - x[:n - h + 1]))
                x = x[j:j + h]
                n = len(x)
            delta = float(x[0]) if n == 1 else (0.5 * float(x[0] + x[1]) if n == 2 else (
                0.5 * float(x[0] + x[1]) if (x[1] - x[0]) < (x[2] - x[1]) else (
                    0.5 * float(x[1] + x[2]) if (x[2] - x[1]) < (x[1] - x[0]) else float(x[1])
                )
            ))
        log_Lr = np.log(L1 / L2)
        def _step(st):
            dl, p0, pp, pn, _ = st
            p_v = special.expit(np.clip(log_Lr + (odiff if odiff is not None else 0.0) + dl, -20.0, 20.0))
            q_v = 1.0 - p_v
            k1_s = max(float(k[d1]), 1e-12)
            k2_s = max(float(k[d2]), 1e-12)
            A = -(ph1 + ph2) * p_v * q_v
            B = (ph2 * y1a * q_v + ph1 * y2a * p_v) - (k2_s * p_v + k1_s * q_v)
            C0 = k2_s * y1a + k1_s * y2a
            disc = np.hypot(B, 2.0 * np.sqrt(np.maximum((-A) * C0, 0.0)))
            c_hat = np.where(
                (B >= 0.0) & ((-A) > 1e-30),
                (B + disc) / np.maximum(-2.0 * A, 1e-30),
                (2.0 * C0) / np.maximum(disc - B, 1e-30),
            )
            mu1 = np.maximum(p_v * c_hat, 1e-12)
            mu2 = np.maximum(q_v * c_hat, 1e-12)
            dev_pair = _nb_quasi_deviance_np(y1a, mu1, k1_s, ph1) + _nb_quasi_deviance_np(y2a, mu2, k2_s, ph2)
            resid = q_v * y1a - p_v * y2a
            z = np.where(resid >= 0.0, 1.0, -1.0) * np.sqrt(np.maximum(dev_pair, 0.0))
            f0 = np.exp(-0.5 * np.minimum(z * z, 700.0)) / np.sqrt(2.0 * np.pi)
            vt = 1.0 + slab_vars[None, :]
            sdt = np.sqrt(vt)
            sphi = np.sqrt(slab_vars[None, :] / vt)
            base = 2.0 * np.exp(-0.5 * np.minimum((z[:, None] ** 2) / vt, 700.0)) / (np.sqrt(2.0 * np.pi) * sdt)
            num0 = p0 * f0
            npv = base * special.ndtr(z[:, None] * sphi) * pp[None, :]
            nnv = base * special.ndtr(-z[:, None] * sphi) * pn[None, :]
            denom = np.maximum(num0 + npv.sum(axis=1) + nnv.sum(axis=1), 1e-300)
            r0 = num0 / denom
            p0_n = float(np.clip(r0.mean(), 0.05, 0.999))
            pp_n = np.maximum((npv / denom[:, None]).mean(axis=0), 1e-5)
            pn_n = np.maximum((nnv / denom[:, None]).mean(axis=0), 1e-5)
            tot_p = p0_n + pp_n.sum() + pn_n.sum()
            p0_n /= tot_p; pp_n /= tot_p; pn_n /= tot_p
            d1_v = np.maximum(k1_s + ph1 * mu1, 1e-12)
            d2_v = np.maximum(k2_s + ph2 * mu2, 1e-12)
            w1 = mu1 / d1_v
            w2 = mu2 / d2_v
            w_sum = np.maximum(w1 + w2, 1e-15)
            w_pair = (w1 * w2) / w_sum
            sc_delta = (w2 * ((y1a - mu1) / d1_v) - w1 * ((y2a - mu2) / d2_v)) / w_sum
            cv = float(np.sum(r0 * w_pair))
            gr = float(np.sum(r0 * sc_delta))
            stp = float(np.clip(gr / cv, -1.0, 1.0)) if cv > 1e-12 else 0.0
            return (dl + stp, p0_n, pp_n, pn_n, max(cv, 0.0))

        s0 = (delta, 0.65, np.full(8, 0.35 / 16.0), np.full(8, 0.35 / 16.0), 1.0)
        for _ in range(20):
            s1 = _step(s0)
            if abs(s1[0] - s0[0]) < 1e-10 and abs(s1[1] - s0[1]) < 1e-8:
                s0 = s1
                break
            s2 = _step(s1)
            if abs(s2[0] - s1[0]) < 1e-10 and abs(s2[1] - s1[1]) < 1e-8:
                s0 = s2
                break
            rd = s1[0] - s0[0]; vd = (s2[0] - s1[0]) - rd
            rp0 = s1[1] - s0[1]; vp0 = (s2[1] - s1[1]) - rp0
            rpp = s1[2] - s0[2]; vpp = (s2[2] - s1[2]) - rpp
            rpn = s1[3] - s0[3]; vpn = (s2[3] - s1[3]) - rpn
            rn2 = rd * rd + rp0 * rp0 + float(np.sum(rpp * rpp + rpn * rpn))
            vn2 = vd * vd + vp0 * vp0 + float(np.sum(vpp * vpp + vpn * vpn))
            if vn2 > 1e-24 and rn2 > 1e-24:
                al = -float(np.clip(np.sqrt(rn2 / vn2), 1.0, 10.0))
                da = s0[0] - 2.0 * al * rd + al * al * vd
                if abs(da - s2[0]) > 1.0:
                    s0 = s2; continue
                p0a = float(np.clip(s0[1] - 2.0 * al * rp0 + al * al * vp0, 0.05, 0.999))
                ppa = np.maximum(s0[2] - 2.0 * al * rpp + al * al * vpp, 1e-5)
                pna = np.maximum(s0[3] - 2.0 * al * rpn + al * al * vpn, 1e-5)
                tot = p0a + ppa.sum() + pna.sum()
                s_acc = (da, p0a / tot, ppa / tot, pna / tot, s2[4])
                s_nxt = _step(s_acc)
                if np.isfinite(s_nxt[0]) and abs(s_nxt[0] - s_acc[0]) <= abs(s2[0] - s1[0]) + 1e-12:
                    s0 = s_nxt
                else:
                    s0 = s2
            else:
                s0 = s2
        d_o[pi_idx] = s0[0]
        i_o[pi_idx] = s0[4]
    return d_o, i_o


def _dtype_code_data(arr: np.ndarray):
    dt = arr.dtype
    if dt == np.float64:
        return 0, np.ascontiguousarray(arr)
    if dt == np.float32:
        return 1, np.ascontiguousarray(arr)
    if dt == np.int32:
        return 2, np.ascontiguousarray(arr)
    if dt == np.int64:
        return 3, np.ascontiguousarray(arr)
    return 0, np.ascontiguousarray(arr, dtype=np.float64)


def _dtype_code_idx(arr: np.ndarray):
    dt = arr.dtype
    if dt == np.int32:
        return 0, np.ascontiguousarray(arr)
    if dt == np.int64:
        return 1, np.ascontiguousarray(arr)
    return 1, np.ascontiguousarray(arr, dtype=np.int64)


def accumulate_csr_chunk(
    Y_csr, donor_chunk: np.ndarray, stratum_chunk: np.ndarray,
    K: int, D: int, G: int,
    C_out: np.ndarray, L_out: np.ndarray, S2_out: np.ndarray, T3_out: np.ndarray, cnt_out: np.ndarray,
    backend: str = "auto",
):
    """Zero-copy chunked CSR Pass-1 accumulator (updates C, L, S2, T3, cnt in place; returns ell_chunk & forensic stats)."""
    b = resolve_backend(backend)
    n_c = Y_csr.shape[0]
    ell_c = np.empty(n_c, dtype=np.float64)
    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        td, data_c = _dtype_code_data(Y_csr.data)
        ti, idx_c = _dtype_code_idx(Y_csr.indices)
        ptr_c = np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
        d_c = np.ascontiguousarray(donor_chunk, dtype=np.int32)
        s_c = np.ascontiguousarray(stratum_chunk, dtype=np.int32)
        bad_nf = ctypes.c_int64(0)
        bad_neg = ctypes.c_int64(0)
        n_ni = ctypes.c_int64(0)
        n_chk = ctypes.c_int64(0)
        lib.accumulate_csr_chunk_c(
            n_c, K, D, G, td, ti,
            ctypes.c_void_p(data_c.ctypes.data), ctypes.c_void_p(idx_c.ctypes.data),
            ptr_c.ctypes.data_as(c_i64p), d_c.ctypes.data_as(c_i32p), s_c.ctypes.data_as(c_i32p),
            C_out.ctypes.data_as(c_dp), L_out.ctypes.data_as(c_dp),
            S2_out.ctypes.data_as(c_dp), T3_out.ctypes.data_as(c_dp),
            cnt_out.ctypes.data_as(c_i64p), ell_c.ctypes.data_as(c_dp),
            ctypes.byref(bad_nf), ctypes.byref(bad_neg), ctypes.byref(n_ni), ctypes.byref(n_chk),
        )
        return ell_c, int(bad_nf.value), int(bad_neg.value), int(n_ni.value), int(n_chk.value)

    import scipy.sparse as sp
    vals = Y_csr.data
    bad_nf = int(np.sum(~np.isfinite(vals)))
    bad_neg = int(np.sum(vals < -1e-9)) if bad_nf == 0 else 0
    sub = vals[::64]
    tol = 1e-4 if vals.dtype.itemsize <= 4 else 1e-5
    n_ni = int(np.sum(np.abs(sub - np.round(sub)) > tol * np.maximum(1.0, np.abs(sub))))
    n_chk = len(sub)
    if bad_nf > 0 or bad_neg > 0:
        return ell_c, bad_nf, bad_neg, n_ni, n_chk
    ell_c[:] = np.asarray(Y_csr.sum(axis=1)).ravel().astype(np.float64)
    bucket = stratum_chunk.astype(np.int64) * D + donor_chunk.astype(np.int64)
    KD = K * D
    M_ind = sp.csr_matrix((np.ones(n_c, dtype=np.float64), (bucket, np.arange(n_c))), shape=(KD, n_c))
    C_out += (M_ind @ Y_csr).toarray().reshape(K, D, G)
    L_out += np.bincount(bucket, weights=ell_c, minlength=KD).reshape(K, D)
    S2_out += np.bincount(bucket, weights=ell_c ** 2, minlength=KD).reshape(K, D)
    T3_out += np.bincount(bucket, weights=ell_c ** 3, minlength=KD).reshape(K, D)
    cnt_out += np.bincount(bucket, minlength=KD).astype(np.int64).reshape(K, D)
    return ell_c, bad_nf, bad_neg, n_ni, n_chk


def accumulate_psi_chunk(
    Y_csr, donor_chunk: np.ndarray, stratum_chunk: np.ndarray, ell_chunk: np.ndarray,
    K: int, D: int, G: int,
    C_in: np.ndarray, L_in: np.ndarray, S2_in: np.ndarray, cnt_in: np.ndarray,
    num_psi_out: np.ndarray,
    backend: str = "auto",
    occ_out: np.ndarray | None = None,
    sum_y2_out: np.ndarray | None = None,
    sum_ye_out: np.ndarray | None = None,
):
    """Zero-copy Pass-2 streaming psi_cell accumulator (directly into (K, G) — never allocates (K, D, G) Q or CYe!)."""
    b = resolve_backend(backend)
    n_c = Y_csr.shape[0]
    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        td, data_c = _dtype_code_data(Y_csr.data)
        ti, idx_c = _dtype_code_idx(Y_csr.indices)
        ptr_c = np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
        d_c = np.ascontiguousarray(donor_chunk, dtype=np.int32)
        s_c = np.ascontiguousarray(stratum_chunk, dtype=np.int32)
        e_c = np.ascontiguousarray(ell_chunk, dtype=np.float64)
        lib.accumulate_psi_chunk_c(
            n_c, K, D, G, td, ti,
            ctypes.c_void_p(data_c.ctypes.data), ctypes.c_void_p(idx_c.ctypes.data),
            ptr_c.ctypes.data_as(c_i64p), d_c.ctypes.data_as(c_i32p), s_c.ctypes.data_as(c_i32p),
            e_c.ctypes.data_as(c_dp),
            C_in.ctypes.data_as(c_dp), L_in.ctypes.data_as(c_dp), S2_in.ctypes.data_as(c_dp),
            cnt_in.ctypes.data_as(c_i64p), num_psi_out.ctypes.data_as(c_dp),
            occ_out.ctypes.data_as(c_i64p) if occ_out is not None else ctypes.POINTER(ctypes.c_int64)(),
            sum_y2_out.ctypes.data_as(c_dp) if sum_y2_out is not None else ctypes.POINTER(ctypes.c_double)(),
            sum_ye_out.ctypes.data_as(c_dp) if sum_ye_out is not None else ctypes.POINTER(ctypes.c_double)(),
        )
        return

    import scipy.sparse as sp
    bucket = stratum_chunk.astype(np.int64) * D + donor_chunk.astype(np.int64)
    KD = K * D
    M_ind = sp.csr_matrix((np.ones(n_c, dtype=np.float64), (bucket, np.arange(n_c))), shape=(KD, n_c))
    Y_sq = Y_csr.copy(); Y_sq.data = Y_sq.data.astype(np.float64) ** 2
    Q_c = (M_ind @ Y_sq).toarray().reshape(K, D, G)
    M_ell = sp.csr_matrix((ell_chunk, (bucket, np.arange(n_c))), shape=(KD, n_c))
    CYe_c = (M_ell @ Y_csr).toarray().reshape(K, D, G)
    Y_pos = None
    if occ_out is not None:
        Y_pos = sp.csr_matrix(((Y_csr.data > 0).astype(np.float64), Y_csr.indices, Y_csr.indptr), shape=Y_csr.shape)
        Occ_c = (M_ind @ Y_pos).toarray().reshape(K, D, G)
    for k in range(K):
        for d in range(D):
            Ld = L_in[k, d]
            rd = S2_in[k, d] / max(Ld * Ld, 1e-30) if Ld > 0 else 1.0
            if Ld <= 0 or rd >= 0.999 or cnt_in[k, d] < 2:
                continue
            lam = C_in[k, d] / Ld
            num_psi_out[k] += Q_c[k, d] - 2.0 * lam * CYe_c[k, d]
            if sum_y2_out is not None:
                sum_y2_out[k, d] += Q_c[k, d]
            if sum_ye_out is not None:
                sum_ye_out[k, d] += CYe_c[k, d]
            if occ_out is not None:
                occ_out[k] += np.rint(Occ_c[k, d]).astype(np.int64)


def csr_matvec_cpp(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, x: np.ndarray) -> np.ndarray | None:
    lib = _load_cpp_lib()
    if lib is None:
        return None
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    ip = np.ascontiguousarray(indptr, dtype=np.int64)
    ix = np.ascontiguousarray(indices, dtype=np.int32)
    da = np.ascontiguousarray(data, dtype=np.float64)
    xc = np.ascontiguousarray(x, dtype=np.float64)
    n_rows = len(ip) - 1
    out = np.empty(n_rows, dtype=np.float64)
    lib.csr_matvec_c(n_rows, ip.ctypes.data_as(c_i64p), ix.ctypes.data_as(c_i32p), da.ctypes.data_as(c_dp), xc.ctypes.data_as(c_dp), out.ctypes.data_as(c_dp))
    return out


def proposals_search_batch_cpp(F: np.ndarray, U_init: np.ndarray, d: np.ndarray, D_max: int, unimodal_denom: float = 9.0, max_iter: int = 64):
    lib = _load_cpp_lib()
    if lib is None:
        return None
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    n, r_F = F.shape
    n_dirs = U_init.shape[0]
    Fc = np.ascontiguousarray(F, dtype=np.float64)
    Uc = np.ascontiguousarray(U_init, dtype=np.float64)
    dc = np.ascontiguousarray(d, dtype=np.int64)
    sc = np.empty(n_dirs, dtype=np.float64)
    ho = np.empty(n_dirs, dtype=np.int64)
    sz = np.empty(n_dirs, dtype=np.int64)
    lb = np.empty((n_dirs, n), dtype=np.uint8)
    lib.proposals_search_batch_c(n, r_F, n_dirs, D_max, Fc.ctypes.data_as(c_dp), Uc.ctypes.data_as(c_dp), dc.ctypes.data_as(c_i64p), float(unimodal_denom), int(max_iter), sc.ctypes.data_as(c_dp), ho.ctypes.data_as(c_i64p), sz.ctypes.data_as(c_i64p), lb.ctypes.data_as(c_u8p))
    return sc, ho, sz, lb


def csr_donor_moments_zero_copy_cpp(Y, d_map_row, inv_L, w_row, wt_row, D_act: int):
    """Zero-copy C++17+OpenMP donor-level moments for float32/float64/int CSR (int32 or int64 indices)."""
    import scipy.sparse as sp
    lib = _load_cpp_lib()
    if lib is None or not (sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array)):
        return None
    if Y.indices.dtype not in (np.int32, np.int64):
        return None
    is_i64 = (Y.indices.dtype == np.int64)
    idx_dt = np.int64 if is_i64 else np.int32
    idx_pt = ctypes.POINTER(ctypes.c_int64 if is_i64 else ctypes.c_int32)
    idx_tag = "i64" if is_i64 else "i32"
    raw_data = Y.data
    if raw_data.dtype == np.float32:
        data = np.ascontiguousarray(raw_data, dtype=np.float32)
        is_f32 = True
    elif raw_data.dtype == np.float64:
        data = np.ascontiguousarray(raw_data, dtype=np.float64)
        is_f32 = False
    else:
        data = np.ascontiguousarray(raw_data, dtype=np.float64)
        is_f32 = False
    n_rows, n_cols = int(Y.shape[0]), int(Y.shape[1])
    indptr = np.ascontiguousarray(Y.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(Y.indices, dtype=idx_dt)
    d_map = np.ascontiguousarray(d_map_row, dtype=np.int32)
    inv_L_c = np.ascontiguousarray(inv_L, dtype=np.float64)
    w_c = np.ascontiguousarray(w_row, dtype=np.float64)
    wt_c = np.ascontiguousarray(wt_row, dtype=np.float64)
    mu = np.zeros((int(D_act), n_cols), dtype=np.float64)
    sq_w = np.zeros((int(D_act), n_cols), dtype=np.float64)
    sq_wt = np.zeros((int(D_act), n_cols), dtype=np.float64)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_dp = ctypes.POINTER(ctypes.c_double)
    dt_p = ctypes.POINTER(ctypes.c_float) if is_f32 else c_dp
    fn = getattr(lib, f"csr_donor_moments_{'f32' if is_f32 else 'f64'}_{idx_tag}_c")
    fn(
        n_rows, n_cols, int(D_act),
        indptr.ctypes.data_as(c_i64p), indices.ctypes.data_as(idx_pt), data.ctypes.data_as(dt_p),
        d_map.ctypes.data_as(c_i32p), inv_L_c.ctypes.data_as(c_dp), w_c.ctypes.data_as(c_dp), wt_c.ctypes.data_as(c_dp),
        mu.ctypes.data_as(c_dp), sq_w.ctypes.data_as(c_dp), sq_wt.ctypes.data_as(c_dp),
    )
    return mu, sq_w, sq_wt, (indptr, indices, data, is_f32, is_i64, n_rows, n_cols)


def csr_scaled_ata_zero_copy_cpp(indptr, indices, data, is_f32: bool, is_i64: bool, n_rows: int, n_cols: int, wt_sqrt_row, m_vec, work_buf=None):
    """Zero-copy deterministic 64-block OpenMP (D_w X)^T (D_w X m) reusing work_buf across matvecs."""
    lib = _load_cpp_lib()
    m_c = np.ascontiguousarray(m_vec, dtype=np.float64)
    ata = np.empty(n_cols, dtype=np.float64)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    idx_pt = ctypes.POINTER(ctypes.c_int64 if is_i64 else ctypes.c_int32)
    c_dp = ctypes.POINTER(ctypes.c_double)
    dt_p = ctypes.POINTER(ctypes.c_float) if is_f32 else c_dp
    wb_ptr = work_buf.ctypes.data_as(c_dp) if work_buf is not None else ctypes.cast(0, c_dp)
    fn = getattr(lib, f"csr_scaled_ata_{'f32' if is_f32 else 'f64'}_{'i64' if is_i64 else 'i32'}_c")
    fn(
        n_rows, n_cols,
        indptr.ctypes.data_as(c_i64p), indices.ctypes.data_as(idx_pt), data.ctypes.data_as(dt_p),
        wt_sqrt_row.ctypes.data_as(c_dp), m_c.ctypes.data_as(c_dp), ata.ctypes.data_as(c_dp), wb_ptr,
    )
    return ata


def csr_scaled_proj_dense_zero_copy_cpp(indptr, indices, data, is_f32: bool, is_i64: bool, n_rows: int, n_cols: int, inv_L, V_sc, shift_mu):
    """Zero-copy OpenMP Z = (Y / L) @ V_sc - shift_mu (bit-exact across 1/4/8 threads, f32/f64 x i32/i64)."""
    lib = _load_cpp_lib()
    V_c = np.ascontiguousarray(V_sc, dtype=np.float64)
    sm_c = np.ascontiguousarray(shift_mu, dtype=np.float64)
    inv_c = np.ascontiguousarray(inv_L, dtype=np.float64)
    r_dim = int(V_c.shape[1])
    Z_out = np.empty((n_rows, r_dim), dtype=np.float64)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    idx_pt = ctypes.POINTER(ctypes.c_int64 if is_i64 else ctypes.c_int32)
    c_dp = ctypes.POINTER(ctypes.c_double)
    dt_p = ctypes.POINTER(ctypes.c_float) if is_f32 else c_dp
    fn = getattr(lib, f"csr_scaled_proj_dense_{'f32' if is_f32 else 'f64'}_{'i64' if is_i64 else 'i32'}_c")
    fn(
        n_rows, n_cols, r_dim,
        indptr.ctypes.data_as(c_i64p), indices.ctypes.data_as(idx_pt), data.ctypes.data_as(dt_p),
        inv_c.ctypes.data_as(c_dp), V_c.ctypes.data_as(c_dp), sm_c.ctypes.data_as(c_dp), Z_out.ctypes.data_as(c_dp),
    )
    return Z_out

def csr_scaled_ata_block_zero_copy_cpp(indptr, indices, data, is_f32: bool, is_i64: bool, n_rows: int, n_cols: int, wt_sqrt_row, M_mat, work_buf=None):
    """Zero-copy deterministic 64-block OpenMP multi-RHS (D_w X)^T (D_w X M) reading CSR once per B columns."""
    lib = _load_cpp_lib()
    M_c = np.ascontiguousarray(M_mat, dtype=np.float64)
    B = int(M_c.shape[1])
    ata = np.empty((n_cols, B), dtype=np.float64)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    idx_pt = ctypes.POINTER(ctypes.c_int64 if is_i64 else ctypes.c_int32)
    c_dp = ctypes.POINTER(ctypes.c_double)
    dt_p = ctypes.POINTER(ctypes.c_float) if is_f32 else c_dp
    wb_ptr = work_buf.ctypes.data_as(c_dp) if work_buf is not None else ctypes.cast(0, c_dp)
    fn = getattr(lib, f"csr_scaled_ata_block_{'f32' if is_f32 else 'f64'}_{'i64' if is_i64 else 'i32'}_c")
    fn(
        n_rows, n_cols, B,
        indptr.ctypes.data_as(c_i64p), indices.ctypes.data_as(idx_pt), data.ctypes.data_as(dt_p),
        wt_sqrt_row.ctypes.data_as(c_dp), M_c.ctypes.data_as(c_dp), ata.ctypes.data_as(c_dp), wb_ptr,
    )
    return ata


def csr_shot_var_batch_zero_copy_cpp(Y_csr, idx_rows, L_sub, A2_mat):
    """Zero-copy C++17+OpenMP s2_shot(r, m) = (X[row_r] @ A2[:, m]) / L_sub[r]^2 (f32/f64/int x i32/i64)."""
    import scipy.sparse as sp
    lib = _load_cpp_lib()
    if lib is None or not (sp.isspmatrix_csr(Y_csr) or isinstance(Y_csr, sp.csr_array)):
        return None
    if Y_csr.indices.dtype not in (np.int32, np.int64):
        return None
    is_i64 = (Y_csr.indices.dtype == np.int64)
    idx_dt = np.int64 if is_i64 else np.int32
    idx_pt = ctypes.POINTER(ctypes.c_int64 if is_i64 else ctypes.c_int32)
    raw_data = Y_csr.data
    if raw_data.dtype == np.float32:
        data = np.ascontiguousarray(raw_data, dtype=np.float32)
        is_f32 = True
    else:
        data = np.ascontiguousarray(raw_data, dtype=np.float64)
        is_f32 = False
    indptr = np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(Y_csr.indices, dtype=idx_dt)
    A2_c = np.ascontiguousarray(A2_mat, dtype=np.float64)
    L_c = np.ascontiguousarray(L_sub, dtype=np.float64)
    M = int(A2_c.shape[1])
    if idx_rows is not None:
        idx_c = np.ascontiguousarray(idx_rows, dtype=np.int64)
        n_out = int(len(idx_c))
        idx_ptr = idx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    else:
        n_out = int(Y_csr.shape[0])
        idx_ptr = ctypes.cast(0, ctypes.POINTER(ctypes.c_int64))
    out = np.empty((n_out, M), dtype=np.float64)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    dt_p = ctypes.POINTER(ctypes.c_float) if is_f32 else c_dp
    fn = getattr(lib, f"csr_shot_var_batch_{'f32' if is_f32 else 'f64'}_{'i64' if is_i64 else 'i32'}_c")
    fn(
        n_out, M,
        indptr.ctypes.data_as(c_i64p), indices.ctypes.data_as(idx_pt), data.ctypes.data_as(dt_p),
        idx_ptr, L_c.ctypes.data_as(c_dp), A2_c.ctypes.data_as(c_dp), out.ctypes.data_as(c_dp),
    )
    return out


def csr_forensic_amp_stats_cpp(
    Y_csr, donor_chunk: np.ndarray, D: int, G: int, validate_counts: bool,
    g_s2_amp: np.ndarray, g_nnz_amp: np.ndarray,
    d_ni_cnt: np.ndarray, d_ck_cnt: np.ndarray, d_max_val: np.ndarray,
    max_val_seen: float, min_pos_seen: float,
):
    """Single-pass zero-copy OpenMP forensic + g_s2_amp + g_nnz_amp accumulator (returns (ok, max_val, min_pos))."""
    lib = _load_cpp_lib()
    if lib is None:
        return False, max_val_seen, min_pos_seen
    td, data_c = _dtype_code_data(Y_csr.data)
    ti, idx_c = _dtype_code_idx(Y_csr.indices)
    ptr_c = np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
    d_c = np.ascontiguousarray(donor_chunk, dtype=np.int32)
    tol_s = 1e-4 if Y_csr.data.dtype.itemsize <= 4 else 1e-5
    mv = ctypes.c_double(float(max_val_seen))
    mp = ctypes.c_double(float(min_pos_seen))
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.csr_forensic_amp_stats_c(
        int(Y_csr.shape[0]), int(G), int(D), 1 if validate_counts else 0, float(tol_s),
        td, ti,
        ctypes.c_void_p(data_c.ctypes.data), ctypes.c_void_p(idx_c.ctypes.data),
        ptr_c.ctypes.data_as(c_i64p), d_c.ctypes.data_as(c_i32p),
        g_s2_amp.ctypes.data_as(c_dp), g_nnz_amp.ctypes.data_as(c_i64p),
        d_ni_cnt.ctypes.data_as(c_i64p), d_ck_cnt.ctypes.data_as(c_i64p), d_max_val.ctypes.data_as(c_dp),
        ctypes.byref(mv), ctypes.byref(mp),
    )
    return True, float(mv.value), float(mp.value)

def cut_1d_em_cpp(x_sorted: np.ndarray, s2_sorted: np.ndarray | None, t_ward: int, max_iter: int = 200) -> int | None:
    lib = _load_cpp_lib()
    if lib is None or not hasattr(lib, "cut_1d_em_c"):
        return None
    xs = np.ascontiguousarray(x_sorted, dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    if s2_sorted is not None:
        s2 = np.ascontiguousarray(s2_sorted, dtype=np.float64)
        s2_ptr = s2.ctypes.data_as(c_dp)
    else:
        s2_ptr = ctypes.cast(0, c_dp)
    return int(lib.cut_1d_em_c(len(xs), xs.ctypes.data_as(c_dp), s2_ptr, int(t_ward), int(max_iter)))


def pair1d_eb_qda_vote_cpp(
    P_all: np.ndarray,
    S2_par: np.ndarray | None,
    S2_uk_tot: np.ndarray | None,
    D2_sub: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    mu_a: np.ndarray,
    mu_b: np.ndarray,
    va_eff: np.ndarray,
    vb_eff: np.ndarray,
    voa_eff: np.ndarray,
    vob_eff: np.ndarray,
    active_k: np.ndarray,
    d_perp: int,
) -> np.ndarray | None:
    lib = _load_cpp_lib()
    if lib is None or not hasattr(lib, "pair1d_eb_qda_vote_c"):
        return None
    N, n_pairs = P_all.shape
    K = D2_sub.shape[1]
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    P_c = np.ascontiguousarray(P_all, dtype=np.float64)
    S2p_c = np.ascontiguousarray(S2_par, dtype=np.float64) if S2_par is not None else None
    S2t_c = np.ascontiguousarray(S2_uk_tot, dtype=np.float64) if S2_uk_tot is not None else None
    D2_c = np.ascontiguousarray(D2_sub, dtype=np.float64)
    pa_c = np.ascontiguousarray(pair_a, dtype=np.int32)
    pb_c = np.ascontiguousarray(pair_b, dtype=np.int32)
    ma_c = np.ascontiguousarray(mu_a, dtype=np.float64)
    mb_c = np.ascontiguousarray(mu_b, dtype=np.float64)
    va_c = np.ascontiguousarray(va_eff, dtype=np.float64)
    vb_c = np.ascontiguousarray(vb_eff, dtype=np.float64)
    voa_c = np.ascontiguousarray(voa_eff, dtype=np.float64)
    vob_c = np.ascontiguousarray(vob_eff, dtype=np.float64)
    act_c = np.ascontiguousarray(active_k, dtype=np.int8)
    s_out = np.empty(N, dtype=np.int64)
    lib.pair1d_eb_qda_vote_c(
        int(N), int(K), int(n_pairs), int(d_perp),
        P_c.ctypes.data_as(c_dp),
        S2p_c.ctypes.data_as(c_dp) if S2p_c is not None else c_dp(),
        S2t_c.ctypes.data_as(c_dp) if S2t_c is not None else c_dp(),
        D2_c.ctypes.data_as(c_dp),
        pa_c.ctypes.data_as(c_i32p), pb_c.ctypes.data_as(c_i32p),
        ma_c.ctypes.data_as(c_dp), mb_c.ctypes.data_as(c_dp),
        va_c.ctypes.data_as(c_dp), vb_c.ctypes.data_as(c_dp),
        voa_c.ctypes.data_as(c_dp), vob_c.ctypes.data_as(c_dp),
        act_c.ctypes.data_as(c_i8p), s_out.ctypes.data_as(c_i64p),
    )
    return s_out


def csr_weighted_leaf_sum_zero_copy_cpp(Y_csr, leaf: np.ndarray, w: np.ndarray, K: int) -> np.ndarray | None:
    """Zero-copy OpenMP weighted per-leaf CSR gene sum (0 bytes float64 CSR upcast!)."""
    lib = _load_cpp_lib()
    if lib is None or Y_csr.data.dtype not in (np.float32, np.float64) or Y_csr.indices.dtype not in (np.int32, np.int64):
        return None
    fn_nm = f"csr_weighted_leaf_sum_{'f32' if Y_csr.data.dtype == np.float32 else 'f64'}_{'i32' if Y_csr.indices.dtype == np.int32 else 'i64'}_c"
    if not hasattr(lib, fn_nm):
        return None
    N, G = Y_csr.shape
    indptr64 = Y_csr.indptr if Y_csr.indptr.dtype == np.int64 else np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
    leaf_c = np.ascontiguousarray(leaf, dtype=np.int32)
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    out = np.empty((int(K), int(G)), dtype=np.float64)
    dt_p = ctypes.POINTER(ctypes.c_float if Y_csr.data.dtype == np.float32 else ctypes.c_double)
    it_p = ctypes.POINTER(ctypes.c_int32 if Y_csr.indices.dtype == np.int32 else ctypes.c_int64)
    getattr(lib, fn_nm)(
        int(N), int(G), int(K),
        Y_csr.data.ctypes.data_as(dt_p),
        Y_csr.indices.ctypes.data_as(it_p),
        indptr64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        leaf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def csr_accum_disp_tile_zero_copy_cpp(
    Y_csr,
    donor_idx: np.ndarray,
    local_k: np.ndarray,
    ell: np.ndarray,
    valid_kd: np.ndarray,
    sum_y2_out: np.ndarray,
    sum_ye_out: np.ndarray,
) -> bool:
    """Zero-copy donor-parallel OpenMP stratum-tiled dispersion accumulator."""
    lib = _load_cpp_lib()
    if lib is None or Y_csr.data.dtype not in (np.float32, np.float64) or Y_csr.indices.dtype not in (np.int32, np.int64):
        return False
    fn_nm = f"csr_accum_disp_tile_{'f32' if Y_csr.data.dtype == np.float32 else 'f64'}_{'i32' if Y_csr.indices.dtype == np.int32 else 'i64'}_c"
    if not hasattr(lib, fn_nm):
        return False
    N, G = Y_csr.shape
    B_k, D = valid_kd.shape
    indptr64 = Y_csr.indptr if Y_csr.indptr.dtype == np.int64 else np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
    d_c = np.ascontiguousarray(donor_idx, dtype=np.int32)
    lk_c = np.ascontiguousarray(local_k, dtype=np.int32)
    ell_c = np.ascontiguousarray(ell, dtype=np.float64)
    vkd_c = np.ascontiguousarray(valid_kd, dtype=np.uint8)
    dt_p = ctypes.POINTER(ctypes.c_float if Y_csr.data.dtype == np.float32 else ctypes.c_double)
    it_p = ctypes.POINTER(ctypes.c_int32 if Y_csr.indices.dtype == np.int32 else ctypes.c_int64)
    getattr(lib, fn_nm)(
        int(N), int(G), int(B_k), int(D),
        Y_csr.data.ctypes.data_as(dt_p),
        Y_csr.indices.ctypes.data_as(it_p),
        indptr64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ell_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vkd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sum_y2_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sum_ye_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return True


def umi_rows_cpp(csr, logged, tolerances, *, convert=False, steps=None, certificate=None):
    """Row certificate, counts from certified steps, or both in one pass.

    With a certificate=(min_size, min_fraction), speculative counts are
    returned only on success. A rejected chunk aborts the whole pass, even
    if earlier chunks satisfied the row test. None requests the scalar twin.
    """
    # Load native library lazily when called on native paths (backend='numpy' skips umi_rows_cpp).
    lib = _CPP_LIB if _CPP_LIB is not None else _load_cpp_lib()
    if lib is None or not hasattr(lib, 'umi_rows_c'):
        return None
    n = csr.shape[0]
    ptr = np.require(csr.indptr, dtype=np.int64, requirements="CA")
    data = csr.data
    if (ptr.shape != (n + 1,) or ptr[0] != 0 or ptr[-1] > data.size
            or np.any(ptr[1:] < ptr[:-1]) or data.ndim != 1):
        raise ValueError('Invalid CSR row pointers')
    # CSR reserves may extend beyond the last logical entry.
    data = data[:ptr[-1]]
    compute = steps is None
    steps = np.empty(n, dtype=np.float64) if compute else np.require(steps, dtype=np.float64, requirements="CA")
    if steps.shape != (n,):
        raise ValueError('One UMI step per row is required')
    check = not convert or certificate is not None
    fractions = np.empty(n, dtype=np.float64) if check else None
    counts = np.empty(data.size, dtype=np.float32) if convert else None
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)
    fp = ctypes.POINTER(ctypes.c_float)
    begin = 0
    # Bound float64 scratch by a million nonzeros (or a single wider row).
    while begin < n:
        a = int(ptr[begin])
        end = max(begin + 1, int(np.searchsorted(ptr, a + 1_000_000, side='right')) - 1)
        b = int(ptr[end])
        if logged:
            # dtype=float64 matches the reference's cast *before* expm1.
            z = np.expm1(data[a:b], dtype=np.float64)
        else:
            z = np.require(data[a:b], dtype=np.float64, requirements="CA")
        if not np.all(np.isfinite(z)):
            return None
        work = np.empty_like(z) if compute else None
        lib.umi_rows_c(
            end - begin, ptr[begin:].ctypes.data_as(ip), z.ctypes.data_as(dp),
            work.ctypes.data_as(dp) if compute else None,
            steps[begin:].ctypes.data_as(dp),
            fractions[begin:].ctypes.data_as(dp) if check else None,
            counts[a:].ctypes.data_as(fp) if convert else None, *tolerances,
        )
        if certificate is not None:
            size, minimum = certificate
            valid = np.diff(ptr[begin:end+1]) >= size
            if np.any(valid & ((steps[begin:end] <= 0.) | (fractions[begin:end] < minimum))):
                return False
        begin = end
    if certificate is not None:
        return steps, counts
    return counts if convert else (steps, fractions)


def _pql_score(C, k, phi, precision, sigma, block, X, u, firth, incidence):
    """Bind the conditional score to one independent tile, never a whole fit.

    Keep all NumPy exp, inverse and einsum operations in the reference order.
    A direct BLAS product and an optimized einsum can differ at even one bit,
    especially for odd tile widths or between NumPy releases. Only block
    sums with <= 2 terms have an unambiguous addition order.
    """
    lib = _CPP_LIB
    D, G = C.shape
    B = u.shape[0]
    p = X.shape[1]
    if (lib is None or not hasattr(lib, "pql_size_c") or not p or G == 1
            or (p == 1 and firth) or ctypes.sizeof(_PqlTile) != lib.pql_size_c()):
        return None
    block = np.require(block, dtype=np.int64, requirements="CA")
    if (block.shape != (D,) or np.any(block < 0) or np.any(block >= B)
            or u.shape != (B, G) or u.dtype != np.float64 or not u.flags.carray
            or incidence.shape != (B, D)):
        raise ValueError("Invalid random-intercept grouping or workspace.")
    paired = bool(np.max(np.bincount(block)) <= 2)
    inputs = [block]

    def addr(a, shape):
        a = np.require(a, dtype=np.float64, requirements="CA")
        if a.shape != shape:
            raise ValueError("Unexpected random-intercept tensor shape.")
        inputs.append(a)
        return a.ctypes.data

    counts, kap, disp = addr(C, (D, G)), addr(k, (D,)), addr(phi, (D, G))
    weights = None if np.ndim(precision) == 0 and precision == 1 else addr(precision, (D, G))
    sig, design = addr(sigma, (G,)), addr(X, (D, p))
    rate, w, root, r = np.empty((4, D, G), dtype=np.float64)
    score, info = np.empty((2, B, G), dtype=np.float64)
    raw = None if paired else np.empty((D, G, p), dtype=np.float64)
    block_x = np.empty((B, G, p), dtype=np.float64)
    xw = np.empty((D, G, p), dtype=np.float64)
    leverage = np.empty((D, G), dtype=np.float64) if firth else None
    arrays = (u, rate, w, root, r, score, info, raw, block_x, xw, leverage)
    tile = _PqlTile(D, G, B, p, paired, block.ctypes.data, counts, kap, disp,
                    weights, sig, design, *(a.ctypes.data if a is not None else None for a in arrays))
    # Store ndarray owners, not only integer addresses, through every C call.
    tile.owners = inputs, arrays
    steps = 2 if firth else 3
    diag = np.arange(p)

    def step(eta):
        eta = np.require(eta, dtype=np.float64, requirements="CA")
        if eta.shape != (D, G):
            raise ValueError("Unexpected random-intercept predictor shape.")
        ep = eta.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        for i in range(steps + 1):
            lib.pql_predict_c(tile, ep, i != 0)
            np.exp(rate, out=rate)
            lib.pql_moments_c(tile, i == steps)
            if not paired:
                np.matmul(incidence, w, out=info)
                if i < steps:
                    np.matmul(incidence, r, out=score)
                else:
                    block_x[...] = np.einsum("bd,dgi->bgi", incidence, raw, optimize=True)
        lib.pql_whiten_c(tile)
        F = np.einsum("dgi,dgj->gij", xw, xw, optimize=True)
        F[:, diag, diag] += np.maximum(1e-12 * np.trace(F, axis1=1, axis2=2) / p, 1e-15)[:, None]
        inverse = np.linalg.inv(F)
        if firth:
            h = np.einsum("dgi,gij,dgj->dg", xw, inverse, xw, optimize=True)
            np.clip(h, 0., .999, out=leverage)
        lib.pql_response_c(tile, firth)
        if not paired:
            # Raw and block_x storage are reused as scalar response scratch.
            rows = raw.reshape(-1)[:D*G].reshape(D, G)
            sums = block_x.reshape(-1)[:B*G].reshape(B, G)
            np.matmul(incidence, rows, out=sums)
        lib.pql_finish_c(tile)
        if firth:
            grad = np.einsum("dgi,dg->ig", xw, r, optimize=True)
            return np.einsum("gij,jg->ig", inverse, grad, optimize=True)
        grad = np.einsum("dgi,dg->gi", xw, r, optimize=True)
        return np.einsum("gij,gj->ig", inverse, grad, optimize=True)
    return step


def _pql_tiles(starts, solve, *, parallel, tile_bytes: int = 0):
    """Each tile owns a disjoint gene slice and keeps its original stop test."""
    lib = _CPP_LIB
    # Don't change global process settings or launch competing BLAS pools.
    if (not parallel or os.environ.get("OPENBLAS_NUM_THREADS") != "1"
            or lib is None or not hasattr(lib, 'pql_worker_init_c') or not hasattr(lib, 'pql_workers_c')):
        workers = 1
    else:
        workers = min(len(starts), lib.pql_workers_c())
        if tile_bytes > 0 and workers > 1:
            workers = max(1, min(workers, (128 * 1024 * 1024) // int(tile_bytes)))
    if workers > 1:
        # An environment variable may have changed after importing NumPy.
        # Without confirmation of the loaded BLAS settings, stay serial.
        try:
            from threadpoolctl import threadpool_info
        except ImportError:
            workers = 1
        else:
            pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
            if not pools or any(p["num_threads"] != 1 for p in pools):
                workers = 1
    if workers <= 1:
        for s in starts:
            solve(s)
    else:
        from concurrent.futures import ThreadPoolExecutor
        errors = np.geterr()
        def init():
            lib.pql_worker_init_c()
            np.seterr(**errors)
        lib.expected_deviance_moments_serial_c(0, 0, None, None, None, None, None)
        with ThreadPoolExecutor(max_workers=workers, initializer=init) as executor:
            list(executor.map(solve, starts))
