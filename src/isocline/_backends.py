"""Native kernels: shipped with the wheel or compiled once and cached; every one has a NumPy counterpart."""
from __future__ import annotations
import contextlib
from contextlib import contextmanager
import ctypes
import threading
import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
import warnings
import weakref
import numpy as np
import scipy.sparse as sp

_CPP_LIB = None
_NUMPY_ONLY = threading.local()


@contextlib.contextmanager
def force_numpy_backend(active: bool = True):
    """Thread-local guard preventing any native C++ kernel calls when backend='numpy'."""
    prev = getattr(_NUMPY_ONLY, 'active', False)
    _NUMPY_ONLY.active = bool(active or prev)
    try:
        yield
    finally:
        _NUMPY_ONLY.active = prev
_CPP_TRIED = False
_AVX2 = ("-DISOCLINE_HALVES",)  # as in setup.py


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
    lib.law_in_order_c.argtypes, lib.law_in_order_c.restype = [ctypes.c_int64, ctypes.c_int64, c_i64p] + [c_vp, ctypes.c_int] * 2 + [c_vp, c_vp], ctypes.c_int
    lib.accumulate_csr_chunk_c.argtypes = [
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int,
        c_vp, c_vp, c_i64p, c_i32p, c_i32p,
        c_dp, c_dp, c_dp, c_dp, c_i64p, c_dp,
        c_i64p, c_i64p, c_i64p,
    ]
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
    if hasattr(lib, "csr_scan_c"):
        lib.csr_scan_c.argtypes, lib.csr_scan_c.restype = [ctypes.c_int64, c_i64p, c_vp, ctypes.c_int, c_dp, c_dp], None
    if hasattr(lib, 'umi_rows_c'):
        lib.umi_rows_c.argtypes = [
            ctypes.c_int64, c_i64p, c_dp, c_dp, c_dp, c_dp, c_f32p,
            *([ctypes.c_double] * 5),
        ]
        lib.umi_rows_c.restype = None
    if hasattr(lib, "pql_workers_c"):
        lib.pql_workers_c.argtypes, lib.pql_workers_c.restype = [], ctypes.c_int
        lib.law_has_openmp_c.argtypes = []
        lib.law_has_openmp_c.restype = ctypes.c_int
    if hasattr(lib, "law_smyth_mod_prep_c"):
        lib.law_smyth_mod_prep_c.argtypes = [ctypes.c_int64, ctypes.c_int] + [ctypes.POINTER(ctypes.c_double)] * 7
        lib.law_smyth_mod_prep_c.restype = None
    if hasattr(lib, "law_smyth_poe_c"):
        lib.law_smyth_poe_c.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_int] + [ctypes.POINTER(ctypes.c_double)] * 5 + [ctypes.POINTER(ctypes.c_int64)] + [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.c_double] + [ctypes.POINTER(ctypes.c_double)] * 6
        lib.law_smyth_poe_c.restype = None
    if hasattr(lib, "law_arena_trim_c"):
        lib.law_arena_trim_c.argtypes, lib.law_arena_trim_c.restype = [], None
    if hasattr(lib, "law_share_threads_c"):
        lib.law_share_threads_c.argtypes, lib.law_share_threads_c.restype = [ctypes.c_int], None
    if hasattr(lib, "law_set_threads_c"):
        lib.law_set_threads_c.argtypes, lib.law_set_threads_c.restype = [ctypes.c_int], ctypes.c_int
    if hasattr(lib, "law_open_c"):
        from .evidence import configure
        configure(lib)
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
            ('iso_line_gram', [i64] * 5 + [page, c_i64p] + [c_dp] * 4),
        ):
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = None
    if hasattr(lib, "iso_chunk_slice"):
        lib.iso_chunk_slice.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8)]
        lib.iso_chunk_slice.restype = ctypes.c_int
    if hasattr(lib, "iso_chunk_whole"):
        lib.iso_chunk_whole.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p]
        lib.iso_chunk_whole.restype = ctypes.c_int
    if hasattr(lib, "iso_checked_rows"):
        lib.iso_checked_rows.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
        lib.iso_checked_rows.restype = ctypes.c_int
    if hasattr(lib, "iso_csr_accum_disp_indexed_c"):
        lib.iso_csr_accum_disp_indexed_c.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32p, c_vp, ctypes.c_int, c_vp, ctypes.c_int, c_i64p,
            c_i32p, c_i32p, c_dp, c_u8p, c_dp, c_dp,
        ]
        lib.iso_csr_accum_disp_indexed_c.restype = None
    if hasattr(lib, "iso_pages_pgf_integral_c"):
        lib.iso_pages_pgf_integral_c.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            c_i32p, c_i32p, c_dp,
            c_i64p, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            c_dp, c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp, ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.iso_pages_pgf_integral_c.restype = None
    if hasattr(lib, "iso_csr_pgf_integral_indexed_c"):
        lib.iso_csr_pgf_integral_indexed_c.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            c_i32p, c_vp, ctypes.c_int, c_vp, ctypes.c_int, c_i64p,
            c_i32p, c_i32p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.iso_csr_pgf_integral_indexed_c.restype = None
        if hasattr(lib, "iso_csr_pgf_summary_indexed_c"):
            lib.iso_csr_pgf_summary_indexed_c.argtypes = lib.iso_csr_pgf_integral_indexed_c.argtypes[:-4] + [c_dp, ctypes.POINTER(ctypes.c_uint8)]
            lib.iso_csr_pgf_summary_indexed_c.restype = None
        if hasattr(lib, "law_cells_index_c"):
            lib.law_cells_index_c.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_i64p, c_i64p, c_i64p, c_i64p]
            lib.law_cells_index_c.restype = ctypes.c_int
        if hasattr(lib, "law_cells_gather_c"):
            lib.law_cells_gather_c.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                c_i64p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                c_i64p, c_i64p, c_dp, ctypes.POINTER(ctypes.c_uint32), c_dp, c_dp, c_dp, c_i64p,
            ]
            lib.law_cells_gather_c.restype = ctypes.c_int
        if hasattr(lib, "law_cells_plane_c"):
            csr = [c_i64p, c_vp, ctypes.c_int, c_vp, ctypes.c_int, c_i64p, c_i64p]
            lib.law_cells_plane_c.argtypes = [ctypes.c_int64, ctypes.c_int64, *csr, ctypes.POINTER(ctypes.c_uint32)]
            lib.law_cells_plane_c.restype = ctypes.c_int
            lib.law_cells_destinations_c.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int64, *csr, c_dp, ctypes.POINTER(ctypes.c_uint8), c_i64p, c_dp, c_dp,
            ]
            lib.law_cells_destinations_c.restype = ctypes.c_int
        if hasattr(lib, "law_cells_moment_c"):
            lib.law_cells_moment_c.argtypes = [
                ctypes.c_int64, ctypes.c_int64, c_i64p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, c_i64p, c_i64p, c_dp, c_dp, c_dp,
            ]
            lib.law_cells_moment_c.restype = ctypes.c_int
    if hasattr(lib, "iso_group_triples_add"):
        lib.iso_group_triples_add.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
        lib.iso_group_triples_add.restype = ctypes.c_int
    if hasattr(lib, "iso_group_triples_add_typed"):
        lib.iso_group_triples_add_typed.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
        lib.iso_group_triples_add_typed.restype = ctypes.c_int
    if hasattr(lib, "iso_pages_pgf_integral_typed_c"):
        lib.iso_pages_pgf_integral_typed_c.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8)]
        lib.iso_pages_pgf_integral_typed_c.restype = ctypes.c_int
    return lib


def _halves() -> bool:
    """Whether the library for AVX2 is the one to load: an x86 processor under Linux that has AVX2 and not AVX-512. Both libraries give the same numbers to the last bit; ISOCLINE_NO_AVX512=1 takes
    it on any processor with AVX2, for tests."""
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((line.split(":", 1)[1].split() for line in f if line.startswith("flags")), [])
    except OSError:
        return False
    return "avx2" in flags and ("avx512f" not in flags or os.environ.get("ISOCLINE_NO_AVX512") == "1")


def _load_cpp_lib():
    if getattr(_NUMPY_ONLY, 'active', False):
        return None
    global _CPP_LIB, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_LIB
    _CPP_TRIED = True

    here = os.path.dirname(os.path.abspath(__file__))

    halves = _halves()

    # 1. Prefer a prebuilt native extension if shipped: _native_avx2 where that is the one for this processor, else _native
    for pat in (*(("_native_avx2.*so",) if halves else ()), "_native.*so", "_native.*pyd", "_native*.dylib"):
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
        cand_so = os.path.join(cache, f"libisocline_v031_{src_hash}_{cxx_tag}{'_avx2' if halves else ''}.so")
        if os.path.exists(cand_so):
            so_path = cand_so
            break
        tmp_so = f"{cand_so}.{os.getpid()}.tmp"
        compiled = False
        cxx_dir = os.path.dirname(os.path.realpath(cxx))
        sib_lib = os.path.abspath(os.path.join(cxx_dir, "..", "lib"))
        rpath_flags = [f"-Wl,-rpath,{sib_lib}", f"-L{sib_lib}"] if os.path.isdir(sib_lib) else []
        for omp_flags in (["-fopenmp"], []):
            cmd = [cxx, "-O3", "-std=c++17", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=off", *(_AVX2 if halves else ()), *omp_flags, "-shared", "-fPIC", cpp_path, "-o", tmp_so, *rpath_flags]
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


def resolve_backend(backend: str = "auto") -> str:
    b = backend.lower()
    if b == "numpy" or getattr(_NUMPY_ONLY, 'active', False):
        return "numpy"
    if b == "auto":
        return "cpp" if _load_cpp_lib() is not None else "numpy"
    if b == "cpp":
        if _load_cpp_lib() is None:
            raise RuntimeError("C++17/OpenMP backend requested but could not compile/load native engine.")
        return "cpp"
    if b == "numpy":
        return "numpy"
    raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpp' or 'numpy'.")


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


def accumulate_csr_chunk(Y, donor, stratum, K, D, G, C, L, S2, S3, count, backend="auto"):
    """Add a chunk of cells to the sums in place. Returns the size of every cell, its number of values that are not whole, and how many values of the chunk
    are not finite or negative."""
    n = Y.shape[0]
    ell = np.empty(n)
    if resolve_backend(backend) == "cpp":
        lib, dp, i32p, i64p = _load_cpp_lib(), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)
        td, data = _dtype_code_data(Y.data)
        ti, idx = _dtype_code_idx(Y.indices)
        ptr, d, s = np.ascontiguousarray(Y.indptr, dtype=np.int64), np.ascontiguousarray(donor, dtype=np.int32), np.ascontiguousarray(stratum, dtype=np.int32)
        fractional, not_finite, negative = np.zeros(n, dtype=np.int64), ctypes.c_int64(0), ctypes.c_int64(0)
        lib.accumulate_csr_chunk_c(
            n, K, D, G, td, ti, ctypes.c_void_p(data.ctypes.data), ctypes.c_void_p(idx.ctypes.data), ptr.ctypes.data_as(i64p), d.ctypes.data_as(i32p), s.ctypes.data_as(i32p),
            C.ctypes.data_as(dp), L.ctypes.data_as(dp), S2.ctypes.data_as(dp), S3.ctypes.data_as(dp), count.ctypes.data_as(i64p), ell.ctypes.data_as(dp),
            fractional.ctypes.data_as(i64p), ctypes.byref(not_finite), ctypes.byref(negative),
        )
        return ell, fractional, int(not_finite.value), int(negative.value)
    v = Y.data.astype(np.float64)
    rows = np.repeat(np.arange(n), np.diff(Y.indptr))
    not_finite = int(np.sum(~np.isfinite(v)))
    negative = 0 if not_finite else int(np.sum(v < -1e-9))
    if not_finite or negative:
        return ell, np.zeros(n), not_finite, negative
    tol = 1e-4 if Y.data.dtype.itemsize <= 4 else 1e-5
    fractional = np.bincount(rows, weights=np.abs(v - np.rint(v)) > tol * np.maximum(1.0, v), minlength=n)
    ell[:] = np.bincount(rows, weights=v, minlength=n)
    i = np.flatnonzero((stratum >= 0) & (stratum < K))
    at = stratum[i].astype(np.int64) * D + donor[i]
    C += np.asarray((sp.csr_matrix((np.ones(i.size), (at, i)), shape=(K * D, n)) @ Y.astype(np.float64)).todense()).reshape(K, D, G)
    for a, w in ((L, ell), (S2, ell ** 2), (S3, ell ** 3), (count, np.ones(n))):
        a += np.bincount(at, weights=w[i], minlength=K * D).reshape(K, D).astype(a.dtype)
    return ell, fractional, 0, 0


def csr_donor_moments_zero_copy_cpp(Y, d_map_row, inv_L, w_row, wt_row, D_act: int):
    if getattr(_NUMPY_ONLY, 'active', False):
        return None
    """Zero-copy C++17+OpenMP donor-level moments for float32/float64/int CSR (int32 or int64 indices)."""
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
    if getattr(_NUMPY_ONLY, 'active', False):
        return False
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


def csr_in_order(csr):
    """A CSR matrix of floats with the columns of every row in order; None if a row holds one twice, or if this is not available."""
    if getattr(_NUMPY_ONLY, 'active', False):
        return None
    lib = _load_cpp_lib()
    if lib is None or csr.data.dtype not in (np.float32, np.float64) or csr.indices.dtype not in (np.int32, np.int64) or csr.indptr[0] != 0:
        return None
    index, value = (np.ascontiguousarray(a) for a in (csr.indices, csr.data))
    ptr, index_out, value_out = np.ascontiguousarray(csr.indptr, dtype=np.int64), np.empty_like(index), np.empty_like(value)
    if index.size and (index.min() < 0 or index.max() >= csr.shape[1]):
        raise ValueError("A column index of the count matrix is out of range.")
    if not lib.law_in_order_c(*csr.shape, ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), index.ctypes.data, index.itemsize, value.ctypes.data, value.itemsize, index_out.ctypes.data, value_out.ctypes.data):
        return None
    out = type(csr)((value_out, index_out, csr.indptr), shape=csr.shape, copy=False)
    out.has_sorted_indices = out.has_canonical_format = True
    return out


_SCANNED = threading.local()


@contextmanager
def scanned_once():
    """Within one analysis a matrix does not change: `csr_scan_cpp` reads it once and remembers what it found."""
    _SCANNED.inside = getattr(_SCANNED, "inside", 0) + 1
    try:
        yield
    finally:
        _SCANNED.inside -= 1
        if not _SCANNED.inside:
            _SCANNED.last = None


def csr_scan_cpp(csr):
    if getattr(_NUMPY_ONLY, 'active', False):
        return None
    """Row sums of a CSR matrix of floats, and what its values are: (all finite, smallest, largest, zeros stored, values that are no whole numbers). None: not available."""
    lib = _CPP_LIB if _CPP_LIB is not None else _load_cpp_lib()
    if lib is None or not hasattr(lib, "csr_scan_c") or csr.data.dtype not in (np.float32, np.float64):
        return None
    before = getattr(_SCANNED, "last", None)
    if before is not None and before[0]() is csr.data and before[1]() is csr.indptr:
        return before[2].copy(), before[3]
    ptr = np.require(csr.indptr, dtype=np.int64, requirements=["C", "A"])
    data = np.require(csr.data, requirements=["C", "A"])
    if ptr[0] != 0 or ptr[-1] > data.size or np.any(ptr[1:] < ptr[:-1]):
        raise ValueError("Invalid CSR row pointers")
    total, what = np.empty(csr.shape[0]), np.empty(5)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.csr_scan_c(csr.shape[0], ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), data.ctypes.data, data.dtype.itemsize, total.ctypes.data_as(dp), what.ctypes.data_as(dp))
    found = bool(what[0]), float(what[1]), float(what[2]), int(what[3]), int(what[4])
    if getattr(_SCANNED, "inside", 0):
        _SCANNED.last = weakref.ref(csr.data), weakref.ref(csr.indptr), total.copy(), found
    return total, found


def umi_rows_cpp(csr, logged, tolerances, *, convert=False, steps=None, certificate=None):
    if getattr(_NUMPY_ONLY, 'active', False):
        return None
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
    ptr = np.require(csr.indptr, dtype=np.int64, requirements=["C", "A"])
    data = csr.data
    if (ptr.shape != (n + 1,) or ptr[0] != 0 or ptr[-1] > data.size
            or np.any(ptr[1:] < ptr[:-1]) or data.ndim != 1):
        raise ValueError('Invalid CSR row pointers')
    # CSR reserves may extend beyond the last logical entry.
    data = data[:ptr[-1]]
    compute = steps is None
    steps = np.empty(n, dtype=np.float64) if compute else np.require(steps, dtype=np.float64, requirements=["C", "A"])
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
            z = np.require(data[a:b], dtype=np.float64, requirements=["C", "A"])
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




def csr_accum_disp_indexed_cpp(
    Y_csr,
    rows: np.ndarray,
    donor_idx: np.ndarray,
    state_idx: np.ndarray,
    ell: np.ndarray,
    first_k: int,
    valid_kd: np.ndarray,
    sum_y2_out: np.ndarray,
    sum_ye_out: np.ndarray,
) -> bool:
    """Zero-copy state-indexed OpenMP dispersion accumulator visiting only rows of states first_k..first_k+B_k-1."""
    if getattr(_NUMPY_ONLY, 'active', False):
        return False
    lib = _load_cpp_lib()
    if lib is None or not hasattr(lib, "iso_csr_accum_disp_indexed_c"):
        return False
    if Y_csr.data.dtype not in (np.float32, np.float64) or Y_csr.indices.dtype not in (np.int32, np.int64):
        return False
    _, G = Y_csr.shape
    B_k, D = valid_kd.shape
    rows_c = np.ascontiguousarray(rows, dtype=np.int32)
    indptr64 = Y_csr.indptr if Y_csr.indptr.dtype == np.int64 else np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
    d_c = np.ascontiguousarray(donor_idx, dtype=np.int32)
    s_c = np.ascontiguousarray(state_idx, dtype=np.int32)
    e_c = np.ascontiguousarray(ell, dtype=np.float64)
    v_c = np.ascontiguousarray(valid_kd, dtype=np.uint8)
    lib.iso_csr_accum_disp_indexed_c(
        int(rows_c.size), int(G), int(B_k), int(D), int(first_k),
        rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_void_p(Y_csr.data.ctypes.data), int(Y_csr.data.dtype == np.float64),
        ctypes.c_void_p(Y_csr.indices.ctypes.data), int(Y_csr.indices.dtype == np.int64),
        indptr64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sum_y2_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sum_ye_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return True



def csr_pgf_integral_indexed_cpp(
    Y_csr,
    rows: np.ndarray,
    donor_idx: np.ndarray,
    state_idx: np.ndarray,
    ell: np.ndarray,
    target_k: int,
    C_k: np.ndarray,
    y2_k: np.ndarray,
    d_out: np.ndarray,
    b_out: np.ndarray,
    a_out: np.ndarray,
    has_unit_out: np.ndarray,
) -> bool:
    """Zero-copy state-indexed OpenMP leave-one-cell-out integrated PGF quadratic accumulator."""
    if getattr(_NUMPY_ONLY, 'active', False):
        return False
    lib = _load_cpp_lib()
    if lib is None or not hasattr(lib, "iso_csr_pgf_integral_indexed_c"):
        return False
    if Y_csr.data.dtype not in (np.float32, np.float64) or Y_csr.indices.dtype not in (np.int32, np.int64):
        return False
    _, G = Y_csr.shape
    D = d_out.shape[0]
    rows_c = np.ascontiguousarray(rows, dtype=np.int32)
    indptr64 = Y_csr.indptr if Y_csr.indptr.dtype == np.int64 else np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
    d_c = np.ascontiguousarray(donor_idx, dtype=np.int32)
    s_c = np.ascontiguousarray(state_idx, dtype=np.int32)
    e_c = np.ascontiguousarray(ell, dtype=np.float64)
    Ck_c = np.ascontiguousarray(C_k, dtype=np.float64)
    y2_c = np.ascontiguousarray(y2_k, dtype=np.float64)
    args = (
        int(rows_c.size), int(G), int(D), int(target_k),
        rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_void_p(Y_csr.data.ctypes.data), int(Y_csr.data.dtype == np.float64),
        ctypes.c_void_p(Y_csr.indices.ctypes.data), int(Y_csr.indices.dtype == np.int64),
        indptr64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Ck_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    which = has_unit_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    first = d_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    if b_out is None and a_out is None:
        if not hasattr(lib, "iso_csr_pgf_summary_indexed_c"):
            return False
        assert d_out.shape == (D, 4)
        lib.iso_csr_pgf_summary_indexed_c(*args, first, which)
    else:
        lib.iso_csr_pgf_integral_indexed_c(
            *args, first, b_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), a_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), which
        )
    return True


class _QuietBlas:
    """While native code runs, the BLAS of NumPy and SciPy (if it is OpenBLAS) keeps to the calling thread. Its own threads go on spinning for milliseconds after every product, on the cores that
    ours need. Calls may overlap: the first sets it, the last puts back what was there."""

    def __init__(self):
        self.lock, self.inside, self.pools, self.before = threading.Lock(), 0, None, ()

    @staticmethod
    def _find():
        from scipy.linalg import _fblas
        pools = []
        for module in (np.linalg._umath_linalg, _fblas):
            try:
                handle = ctypes.CDLL(module.__file__)
            except OSError:
                continue
            for name in (f"{a}openblas_{{}}_num_threads{z}" for a in ("scipy_", "") for z in ("64_", "")):
                try:
                    get, put = (getattr(handle, name.format(x)) for x in ("get", "set"))
                except AttributeError:
                    continue
                get.argtypes, get.restype, put.argtypes, put.restype = [], ctypes.c_int, [ctypes.c_int], None
                pools.append((get, put))
        return pools

    def __enter__(self):
        with self.lock:
            if self.pools is None:
                self.pools = self._find()
            if self.inside == 0:
                self.before = [get() for get, _ in self.pools]
                for _, put in self.pools:
                    put(1)
            self.inside += 1

    def __exit__(self, *_):
        with self.lock:
            self.inside -= 1
            if self.inside == 0:
                for (_, put), n in zip(self.pools, self.before):
                    put(n)


_quiet_blas = _QuietBlas()


@contextmanager
def scoped_threads(n_threads: int | None):
    """Temporarily set native worker threads (restoring prior setting cleanly on exit)."""
    if getattr(_NUMPY_ONLY, "active", False):
        yield
        return
    if n_threads is None:
        lib = _load_cpp_lib()
        if lib is not None and hasattr(lib, "pql_workers_c"):
            lib.pql_workers_c()  # sync Linux affinity/cgroup quota default
        with _quiet_blas if lib is not None else contextlib.nullcontext():
            yield
        return
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
        raise ValueError(f"n_threads must be a positive integer or None, got {n_threads!r}.")
    n = int(n_threads)
    lib = _load_cpp_lib()
    if lib is None or not hasattr(lib, "law_set_threads_c"):
        yield
        return
    prev = int(lib.law_set_threads_c(n))
    try:
        with _quiet_blas:
            yield
    finally:
        lib.law_set_threads_c(prev)
