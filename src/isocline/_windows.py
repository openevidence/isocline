"""Ordered row windows of a read-only AnnData sparse dataset."""

from __future__ import annotations
from .math_core import _Squares

import ctypes
import os
import shutil
import tempfile
import weakref

import numpy as np
import scipy.sparse as sp

from ._backends import _arguments, _RowPage
from .math_core import canonicalize_sparse_checked, iter_row_chunks, read_rows

# In units of records, not a statistical condition. Leave room to decode one
# page, several sparse products and the accumulator alongside the active page.
_PAGE = (32 << 20) // 4


def _lines(shape):
    """Align an eight-double axis to a single 64-byte cache line."""
    count = int(np.prod(shape))
    raw = np.empty(count + 7)
    begin = (-raw.ctypes.data % 64) // 8
    return raw[begin : begin + count].reshape(shape)


class _Inflater(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ('create', 'destroy', 'fast', 'ordinary')]


def _load_inflater():
    def address(fn):
        return ctypes.cast(fn, ctypes.c_void_p)
    for name in ('libdeflate.so.0', 'libdeflate.dylib'):
        try:
            dll = ctypes.CDLL(name)
            ops = _Inflater(address(dll.libdeflate_alloc_decompressor), address(dll.libdeflate_free_decompressor),
                            address(dll.libdeflate_zlib_decompress), None)
            return dll, ops
        except (OSError, AttributeError):
            pass
    last_err = None
    for name in ('libz.so.1', 'libz.dylib'):
        try:
            dll = ctypes.CDLL(name)
            return dll, _Inflater(None, None, None, address(dll.uncompress))
        except (OSError, AttributeError) as exc:
            last_err = exc
    raise last_err if last_err is not None else OSError('zlib not found')


def _chunk_map(dataset, count):
    """Read-only local sec2 HDF5 gzip chunk offsets under h5py._objects.phil; returns None on any unsupported layout."""
    import h5py
    with h5py._objects.phil:
        if not _Inflate.supports(dataset) or not hasattr(dataset.id, 'chunk_iter') or len(dataset) != count:
            return None
        f = dataset.file
        if f.driver != 'sec2' or f.mode != 'r' or f.userblock_size:
            return None
        fd = f.id.get_vfd_handle()
        extent = os.fstat(fd).st_size
        span = int(dataset.chunks[0])
        chunks = (count + span - 1) // span
        plan = np.zeros((chunks, 2), np.int64)
        def visit(info):
            i, skip = divmod(info.chunk_offset[0], span)
            if not skip and not info.filter_mask and i < chunks:
                plan[i, 0] = info.byte_offset
                plan[i, 1] = info.size
        dataset.id.chunk_iter(visit)
    pos, size = plan.T
    if not chunks or np.any(size <= 0) or np.any(pos < 0) or np.any(pos > extent - size):
        return None
    return fd, span, int(size.max()), plan


def _take(f, n, dtype):
    size = n * np.dtype(dtype).itemsize
    data = f.read(size)
    if len(data) != size:
        raise OSError("short read from a sparse row window")
    return np.frombuffer(data, dtype=dtype)


def _narrow(x):
    if len(x) and x.min() >= 0:
        top = x.max()
        for dtype in (np.uint8, np.uint16):
            if top <= np.iinfo(dtype).max and dtype().itemsize < x.itemsize:
                y = x.astype(dtype)
                if np.array_equal(x, y):
                    return y
    return np.ascontiguousarray(x)


class _Inflate:
    """A forward stream for a single ordinary HDF5 deflate vector.

    Keep the HDF5 handles on the caller's thread. Workers do only independent
    zlib frames; slice the last block once, caching its unconsumed suffix.
    Unallocated chunks fall back cleanly to h5py fill-value reads.
    """

    def __init__(self, a):
        self.a = a
        self.chunk = a.chunks[0]
        self.last = None
        self.saved = None

    @staticmethod
    def supports(a):
        return (
            a.ndim == 1
            and not getattr(a, "is_virtual", False)
            and a.chunks
            and a.compression == "gzip"
            and a.dtype.isnative
            and a.dtype.kind in "uif"
            and a.id.get_create_plist().get_nfilters() == 1
            and hasattr(a.id, "read_direct_chunk")
        )

    def plan(self, pool, start, stop):
        import contextlib
        import zlib
        try:
            from h5py._objects import phil
        except Exception:
            phil = contextlib.nullcontext()

        out = np.empty(stop - start, dtype=self.a.dtype)
        pending = []
        n_total = len(self.a)
        for p in range(start // self.chunk, (stop + self.chunk - 1) // self.chunk):
            i = p * self.chunk
            if p == self.last:
                pending.append((i, self.saved))
                continue
            try:
                # h5py 3.13 does not acquire its library lock in read_direct_chunk.
                with phil:
                    mask, raw = self.a.id.read_direct_chunk((i,))
            except (RuntimeError, OSError):
                # Unallocated HDF5 chunk: read fill-value payload cleanly via h5py.
                hi_c = min(i + self.chunk, n_total)
                raw = np.ascontiguousarray(self.a[i:hi_c], dtype=self.a.dtype).tobytes()
                pending.append((i, raw))
                continue
            if mask == 0:
                raw = pool.submit(zlib.decompress, raw)
            pending.append((i, raw))

        def done():
            for i, raw in pending:
                block = raw.result() if hasattr(raw, "result") else raw
                vals = np.frombuffer(block, dtype=self.a.dtype)
                a = max(i, start)
                b = min(i + self.chunk, stop)
                if b - i > len(vals):
                    raise ValueError("truncated HDF5 sparse payload")
                out[a - start : b - start] = vals[a - i : b - i]
                if i + self.chunk > stop:
                    self.last = i // self.chunk
                    self.saved = block
            return out

        return done


def _sparse_pages(source, ptr, span, workers):
    from concurrent.futures import ThreadPoolExecutor

    rows, g = source.shape
    data = source.group["data"]
    indices = source.group["indices"]
    parallel = all(_Inflate.supports(a) for a in (data, indices))
    if not parallel:
        for lo in range(0, rows, span):
            yield canonicalize_sparse_checked(source[lo : min(rows, lo + span)])
        return
    v, c = _Inflate(data), _Inflate(indices)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for lo in range(0, rows, span):
            hi = min(rows, lo + span)
            start, stop = int(ptr[lo]), int(ptr[hi])
            pv = v.plan(pool, start, stop)
            pc = c.plan(pool, start, stop)
            a = sp.csr_matrix((pv(), pc(), ptr[lo : hi + 1] - start), shape=(hi - lo, g))
            yield canonicalize_sparse_checked(a)


def _has_disk_headroom(nnz: int, is_csc: bool, itemsize: int, temp_dir=None) -> bool:
    """Require writable temp directory with >= 2x conservative spill headroom before creating RowWindows."""
    target = os.fspath(temp_dir) if temp_dir is not None else tempfile.gettempdir()
    if not os.path.isdir(target) or not os.access(target, os.W_OK | os.X_OK):
        return False
    try:
        free = shutil.disk_usage(target).free
    except OSError:
        return False
    # CSR writes ~3 B/nnz for UMI counts (up to itemsize+4 B/nnz worst case); CSC uses two files.
    per_nnz = (itemsize + 12) if is_csc else max(4, itemsize + 2)
    est = int(nnz) * int(per_nnz) + (64 << 20)
    return free >= 2 * est


class _PrecomputedSquares:
    def __init__(self, Q, T, rw, donor, strata, depth, K, D, g):
        self.Q, self.T, self._rw = Q, T, rw
        self._donor = np.ascontiguousarray(donor, dtype=np.int32)
        self._strata = strata  # live reference so in-place strays() updates are reflected!
        self._depth = np.ascontiguousarray(depth, dtype=np.float64)
        self._K, self._D, self._g = int(K), int(D), int(g)
    def __call__(self, k):
        return self.Q[k], self.T[k]
    def pgf_integral(self, k, C_k, y2_k):
        if self._rw is None:
            return None
        rw = self._rw
        D, G = self._D, self._g
        C_f = np.ascontiguousarray(C_k, dtype=np.float64)
        y2_f = np.ascontiguousarray(y2_k, dtype=np.float64)
        d_out = np.zeros((D, G), dtype=np.float64)
        b_out = np.zeros((D, G), dtype=np.float64)
        a_out = np.zeros((D, G), dtype=np.float64)
        has_unit = np.zeros(D, dtype=np.uint8)
        st_i32 = np.ascontiguousarray(self._strata, dtype=np.int32)
        ok_all = (st_i32 == k) & (self._depth > 0.0)
        if not np.any(ok_all):
            return d_out, b_out, a_out, has_unit
        d_all = self._donor[ok_all]
        e_all = self._depth[ok_all]
        n_d = np.bincount(d_all, minlength=D).astype(np.int64)
        sum_e = np.bincount(d_all, weights=e_all, minlength=D)
        inv_mean = np.ascontiguousarray(np.where((n_d >= 3) & (sum_e > 0.0), n_d / np.maximum(sum_e, 1e-300), 0.0), dtype=np.float64)
        r_norm = e_all * inv_mean[d_all]
        t_d = np.ascontiguousarray(np.bincount(d_all, weights=r_norm, minlength=D), dtype=np.float64)
        u_d = np.ascontiguousarray(np.bincount(d_all, weights=r_norm * r_norm, minlength=D), dtype=np.float64)
        M0_d = np.bincount(d_all, weights=r_norm * (t_d[d_all] - r_norm) * (u_d[d_all] - r_norm * r_norm), minlength=D)
        sub_m0 = np.zeros((D, G), dtype=np.float64)
        _vcode_map = {np.dtype(np.uint8): 1, np.dtype(np.uint16): 2, np.dtype(np.int32): 4, np.dtype(np.float32): -4, np.dtype(np.float64): -8}
        run_typed = getattr(rw.lib, 'iso_pages_pgf_integral_typed_c', None)
        if run_typed is not None and rw.coltype in (np.uint16, np.int32) and all(dt in _vcode_map for _, _, dt, _ in rw._pages):
            _pi32, _pi64, _pu8, _pd = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double)
            idx_code = 2 if rw.coltype == np.uint16 else 4
            for pi in range(len(rw._pages)):
                lo = pi * rw.span
                ptr, ix, x = rw._read(pi)
                nr = len(ptr) - 1
                if not int(ptr[-1]):
                    continue
                d_sl = np.ascontiguousarray(self._donor[lo : lo + nr], dtype=np.int32)
                s_sl = np.ascontiguousarray(st_i32[lo : lo + nr], dtype=np.int32)
                e_sl = np.ascontiguousarray(self._depth[lo : lo + nr], dtype=np.float64)
                rc_p = run_typed(nr, G, D, int(k), d_sl.ctypes.data_as(_pi32), s_sl.ctypes.data_as(_pi32), e_sl.ctypes.data_as(_pd),
                                 ptr.ctypes.data_as(_pi64), ctypes.c_void_p(ix.ctypes.data), idx_code,
                                 ctypes.c_void_p(x.ctypes.data), _vcode_map[x.dtype],
                                 inv_mean.ctypes.data_as(_pd), t_d.ctypes.data_as(_pd), u_d.ctypes.data_as(_pd),
                                 C_f.ctypes.data_as(_pd), y2_f.ctypes.data_as(_pd),
                                 d_out.ctypes.data_as(_pd), b_out.ctypes.data_as(_pd), a_out.ctypes.data_as(_pd),
                                 sub_m0.ctypes.data_as(_pd), has_unit.ctypes.data_as(_pu8))
                if rc_p:
                    break
            else:
                valid_d = n_d >= 3
                if np.any(valid_d):
                    d_out[valid_d] += (C_f[valid_d] * C_f[valid_d] - y2_f[valid_d]) * (M0_d[valid_d, None] - sub_m0[valid_d])
                return d_out, b_out, a_out, has_unit
        return _Squares(rw, self._donor, self._strata, self._depth, (self._K, D, G), rw.span, 'auto').pgf_integral(k, C_f, y2_f)


class RowWindows:
    """Gather contiguous row ranges without traversing the underlying file again."""

    ndim = 2

    def __init__(self, source, size, lib, major, *, skip_fast=False, temp_dir=None, entries=None):
        self.source = source
        self.shape, self.dtype = source.shape, np.dtype(source.dtype)
        n, g = self.shape
        made = major is None  # rows that are made when asked for (see read_once); entries: how many they hold at most
        layout = "csr" if made else source.format
        size_expected = n if layout == "csr" else g
        if not made and (
            major.shape != (size_expected + 1,)
            or major[0] != 0
            or (np.diff(major) < 0).any()
            or len(source.group["data"]) < major[-1]
            or len(source.group["indices"]) < major[-1]
        ):
            raise ValueError("inconsistent sparse matrix dimensions")
        nnz_total = int(entries if made else major[-1])
        self._temp_dir = os.fspath(temp_dir) if temp_dir is not None else None
        if not _has_disk_headroom(nnz_total, layout != "csr", self.dtype.itemsize, temp_dir=self._temp_dir):
            raise OSError("insufficient temporary disk headroom for RowWindows spill")
        self.lib = lib
        self.short = g <= 1 + np.iinfo(np.uint16).max
        self.coltype = np.uint16 if self.short else np.int32
        # A whole number of the original chart reductions, never a fraction.
        self.rows = min(size, 1024)
        run = max(1, (_PAGE * n) // max(1, nnz_total) // self.rows)
        self.span = min(n, run * self.rows)
        self._pages = []
        self._all_integral = True
        self.maximum = 0
        self._tested = self._unit = 0
        self._lengths = []
        # The file lives with the row store, across all sparse passes in one fit.
        self._file = tempfile.TemporaryFile(mode="w+b", dir=self._temp_dir)  # noqa: SIM115
        self._finalizer = weakref.finalize(self, self._file.close)
        self._last, self._cache = None, None
        self._used_fast_csr = False
        try:
            if made:
                for _, _, a in iter_row_chunks(source, self.span):
                    a = a if sp.issparse(a) else sp.csr_matrix(a)
                    self._put(a.indptr, a.indices, a.data)
            elif layout == "csr":
                if skip_fast or not self._build_fast_csr(source, major):
                    for a in _sparse_pages(source, major, self.span, lib.pql_workers_c()):
                        # Accept int64 promotion from canonicalize_sparse_checked on unsorted narrow-int chunks
                        # (narrowing restores uint8/uint16 losslessly when values fit).
                        if a.dtype != self.dtype:
                            ii = np.iinfo(self.dtype) if np.issubdtype(self.dtype, np.integer) else None
                            fits = (
                                ii is not None
                                and np.issubdtype(a.dtype, np.integer)
                                and (a.nnz == 0 or (int(a.data.min()) >= ii.min and int(a.data.max()) <= ii.max))
                            )
                            if not fits:
                                raise TypeError("duplicate reduction changes sparse precision")
                        self._put(a.indptr, a.indices, a.data)
            else:
                self._transpose(major)
        except Exception:
            self.close()
            raise
        self.lengths = np.concatenate(self._lengths) if self._all_integral else None
        del self._lengths
        # With unit counts in a strict majority of eligible rows the minimum
        # positive step is at most one there. The scale-recovery certificate
        # for an integral input is then mathematically impossible.
        self.unit_steps = self._all_integral and self._unit * 2 > self._tested
        self.bytes = self._file.tell()
        self._file.flush()

    def close(self):
        """Release cached memmap views and close the temporary spill file immediately."""
        self._cache = None
        self._last = None
        f = getattr(self, "_file", None)
        if f is not None:
            try:
                f.close()
            except Exception:
                pass

    def subset_rows(self, keep_idx: np.ndarray) -> "RowWindows":
        """Zero-copy masked row view preserving streaming kernels when empty rows are dropped."""
        idx = np.ascontiguousarray(keep_idx, dtype=np.int64)
        if len(idx) == self.shape[0] and np.array_equal(idx, np.arange(self.shape[0], dtype=np.int64)):
            return self
        return _RowWindowView(self, idx)

    def _build_fast_csr(self, source, major):
        """Parallel page-by-page HDF5 chunk inflate directly into the spill file (O(page) RAM, <= 1.2 GiB RSS at any N!)."""
        n, g = self.shape
        nv = int(major[-1])
        if not self.short or nv == 0 or not hasattr(self.lib, 'iso_chunk_slice') or not hasattr(self.lib, 'iso_checked_rows'):
            return False
        cols_ds, vals_ds = source.group['indices'], source.group['data']
        if cols_ds.dtype != np.int32 or vals_ds.dtype != np.float32:
            return False
        try:
            plan_c = _chunk_map(cols_ds, nv)
            plan_v = _chunk_map(vals_ds, nv)
            if plan_c is None or plan_v is None:
                return False
            dll, decoder = _load_inflater()
        except Exception:
            return False
        sl_fn = self.lib.iso_chunk_slice
        ck_fn = self.lib.iso_checked_rows
        fd_c, span_c, lim_c, tab_c = plan_c
        fd_v, span_v, lim_v, tab_v = plan_v
        stats = np.empty(3, np.int64)
        _keep_dll = dll
        for lo in range(0, n, self.span):
            hi = min(lo + self.span, n)
            ptr = np.ascontiguousarray(major[lo : hi + 1] - major[lo], dtype=np.int64)
            p_lo, p_hi = int(major[lo]), int(major[hi])
            nnz = p_hi - p_lo
            if nnz:
                ix = np.empty(nnz, np.uint16)
                x = np.empty(nnz, np.uint8)
                _pi64, _pu16, _pu8, _pd = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double)
                b2 = sl_fn(ctypes.addressof(decoder), fd_v, nv, p_lo, p_hi, span_v, lim_v, tab_v.ctypes.data_as(_pi64), g, None, x.ctypes.data_as(_pu8))
                b1 = sl_fn(ctypes.addressof(decoder), fd_c, nv, p_lo, p_hi, span_c, lim_c, tab_c.ctypes.data_as(_pi64), g, ix.ctypes.data_as(_pu16), None) if not b2 else 1
                depth = np.empty(hi - lo, np.float64)
                b3 = ck_fn(hi - lo, ptr.ctypes.data_as(_pi64), ix.ctypes.data_as(_pu16), x.ctypes.data_as(_pu8), depth.ctypes.data_as(_pd), stats.ctypes.data_as(_pi64)) if not b2 else 1
                if b1 or b2 or b3 or (np.issubdtype(self.dtype, np.floating) and depth.max() > 2 ** (np.finfo(self.dtype).nmant + 1)):
                    self._pages.clear(); self._lengths.clear()
                    self._all_integral = True; self.maximum = 0; self._tested = self._unit = 0
                    self._file.seek(0); self._file.truncate(0)
                    return False
                self._tested += int(stats[0]); self._unit += int(stats[1])
                self.maximum = max(self.maximum, int(stats[2]))
                self._lengths.append(depth)
                self._file.seek((-self._file.tell()) % 8, 1)
                first = self._file.tell()
                self._file.write(ix)
                self._file.seek((-self._file.tell()) % 8, 1)
                self._pages.append((first, ptr, x.dtype, self._file.tell()))
                self._file.write(x)
                del ix, x
            else:
                self._lengths.append(np.zeros(hi - lo, np.float64))
                self._pages.append((self._file.tell(), ptr, np.dtype(np.uint8), self._file.tell()))
        del _keep_dll
        self._used_fast_csr = True
        return True

    def moments_for_test(self, donor, strata, K, D, size):
        """Single-pass streaming (C, Q, T) reduction across RowWindows pages (uint8/uint16/int32/float32/float64) when (C, Q, T) fit in <= 512 MiB."""
        _vcode_map = {np.dtype(np.uint8): 1, np.dtype(np.uint16): 2, np.dtype(np.int32): 4, np.dtype(np.float32): -4, np.dtype(np.float64): -8}
        if self.lengths is None or not hasattr(self.lib, 'iso_group_triples_add_typed') or self.coltype not in (np.uint16, np.int32):
            return None
        n, g = self.shape
        if not self._all_integral or self.maximum <= 1 or K * D * g * 24 > (512 << 20):
            return None
        if any(dt not in _vcode_map for _, _, dt, _ in self._pages):
            return None
        grouped = self.groups(donor, strata, K, D, size)
        if grouped is None:
            return None
        key, L, S2, S3, count = grouped
        C = np.zeros((K, D, g), dtype=np.float64)
        Q = np.zeros((K, D, g), dtype=np.float64)
        T = np.zeros((K, D, g), dtype=np.float64)
        run = self.lib.iso_group_triples_add_typed
        idx_code = 2 if self.coltype == np.uint16 else 4
        depth = np.ascontiguousarray(self.lengths, dtype=np.float64)
        _pi64, _pd = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)
        for pi in range(len(self._pages)):
            lo = pi * self.span
            ptr, ix, x = self._read(pi)
            nr = len(ptr) - 1
            if not int(ptr[-1]):
                continue
            k_sl = np.ascontiguousarray(key[lo : lo + nr], dtype=np.int64)
            d_sl = np.ascontiguousarray(depth[lo : lo + nr], dtype=np.float64)
            rc = run(nr, K * D, g, k_sl.ctypes.data_as(_pi64), ptr.ctypes.data_as(_pi64),
                     ctypes.c_void_p(ix.ctypes.data), idx_code, ctypes.c_void_p(x.ctypes.data), _vcode_map[x.dtype],
                     d_sl.ctypes.data_as(_pd), C.ctypes.data_as(_pd), Q.ctypes.data_as(_pd), T.ctypes.data_as(_pd))
            if rc:
                return None
        valid = (key >= 0) & (depth > 0.0)
        full = np.bincount(key[valid], minlength=K * D).reshape(K, D)
        S4 = np.bincount(key[valid], weights=depth[valid] ** 4, minlength=K * D).reshape(K, D)
        return {
            "C": C, "L": L, "S2": S2, "S3": S3, "S4": S4, "count": count, "full": full,
            "ell": depth, "frac_non_int": 0.0, "Q": Q, "T": T,
            "squares": _PrecomputedSquares(Q, T, self, donor, strata, depth, K, D, g) if full.max(initial=0) > 1 else None,
        }

    def _put(self, indptr, indices, values):
        ptr = np.ascontiguousarray(indptr, dtype=np.int64)
        nnz = int(ptr[-1])
        ix = np.ascontiguousarray(indices[:nnz])
        x = _narrow(values[:nnz])
        if (
            int(ptr[0])
            or len(x) != nnz
            or len(ix) != nnz
            or (np.diff(ptr) < 0).any()
            or (nnz and (ix.min() < 0 or ix.max() >= self.shape[1]))
        ):
            raise ValueError("inconsistent sparse row offsets or column indices")
        if self._all_integral:
            # Empty pages (nnz == 0) remain strictly integral and never break _all_integral.
            integral = (not nnz) or ((x.dtype in (np.uint8, np.uint16)) and x.min() > 0)
            if integral and nnz:
                self.maximum = max(self.maximum, int(x.max()))
                sizes = np.diff(ptr)
                nonempty = sizes > 0
                tested = sizes >= 3
                self._tested += int(tested.sum())
                minimum = np.minimum.reduceat(x, ptr[:-1][nonempty])
                self._unit += np.count_nonzero(tested[nonempty] & (minimum == 1))
                L = np.zeros(len(sizes))
                L[nonempty] = np.add.reduceat(x, ptr[:-1][nonempty], dtype=np.float64)
                if np.issubdtype(self.dtype, np.floating):
                    integral = bool(L.max() <= 2 ** (np.finfo(self.dtype).nmant + 1))
                self._lengths.append(L)
            elif not nnz:
                self._lengths.append(np.zeros(len(ptr) - 1))
            self._all_integral = bool(integral)
        # Align the views even when the preceding frame used 8-bit counts.
        self._file.seek((-self._file.tell()) % 8, 1)
        first = self._file.tell()
        self._file.write(np.ascontiguousarray(ix, dtype=self.coltype))
        self._file.seek((-self._file.tell()) % 8, 1)
        self._pages.append((first, ptr, x.dtype, self._file.tell()))
        self._file.write(x)

    def _transpose(self, major):
        # Spool a band at a time. The memory used by a band is proportional to
        # its stored entries plus the row count. A column is decoded only once.
        n, g = self.shape
        degree = np.zeros(n, np.int64)
        parts = [[] for _ in range(0, n, self.span)]
        store_dtype = np.int64 if np.issubdtype(self.dtype, np.integer) else self.dtype
        with tempfile.TemporaryFile(mode="w+b", dir=getattr(self, "_temp_dir", None)) as f:
            lo = 0
            while lo < g:
                limit = np.searchsorted(major, int(major[lo]) + _PAGE, side="right") - 1
                hi = min(g, max(lo + 1, int(limit)))
                a = canonicalize_sparse_checked(self.source[:, lo:hi]).tocsr()
                if a.dtype != self.dtype:
                    ii = np.iinfo(self.dtype) if np.issubdtype(self.dtype, np.integer) else None
                    fits = (
                        ii is not None
                        and np.issubdtype(a.dtype, np.integer)
                        and (a.nnz == 0 or (int(a.data.min()) >= ii.min and int(a.data.max()) <= ii.max))
                    )
                    if not fits:
                        raise TypeError("duplicate reduction changes sparse precision")
                data_a = np.ascontiguousarray(a.data, dtype=store_dtype)
                degree += np.diff(a.indptr)
                for page, first in enumerate(range(0, n, self.span)):
                    stop = min(first + self.span, n)
                    start, end = int(a.indptr[first]), int(a.indptr[stop])
                    if start == end:
                        continue
                    parts[page].append((f.tell(), end - start))
                    f.write(np.asarray(a.indptr[first : stop + 1] - start, dtype=np.int64))
                    f.write(np.asarray(a.indices[start:end] + lo, dtype=np.int32))
                    f.write(data_a[start:end])
                del a, data_a
                lo = hi
            append = self.lib.iso_window_append

            for page, first in enumerate(range(0, n, self.span)):
                stop = min(first + self.span, n)
                ptr = np.r_[0, np.cumsum(degree[first:stop], dtype=np.int64)]
                values = np.empty(ptr[-1], store_dtype)
                indices = np.empty(ptr[-1], np.int32)
                pos = ptr[:-1].copy()
                for at, size in parts[page]:
                    f.seek(at)
                    rows = _take(f, len(ptr), np.int64)
                    cols = _take(f, size, np.int32)
                    data = _take(f, size, store_dtype)
                    append(
                        ctypes.c_int64(len(pos)),
                        ctypes.c_int64(np.dtype(store_dtype).itemsize),
                        *_arguments(append, (rows, cols, data, pos, indices, values)),
                    )
                if not np.array_equal(pos, ptr[1:]):
                    raise ValueError("inconsistent sparse column window")
                self._put(ptr, indices, values)
                del values, indices

    def _read(self, i):
        if self._last != i:
            pos, ptr, dtype, at = self._pages[i]
            self._cache = None
            self._last = None
            nnz = int(ptr[-1])
            if nnz:
                col = np.memmap(self._file, dtype=self.coltype, mode="r", offset=pos, shape=(nnz,))
                x = np.memmap(self._file, dtype=dtype, mode="r", offset=at, shape=(nnz,))
            else:
                col = np.empty(0, dtype=self.coltype)
                x = np.empty(0, dtype=dtype)
            self._cache = ptr, col, x
            self._last = i
        return self._cache

    def __getitem__(self, key):
        if isinstance(key, np.ndarray) and key.ndim == 1:
            if key.dtype == np.bool_ and len(key) == self.shape[0]:
                return self.subset_rows(np.flatnonzero(key))
            if np.issubdtype(key.dtype, np.integer) and (len(key) <= 1 or bool(np.all(np.diff(key) > 0))):
                return self.subset_rows(key)
        if not isinstance(key, slice) or key.step not in (1, None):
            return self.source[key]
        lo, hi, _ = key.indices(self.shape[0])
        if hi <= lo:
            return sp.csr_matrix((0, self.shape[1]), dtype=self.dtype)
        result = []
        while lo < hi:
            page, start = divmod(lo, self.span)
            ip, ix, v = self._read(page)
            stop = min(start + hi - lo, len(ip) - 1)
            a, b = int(ip[start]), int(ip[stop])
            y = sp.csr_matrix(
                (
                    v[a:b].astype(self.dtype, copy=False),
                    ix[a:b].astype(np.int32, copy=False),
                    ip[start : stop + 1] - a,
                ),
                shape=(stop - start, self.shape[1]),
            )
            y.has_canonical_format = True
            result.append(y)
            lo += stop - start
        return result[0] if len(result) == 1 else sp.vstack(result, format="csr")

    def _page_view(self, lo, hi):
        """Pin page buffers, including any widened values, until C++ returns."""
        first = lo // self.span
        keep = []
        for i in range(first, (hi - 1) // self.span + 1):
            p, c, v = self._read(i)
            if v.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
                v = np.ascontiguousarray(v, np.float64)
            keep.append((p, c, v))
        pages = (_RowPage * len(keep))()
        for i, (p, c, v) in enumerate(keep):
            pages[i] = _RowPage(
                p.ctypes.data,
                c.ctypes.data,
                v.ctypes.data,
                v.itemsize * (1 if self.short else -1),
            )
        return first, keep, pages

    def near(self, rows):
        return self, rows

    def pages(self, rows):
        return _by_page(rows, self.span)

    def page(self, i):
        p, c, v = self._read(i)
        return p, c, v if v.dtype in (np.uint8, np.uint16, np.float32, np.float64) else np.ascontiguousarray(v, np.float64)

    def groups(self, donor, strata, K, D, size):
        """Pack uint32 counts C and exact 64-bit moment reductions (supporting strata == -1 dropped rows)."""
        if self.lengths is None or not self.shape[0] or self.maximum < 1:
            return None
        n, g = self.shape
        tot_nnz = sum(int(t[1][-1]) for t in self._pages)
        # Keep sum(x^2) exact in float64 (< 2^53) and uint32 count buffer C <= 1 GiB.
        if max(1, self.maximum) * tot_nnz * self.maximum >= 2**53:
            return None
        if K * D * g * 4 > (1 << 30) or self.lengths.max() > np.iinfo("u4").max:
            return None
        d, s = (np.ascontiguousarray(z, dtype=np.int64) for z in (donor, strata))
        if (
            d.shape != (n,)
            or s.shape != (n,)
            or d.min() < 0
            or d.max() >= D
            or s.max() >= K
        ):
            return None
        valid_r = s >= 0
        b = np.where(valid_r, s * D + d, -1)
        frame = min(size, 512)
        cnt = np.bincount(b[valid_r], minlength=K * D).reshape(K, D)
        parts = [np.zeros(K * D) for _ in range(3)]
        for lo in range(0, n, frame):
            q = b[lo : lo + frame]
            x = self.lengths[lo : lo + frame]
            ok = q >= 0
            if not np.any(ok):
                continue
            qo = q[ok]
            xo = x[ok]
            for dst, v in zip(parts, (xo, xo * xo, xo * xo * xo)):
                dst += np.bincount(qo, weights=v, minlength=K * D)
        L, S2, T3 = [a.reshape(K, D) for a in parts]
        # C_{kdg} <= L_{kd}, so L.max() <= UINT32_MAX certifies C fits uint32;
        # Pass-2 Q and T accumulate in uint64_t (exact in float64 up to 2^53).
        if float(L.max()) > float(np.iinfo("u4").max):
            return None
        if float(L.max()) * float(self.maximum) >= float(2**53):
            return None
        return b, L, S2, T3, cnt

    def reduce(
        self,
        b,
        L,
        size,
        C,
        *,
        amp=None,
        seen=None,
        valid=None,
        Q=None,
        T=None,
        occ=None,
        rss=None,
    ):
        """Pass one accumulates molecular counts; pass two uses the shared donor mask."""
        K, D, g = C.shape
        n = len(b)
        call = self.lib.iso_reduce_counts
        if valid is not None:
            valid = np.ascontiguousarray(valid, np.uint8)

        for lo in range(0, n, size):
            hi = min(lo + size, n)
            keys = b[lo:hi]
            ok = keys >= 0
            if np.all(ok):
                rows = np.argsort(keys, kind="stable").astype(np.int64, copy=False)
                starts = np.r_[0, np.cumsum(np.bincount(keys, minlength=K * D), dtype=np.int64)]
            else:
                pos = np.flatnonzero(ok).astype(np.int64, copy=False)
                if pos.size == 0:
                    continue
                k_ok = keys[pos]
                rows = pos[np.argsort(k_ok, kind="stable")]
                starts = np.r_[0, np.cumsum(np.bincount(k_ok, minlength=K * D), dtype=np.int64)]
            low, keep, pages = self._page_view(lo, hi)
            call(
                *map(
                    ctypes.c_int64,
                    (g, K, D, int(valid is not None), self.span, lo, low),
                ),
                *_arguments(
                    call,
                    (
                        pages,
                        starts,
                        rows,
                        self.lengths[lo:],
                        L,
                        valid,
                        C,
                        Q,
                        T,
                        amp,
                        seen,
                        occ,
                        rss,
                    ),
                ),
            )
            del keep

    def moments(self, donors, inv, w, wt, mu, s, t):
        d = np.ascontiguousarray(donors, dtype=np.int32)
        assert mu.shape == s.shape == t.shape
        D, g = mu.shape
        assert all(len(v) == self.shape[0] for v in (d, inv, w, wt)) and (not len(d) or d.max() < D)
        inv, w, wt = (np.ascontiguousarray(v, dtype=np.float64) for v in (inv, w, wt))
        fn = self.lib.iso_window_moments

        for lo in range(0, len(d), self.span):
            hi = min(len(d), lo + self.span)
            _, keep, pages = self._page_view(lo, hi)
            fn(
                *map(ctypes.c_int64, (hi - lo, g, self.rows, D)),
                *_arguments(fn, (pages, d[lo:], inv[lo:], w[lo:], wt[lo:], mu, s, t)),
            )
            del keep

    def gram(self, w, m):
        n, g = self.shape
        width = 1 if m.ndim == 1 else m.shape[1]
        assert m.shape[0] == g and 1 <= width <= 8 and len(w) == n
        weights = np.ascontiguousarray(w, dtype=np.float64)
        m = np.ascontiguousarray(m, dtype=np.float64)
        if width == 8 and m.ctypes.data % 64:
            copy = _lines(m.shape); copy[:] = m; m = copy
        out = np.zeros_like(m)
        rows = self.rows
        slots = max(1, min(self.lib.pql_workers_c(), (64 << 20) // max(1, m.nbytes)))
        part = _lines((slots, g, width))
        run = self.lib.iso_line_gram

        for lo in range(0, n, rows * slots):
            hi = min(n, lo + rows * slots)
            first_p, keep, pages = self._page_view(lo, hi)
            nf = (hi - lo + rows - 1) // rows
            spans = np.empty((nf, 4), dtype=np.int64)
            for f in range(nf):
                r0 = lo + f * rows
                r1 = min(hi, r0 + rows)
                spans[f, 0] = r0 - lo
                spans[f, 1] = r0 % self.span
                spans[f, 2] = r1 - r0
                spans[f, 3] = (r0 // self.span) - first_p
            run(
                *map(ctypes.c_int64, (nf, g, width, 1, 1)),
                *_arguments(run, (pages, spans.ravel(), weights[lo:], m, part, out)),
            )
            del keep
        return out

    def project(self, m, selected=None):
        n, g = self.shape
        m = np.ascontiguousarray(m, dtype=np.float64)
        assert m.ndim == 2 and m.shape[0] == g
        width = m.shape[1]
        count = n if selected is None else len(selected)
        out = np.empty((count, width))
        order = None
        if selected is not None:
            selected = np.asarray(selected, dtype=np.int64)
            if selected.ndim != 1 or np.any((selected < 0) | (selected >= n)):
                raise IndexError("invalid sparse row selection")
            if np.any(np.diff(selected) < 0):
                order = np.argsort(selected, kind="stable")
                selected = selected[order]
        for i in range(len(self._pages)):
            lo = i * self.span
            hi = min(lo + self.span, n)
            if selected is None:
                first, stop, take = lo, hi, None
            else:
                first, stop = np.searchsorted(selected, [lo, hi])
                if first == stop:
                    continue
                take = np.ascontiguousarray(selected[first:stop] - lo, dtype=np.int64)
            fn = self.lib.iso_window_project

            _, keep, pages = self._page_view(lo, hi)
            fn(
                *map(ctypes.c_int64, (stop - first, width)),
                *_arguments(fn, (pages, take, m, out[first:stop])),
            )
            del keep
        if order is None:
            return out
        restored = np.empty_like(out)
        restored[order] = out
        return restored


class _RowWindowView(RowWindows):
    """Zero-copy row-subset view of a RowWindows store (keeps streaming active when empty cells are dropped)."""

    def __init__(self, parent: RowWindows, keep_idx: np.ndarray):
        self._parent = parent
        self._idx = np.ascontiguousarray(keep_idx, dtype=np.int64)
        self.source = parent.source
        self.shape = (len(self._idx), parent.shape[1])
        self.dtype = parent.dtype
        self.lib = parent.lib
        self.short = parent.short
        self.coltype = parent.coltype
        self.rows = parent.rows
        self.span = parent.span
        self._all_integral = parent._all_integral
        self.maximum = parent.maximum
        self.lengths = None if parent.lengths is None else parent.lengths[self._idx]
        self.unit_steps = parent.unit_steps
        self.bytes = parent.bytes
        self._file = None

    def close(self):
        # Owner RowWindows closes the shared file.
        pass

    def moments_for_test(self, donor, strata, K, D, size):
        """Delegate single-pass typed C++ reduction to parent RowWindows, masking dropped rows with -1."""
        parent_n = self._parent.shape[0]
        full_d = np.zeros(parent_n, dtype=np.int32)
        full_s = np.full(parent_n, -1, dtype=np.int32)
        full_d[self._idx] = np.asarray(donor, dtype=np.int32)
        full_s[self._idx] = np.asarray(strata, dtype=np.int32)
        res = self._parent.moments_for_test(full_d, full_s, K, D, size)
        if res is None:
            return None
        res["ell"] = np.ascontiguousarray(res["ell"][self._idx], dtype=np.float64)
        return res

    def subset_rows(self, keep_idx: np.ndarray) -> "RowWindows":
        return _RowWindowView(self._parent, self._idx[np.asarray(keep_idx, dtype=np.int64)])

    def __getitem__(self, key):
        if isinstance(key, np.ndarray) and key.ndim == 1:
            if key.dtype == np.bool_ and len(key) == self.shape[0]:
                return self.subset_rows(np.flatnonzero(key))
            if np.issubdtype(key.dtype, np.integer) and (len(key) <= 1 or bool(np.all(np.diff(key) > 0))):
                return self.subset_rows(key)
        if not isinstance(key, slice) or key.step not in (1, None):
            return self.source[self._idx[key]]
        lo, hi, _ = key.indices(self.shape[0])
        if hi <= lo:
            return sp.csr_matrix((0, self.shape[1]), dtype=self.dtype)
        sub = self._idx[lo:hi]
        parts = []
        pos = 0
        while pos < len(sub):
            page = int(sub[pos] // self._parent.span)
            first = page * self._parent.span
            end_p = first + self._parent.span
            q = pos + 1
            while q < len(sub) and sub[q] < end_p:
                q += 1
            ip, ix, v = self._parent._read(page)
            rel = sub[pos:q] - first
            if len(rel) == 1 or (int(rel[-1] - rel[0] + 1) == len(rel)):
                a, b = int(ip[rel[0]]), int(ip[rel[-1] + 1])
                y = sp.csr_matrix(
                    (v[a:b].astype(self.dtype, copy=False), ix[a:b].astype(np.int32, copy=False), ip[rel[0] : rel[-1] + 2] - a),
                    shape=(len(rel), self.shape[1]),
                )
            elif bool(np.all(ip[rel[:-1] + 1] == ip[rel[1:]])):
                # Only empty rows were skipped inside this page -> zero-copy CSR slice!
                a, b = int(ip[rel[0]]), int(ip[rel[-1] + 1])
                sub_ip = np.empty(len(rel) + 1, dtype=np.int64)
                sub_ip[:-1] = ip[rel] - a
                sub_ip[-1] = b - a
                y = sp.csr_matrix(
                    (v[a:b].astype(self.dtype, copy=False), ix[a:b].astype(np.int32, copy=False), sub_ip),
                    shape=(len(rel), self.shape[1]),
                )
            else:
                a, b = int(ip[rel[0]]), int(ip[rel[-1] + 1])
                y_full = sp.csr_matrix(
                    (v[a:b].astype(self.dtype, copy=False), ix[a:b].astype(np.int32, copy=False), ip[rel[0] : rel[-1] + 2] - a),
                    shape=(int(rel[-1] - rel[0] + 1), self.shape[1]),
                )
                y = y_full[rel - rel[0]]
            y.has_canonical_format = True
            parts.append(y)
            pos = q
        return parts[0] if len(parts) == 1 else sp.vstack(parts, format="csr")

    def moments(self, donors, inv, w, wt, mu, s, t):
        # Continuous donor accumulation (rows=0) reproduces the exact in-memory CSR order of Y[nz_mask].
        N0 = self._parent.shape[0]
        fd = np.full(N0, -1, dtype=np.int32); fd[self._idx] = donors
        fi = np.zeros(N0, dtype=np.float64); fi[self._idx] = inv
        fw = np.zeros(N0, dtype=np.float64); fw[self._idx] = w
        fwt = np.zeros(N0, dtype=np.float64); fwt[self._idx] = wt
        D, g = mu.shape
        fn = self._parent.lib.iso_window_moments
        span = self._parent.span
        for lo in range(0, N0, span):
            hi = min(N0, lo + span)
            _, keep, pages = self._parent._page_view(lo, hi)
            fn(
                *map(ctypes.c_int64, (hi - lo, g, 0, D)),
                *_arguments(fn, (pages, fd[lo:], fi[lo:], fw[lo:], fwt[lo:], mu, s, t)),
            )
            del keep

    def gram(self, w, m):
        # Match the exact 64 (vector) / 16 (matrix) partial-sum boundaries of native CSR Y[nz_mask]!
        n, g = self.shape
        width = 1 if m.ndim == 1 else m.shape[1]
        assert m.shape[0] == g and 1 <= width <= 8 and len(w) == n
        N0 = self._parent.shape[0]
        span = self._parent.span
        fw = np.zeros(N0, dtype=np.float64); fw[self._idx] = w
        m = np.ascontiguousarray(m, dtype=np.float64)
        out = np.zeros_like(m)
        nf_tot = min(n, 64 if m.ndim == 1 else 16)
        if nf_tot == 0:
            return out
        edges = (n * np.arange(nf_tot + 1, dtype=np.int64)) // nf_tot
        # Convert each logical interval [edges[f], edges[f+1]) into original row bounds [orig_lo, orig_hi)
        # (empty rows have fw == 0 and nnz == 0, contributing exact 0.0 in page order!).
        orig_lo = np.array([int(self._idx[edges[f]]) if edges[f] < edges[f + 1] else 0 for f in range(nf_tot)], dtype=np.int64)
        orig_hi = np.array([int(self._idx[edges[f + 1] - 1]) + 1 if edges[f] < edges[f + 1] else 0 for f in range(nf_tot)], dtype=np.int64)
        slots = min(nf_tot, max(1, min(self._parent.lib.pql_workers_c(), (64 << 20) // max(1, m.nbytes))))
        part = _lines((slots, g, width))
        run = self._parent.lib.iso_line_gram
        for f0 in range(0, nf_tot, slots):
            f1 = min(nf_tot, f0 + slots)
            nf = f1 - f0
            active_lo = orig_lo[f0:f1]; active_hi = orig_hi[f0:f1]
            # Step page-by-page across the pages touched by this batch of slots!
            p_min = int(active_lo[active_hi > active_lo].min() // span) if np.any(active_hi > active_lo) else 0
            p_max = int((active_hi[active_hi > active_lo].max() - 1) // span) if np.any(active_hi > active_lo) else -1
            for pi in range(p_min, p_max + 1):
                plo = pi * span; phi = min(N0, plo + span)
                _, keep, pages = self._parent._page_view(plo, phi)
                spans = np.empty((nf, 4), dtype=np.int64)
                for j in range(nf):
                    a = max(int(active_lo[j]), plo); b = min(int(active_hi[j]), phi)
                    if b > a:
                        spans[j, 0] = a - plo; spans[j, 1] = a - plo; spans[j, 2] = b - a; spans[j, 3] = 0
                    else:
                        spans[j, 0] = 0; spans[j, 1] = 0; spans[j, 2] = 0; spans[j, 3] = 0
                run(
                    *map(ctypes.c_int64, (nf, g, width, int(pi == p_min), int(pi == p_max))),
                    *_arguments(run, (pages, spans.ravel(), fw[plo:], m, part, out)),
                )
                del keep
        return out

    def project(self, m, selected=None):
        sel = self._idx if selected is None else self._idx[np.asarray(selected, dtype=np.int64)]
        return self._parent.project(m, sel)

    def pages(self, rows):
        return _by_page(self._idx[rows], self.span)

    def page(self, i):
        return self._parent.page(i)

    def groups(self, donor, strata, K, D, size):
        N0 = self._parent.shape[0]
        fd = np.zeros(N0, dtype=np.int64)
        fs = np.full(N0, -1, dtype=np.int64)
        fd[self._idx] = np.asarray(donor, dtype=np.int64)
        fs[self._idx] = np.asarray(strata, dtype=np.int64)
        return self._parent.groups(fd, fs, K, D, size)

    def reduce(self, b, L, size, C, *, amp=None, seen=None, valid=None, Q=None, T=None, occ=None, rss=None):
        K, D, g = C.shape
        n_w = self.shape[0]
        call = self._parent.lib.iso_reduce_counts
        if valid is not None:
            valid = np.ascontiguousarray(valid, np.uint8)
        span = self._parent.span
        for lo_w in range(0, n_w, size):
            hi_w = min(lo_w + size, n_w)
            sub_idx = self._idx[lo_w:hi_w]
            if sub_idx.size == 0:
                continue
            p_lo = int(sub_idx[0])
            p_hi = int(sub_idx[-1]) + 1
            k_sub = b[sub_idx]
            ok = k_sub >= 0
            if not np.any(ok):
                continue
            pos_orig = sub_idx[ok] - p_lo
            k_ok = k_sub[ok]
            rows = pos_orig[np.argsort(k_ok, kind="stable")].astype(np.int64, copy=False)
            starts = np.r_[0, np.cumsum(np.bincount(k_ok, minlength=K * D), dtype=np.int64)]
            low, keep, pages = self._parent._page_view(p_lo, p_hi)
            call(
                *map(ctypes.c_int64, (g, K, D, int(valid is not None), span, p_lo, low)),
                *_arguments(
                    call,
                    (
                        pages, starts, rows, self._parent.lengths[p_lo:], L, valid,
                        C, Q, T, amp, seen, occ, rss,
                    ),
                ),
            )
            del keep



def _available():
    """Memory that can be had in bytes, within the limit of a Linux container. What only caches files counts as free: it makes way."""
    from pathlib import Path
    try:
        limit = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        with open("/proc/meminfo") as f:
            limit = max([limit] + [1024 * int(line.split()[1]) for line in f if line.startswith("MemAvailable:")])
    except (AttributeError, ValueError, OSError):
        limit = 0
        if os.name == "posix":
            try:
                libc = ctypes.CDLL("libc.dylib")
                mem = ctypes.c_uint64(0)
                sz = ctypes.c_size_t(ctypes.sizeof(mem))
                if libc.sysctlbyname(b"hw.memsize", ctypes.byref(mem), ctypes.byref(sz), None, 0) == 0 and mem.value > 0:
                    limit = int(mem.value)
            except (OSError, AttributeError):
                limit = 0
        if limit <= 0:
            return 0
    root = Path("/sys/fs/cgroup")
    for cap, used, stat in (("memory.max", "memory.current", "memory.stat"), ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat")):
        if (root / cap).is_file():
            try:
                m = (root / cap).read_text().strip()
                if m != "max":
                    files = [int(line.split()[1]) for line in (root / stat).read_text().splitlines() if line.startswith("inactive_file ")]
                    limit = min(limit, int(m) - int((root / used).read_text().strip()) + sum(files))
            except (OSError, ValueError):
                pass
    return max(0, int(limit))


class _ResidentRows(RowWindows):
    """Single compact (uint16, uint8) in-memory row window (NO CSC transpose), used only when compact size <= 15% of container RAM."""

    @classmethod
    def build(cls, source, chunk, lib, major):
        n, g = source.shape
        if (
            not hasattr(lib, "iso_chunk_slice")
            or not hasattr(lib, "iso_checked_rows")
            or source.format != "csr"
            or g > 1 + np.iinfo(np.uint16).max
            or major.shape != (n + 1,)
            or major[0]
            or (np.diff(major) < 0).any()
        ):
            return None
        nv = int(major[-1])
        cols_ds, vals_ds = source.group["indices"], source.group["data"]
        if nv == 0 or cols_ds.dtype != np.int32 or vals_ds.dtype != np.float32:
            return None
        compact = nv * 3 + (2 * n + 1) * 8
        avail = _available()
        # Strict headroom gate: resident only when compact matrix fits in <= 15% of available container RAM!
        if avail <= 0 or compact * 20 > avail * 3:
            return None
        plan_c = _chunk_map(cols_ds, nv)
        plan_v = _chunk_map(vals_ds, nv)
        if plan_c is None or plan_v is None:
            return None
        dll, decoder = _load_inflater()
        _pi64, _pu16, _pu8, _pd = (
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double),
        )
        fd_c, span_c, lim_c, tab_c = plan_c
        fd_v, span_v, lim_v, tab_v = plan_v
        x = np.empty(nv, np.uint8)
        b2 = lib.iso_chunk_slice(ctypes.addressof(decoder), fd_v, nv, 0, nv, span_v, lim_v, tab_v.ctypes.data_as(_pi64), g, None, x.ctypes.data_as(_pu8))
        if b2:
            del dll
            return "overflow"
        ix = np.empty(nv, np.uint16)
        b1 = lib.iso_chunk_slice(ctypes.addressof(decoder), fd_c, nv, 0, nv, span_c, lim_c, tab_c.ctypes.data_as(_pi64), g, ix.ctypes.data_as(_pu16), None)
        if b1:
            del dll
            return "overflow"
        ptr = np.ascontiguousarray(major, dtype=np.int64)
        depth = np.empty(n, np.float64)
        stats = np.empty(3, np.int64)
        b3 = lib.iso_checked_rows(n, ptr.ctypes.data_as(_pi64), ix.ctypes.data_as(_pu16), x.ctypes.data_as(_pu8), depth.ctypes.data_as(_pd), stats.ctypes.data_as(_pi64))
        del dll
        if b3 or (np.issubdtype(np.dtype(source.dtype), np.floating) and depth.max() > 2 ** (np.finfo(np.dtype(source.dtype)).nmant + 1)):
            return None
        obj = cls.__new__(cls)
        obj.source, obj.shape, obj.dtype = source, source.shape, np.dtype(source.dtype)
        obj.lib, obj.short, obj.coltype = lib, True, np.uint16
        obj._all_integral, obj.lengths = True, depth
        obj._tested, obj._unit, obj.maximum = map(int, stats)
        obj.unit_steps = obj._unit * 2 > obj._tested
        obj.rows, obj.span, obj.bytes = min(chunk, 1024), n, ix.nbytes + x.nbytes
        obj._pages, obj._file = [(0, ptr, x.dtype, 0)], None
        obj._last, obj._cache = 0, (ptr, ix, x)
        obj._used_fast_csr = True
        return obj

    def _read(self, i):
        if i != 0 or self._cache is None:
            raise IndexError("Invalid row window")
        return self._cache

    def close(self):
        self._cache = None
        self._last = None


ROOM = 3  # times the size of a matrix that has to be free before it is read whole: once for itself, once for a change of scale or layout, once for the analysis


def _entries(Y):
    """Entries that a matrix on disk stores, or the matrix that it is made from; None if that is not known before it is read."""
    while Y is not None and not isinstance(Y, RowWindows) and getattr(Y, "group", None) is None:
        Y = getattr(Y, "_base", None)
    if isinstance(Y, RowWindows):
        return sum(int(page[1][-1]) for page in Y._pages)
    try:
        return None if Y is None else int(Y.group["indptr"][-1])
    except (KeyError, TypeError, IndexError):
        return None


def _whole(vector, n, kind):
    """The n entries of a vector on disk. Deflated chunks of an ordinary HDF5 file are inflated side by side."""
    from ._backends import _load_cpp_lib

    lib, out = _load_cpp_lib(), np.empty(n, kind)
    if vector.shape[0] < n:
        raise ValueError("inconsistent sparse matrix dimensions")
    if n and vector.dtype == kind and hasattr(lib, "iso_chunk_whole"):
        try:
            plan = _chunk_map(vector, n)
            if plan is not None:
                fd, run, most, where = plan
                _keep, decoder = _load_inflater()
                if not lib.iso_chunk_whole(ctypes.addressof(decoder), fd, n, run, out.itemsize, most, where.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), out.ctypes.data):
                    return out
        except (ImportError, AttributeError, TypeError, RuntimeError, OSError):  # not such a file, say Zarr
            pass
    for a in range(0, n, 4 * _PAGE):
        out[a:a + 4 * _PAGE] = vector[a:min(n, a + 4 * _PAGE)]
    return out


def in_memory(Y, chunk_size):
    """A matrix on disk, read once and whole, as a sparse matrix; None if memory has no ROOM for that. An analysis goes through its matrix a hundred times and more, and each time from disk every row is
    decoded again."""
    columns = getattr(Y, "_idx", None)  # chosen columns of a matrix on disk: they are taken in memory
    base = Y if columns is None else Y._base
    if isinstance(Y, np.ndarray) or sp.issparse(Y) or len(getattr(Y, "shape", ())) != 2 or not all(Y.shape):
        return None
    kind, (n, g), most, nnz = np.dtype(getattr(base, "dtype", np.float32)), base.shape, _available() // ROOM, _entries(base)
    if kind.kind not in "fiu" or not kind.isnative:
        return None
    value = np.dtype(np.float32) if kind == np.float16 else kind
    wide = np.dtype(np.int64 if max(n * g if nnz is None else nnz, g) > np.iinfo(np.int32).max else np.int32)
    each = value.itemsize + wide.itemsize
    if nnz is None:  # a dense array, or a layout that does not tell: its rows are gathered as long as there is room
        parts, got = [], 0
        for _, _, block in iter_row_chunks(base, min(chunk_size, max(1, _PAGE // g))):
            block = block if sp.issparse(block) else sp.csr_matrix(block)
            got += block.nnz
            if got * each > most:
                return None
            parts.append(block)
        out = sp.vstack(parts, format="csr")
    elif nnz * each > most:
        return None
    elif getattr(base, "format", None) != "csr":
        out = base.to_memory()
    else:
        ptr = np.asarray(base.group["indptr"][:], dtype=np.int64)
        data, index = _whole(base.group["data"], nnz, value), _whole(base.group["indices"], nnz, wide)
        if len(ptr) != n + 1 or ptr[0] or (np.diff(ptr) < 0).any() or nnz and (index.min() < 0 or index.max() >= g):
            raise ValueError("inconsistent sparse matrix dimensions")
        out = sp.csr_matrix((n, g), dtype=value)  # the constructor would copy
        out.data, out.indices, out.indptr = data, index, ptr.astype(wide)
    return out if columns is None else out[:, columns]


def read_once(Y, chunk_size, temp_dir=None):
    """Rows that are made from a matrix on disk whenever they are asked for (counts taken back from logs, chosen columns): made once, and kept in a file of pages. The same Y if that is not possible."""
    from ._backends import _load_cpp_lib

    lib, nnz = _load_cpp_lib(), _entries(Y)
    if isinstance(Y, (np.ndarray, RowWindows)) or sp.issparse(Y) or lib is None or not hasattr(lib, "iso_window_project") or not nnz or not _has_disk_headroom(nnz, False, np.dtype(Y.dtype).itemsize, temp_dir=temp_dir):
        return Y
    try:
        return RowWindows(Y, chunk_size, lib, None, temp_dir=temp_dir, entries=nnz)
    except (TypeError, ValueError, OSError):
        return Y


def row_windows(Y, chunk_size, native=True, temp_dir=None):
    if not native or sp.issparse(Y) or getattr(Y, "format", None) not in ("csr", "csc"):
        return Y
    from ._backends import _load_cpp_lib

    try:
        from anndata.abc import CSCDataset, CSRDataset
    except ImportError:
        return Y
    if not isinstance(Y, (CSRDataset, CSCDataset)) or not all(Y.shape) or chunk_size <= 0:
        return Y
    if (
        Y.shape[1] > np.iinfo(np.int32).max
        or not np.dtype(Y.dtype).isnative
        or np.dtype(Y.dtype).kind not in "fiu"
    ):
        return Y
    lib = _load_cpp_lib()
    if lib is None or not hasattr(lib, "iso_window_project"):
        return Y
    try:
        major = np.asarray(Y.group["indptr"][:], dtype=np.int64)
        try:
            fast = _ResidentRows.build(Y, chunk_size, lib, major)
        except (AttributeError, TypeError, OSError, RuntimeError, ValueError, MemoryError, OverflowError):
            fast = None
        if isinstance(fast, _ResidentRows):
            return fast
        if not _has_disk_headroom(int(major[-1]), Y.format != "csr", np.dtype(Y.dtype).itemsize, temp_dir=temp_dir):
            return Y  # Automatic zero-spill direct chunked HDF5 streaming fallback!
        return RowWindows(Y, chunk_size, lib, major, skip_fast=(fast == "overflow"), temp_dir=temp_dir)
    except (AttributeError, TypeError, OSError, RuntimeError, ValueError):
        # A nonstandard sparse codec, unallocated/corrupt layout, changed dtype, or no local spill space:
        # the ordinary AnnData iterator remains the source of truth.
        return Y


# ---------------------------------------------------------------------------
# Chosen rows of any matrix, page by page. near(rows): a matrix that can be gone through many times, and the numbers of the rows in it. pages(rows): where rows of a page stand in `rows`, their
# numbers in the page, and the page. page(i): row pointers, columns and values.
# ---------------------------------------------------------------------------
def _by_page(rows, span):
    order = np.argsort(rows, kind="stable")
    there = np.asarray(rows, dtype=np.int64)[order]
    page = there // span
    return [(order[a:b], there[a:b] - page[a] * span, int(page[a])) for a, b in zip(*_runs(page))]


def _runs(x):
    cut = np.flatnonzero(np.diff(x)) + 1
    return np.r_[0, cut][: len(x)], np.r_[cut, len(x)][: max(len(x), 0)]


class Memory:
    """A matrix in memory: one page."""

    def __init__(self, Y):
        Y = Y if sp.issparse(Y) and Y.format == "csr" else sp.csr_matrix(Y)
        x = Y.data if Y.data.dtype in (np.float32, np.float64) else Y.data.astype(np.float32)
        self.shape, self._page = Y.shape, (np.ascontiguousarray(Y.indptr, dtype=np.int64), np.ascontiguousarray(Y.indices), np.ascontiguousarray(x))

    def near(self, rows):
        return self, rows

    def pages(self, rows):  # in the order in which they lie in memory
        rows, n = np.asarray(rows, dtype=np.int64), self.shape[0]
        if 16 * len(rows) < n:
            order = np.argsort(rows)
            return [(order, rows[order], 0)]
        place = np.full(n, -1, dtype=np.int64)  # many of the rows: faster than sorting
        place[rows] = np.arange(len(rows))
        there = np.flatnonzero(place >= 0)
        return [(place[there], there, 0)]

    def page(self, i):
        return self._page


class Pieces:
    """A matrix that can only be read from its file piece by piece."""

    def __init__(self, Y, size):
        self.Y, self.size, self.shape = Y, size, Y.shape

    def near(self, rows):
        there = np.sort(rows)
        got = [sp.csr_matrix(self._read(i))[r] for _, r, i in self.pages(there)]
        return Memory(sp.vstack(got, format="csr")), np.searchsorted(there, rows)

    def pages(self, rows):
        return _by_page(rows, self.size)

    def _read(self, i):
        return read_rows(self.Y, i * self.size, min((i + 1) * self.size, self.shape[0]))

    def page(self, i):
        return Memory(self._read(i)).page(0)


def row_store(Y, chunk_size):
    if sp.issparse(Y) or isinstance(Y, np.ndarray):
        return Memory(Y)
    return Y if isinstance(Y, RowWindows) else Pieces(Y, chunk_size)
