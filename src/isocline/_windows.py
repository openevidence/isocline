"""Ordered row windows of a read-only AnnData sparse dataset."""

from __future__ import annotations

import ctypes
import shutil
import tempfile
import weakref
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from ._backends import _arguments, _RowPage
from .math_core import canonicalize_sparse_checked

# In units of records, not a statistical condition. Leave room to decode one
# page, several sparse products and the accumulator alongside the active page.
_PAGE = (32 << 20) // 4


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
        import zlib

        out = np.empty(stop - start, dtype=self.a.dtype)
        pending = []
        n_total = len(self.a)
        for p in range(start // self.chunk, (stop + self.chunk - 1) // self.chunk):
            i = p * self.chunk
            if p == self.last:
                pending.append((i, self.saved))
                continue
            try:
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


def _has_disk_headroom(nnz: int, is_csc: bool, itemsize: int) -> bool:
    """Require >= 2x conservative temporary spill headroom before creating RowWindows."""
    try:
        free = shutil.disk_usage(tempfile.gettempdir()).free
    except OSError:
        return True
    # CSR writes ~3 B/nnz for UMI counts (up to itemsize+4 B/nnz worst case); CSC uses two files.
    per_nnz = (itemsize + 12) if is_csc else max(4, itemsize + 2)
    est = int(nnz) * int(per_nnz) + (64 << 20)
    return free >= 2 * est


class RowWindows:
    """Gather contiguous row ranges without traversing the underlying file again."""

    ndim = 2

    def __init__(self, source, size, lib, major):
        self.source = source
        self.shape, self.dtype = source.shape, np.dtype(source.dtype)
        n, g = self.shape
        size_expected = n if source.format == "csr" else g
        if (
            major.shape != (size_expected + 1,)
            or major[0] != 0
            or (np.diff(major) < 0).any()
            or len(source.group["data"]) < major[-1]
            or len(source.group["indices"]) < major[-1]
        ):
            raise ValueError("inconsistent sparse matrix dimensions")
        nnz_total = int(major[-1])
        if not _has_disk_headroom(nnz_total, source.format != "csr", self.dtype.itemsize):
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
        self._file = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115
        self._finalizer = weakref.finalize(self, self._file.close)
        self._last, self._cache = None, None
        try:
            if source.format == "csr":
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
        with tempfile.TemporaryFile(mode="w+b") as f:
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

    def wave(self, columns, axes):
        assert self.lengths is not None and axes.shape[1] == self.shape[1]
        assert len(columns) == self.shape[0] and columns.max() < len(axes)
        out = np.empty(self.shape[0])
        axes = np.ascontiguousarray(axes, dtype=np.float64)
        col = np.ascontiguousarray(columns, dtype=np.int32)
        f = self.lib.iso_level_contraction

        for lo in range(0, self.shape[0], self.span):
            hi = min(self.shape[0], lo + self.span)
            used = col[lo:hi]
            if used.max() < 0:
                continue
            _, keep, addr = self._page_view(lo, hi)
            f(
                *map(ctypes.c_int64, (hi - lo, self.shape[1])),
                *_arguments(f, (addr, used, axes, out[lo:])),
            )
            del keep
        return out

    def leaf_signal(self, labels, weights, K):
        assert self.lengths is not None and len(labels) == len(weights) == self.shape[0]
        assert labels.min() >= 0 and labels.max() < K
        n, g = self.shape
        weights = np.ascontiguousarray(weights, np.float64)
        out = np.zeros((K, g))
        f = self.lib.iso_leaf_signal

        # Preserve the block boundaries of the backed sparse reference path.
        for lo in range(0, n, 32768):
            hi = min(n, lo + 32768)
            lab = labels[lo:hi]
            rows = np.argsort(lab, kind="stable").astype(np.int64, copy=False)
            starts = np.r_[0, np.cumsum(np.bincount(lab, minlength=K), dtype=np.int64)]
            low, keep, addr = self._page_view(lo, hi)
            f(
                *map(ctypes.c_int64, (g, K, self.span, lo, low)),
                *_arguments(f, (addr, starts, rows, weights, out)),
            )
            del keep
        return out

    def fragments(self, lo, hi):
        for k in range(lo // self.span, (hi - 1) // self.span + 1):
            first = k * self.span
            p, c, x = self._read(k)
            a = max(lo, first)
            b = min(hi, first + len(p) - 1)
            yield (
                slice(a - lo, b - lo),
                a - first,
                SimpleNamespace(shape=(len(p) - 1, self.shape[1]), indptr=p, indices=c, data=x),
            )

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
        out = np.zeros_like(m)
        rows = self.rows
        slots = max(1, min(self.lib.pql_workers_c(), (64 << 20) // max(1, m.nbytes)))
        part = np.empty((slots, g, width))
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
        part = np.empty((slots, g, width))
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

    def wave(self, columns, axes):
        fc = np.full(self._parent.shape[0], -1, dtype=np.int32)
        fc[self._idx] = columns
        return self._parent.wave(fc, axes)[self._idx]

    def leaf_signal(self, labels, weights, K):
        N0 = self._parent.shape[0]
        fl = np.zeros(N0, dtype=np.int64); fl[self._idx] = labels
        fw = np.zeros(N0, dtype=np.float64); fw[self._idx] = weights
        return self._parent.leaf_signal(fl, fw, K)

    def fragments(self, lo, hi):
        sub = self._idx[lo:hi]
        pos = 0
        span = self._parent.span
        while pos < len(sub):
            page = int(sub[pos] // span)
            first = page * span
            end_p = first + span
            q = pos + 1
            while q < len(sub) and sub[q] < end_p:
                q += 1
            p, c, x = self._parent._read(page)
            rel = sub[pos:q] - first
            if len(rel) == 1 or (int(rel[-1] - rel[0] + 1) == len(rel)):
                yield (
                    slice(pos, q),
                    int(rel[0]),
                    SimpleNamespace(shape=(len(p) - 1, self.shape[1]), indptr=p, indices=c, data=x),
                )
            elif bool(np.all(p[rel[:-1] + 1] == p[rel[1:]])):
                # Only empty rows skipped on this page -> zero-copy indptr view!
                sub_p = np.empty(len(rel) + 1, dtype=np.int64)
                sub_p[:-1] = p[rel]
                sub_p[-1] = p[rel[-1] + 1]
                yield (
                    slice(pos, q),
                    0,
                    SimpleNamespace(shape=(len(rel), self.shape[1]), indptr=sub_p, indices=c, data=x),
                )
            else:
                a, b = int(p[rel[0]]), int(p[rel[-1] + 1])
                y_full = sp.csr_matrix(
                    (x[a:b], c[a:b], p[rel[0] : rel[-1] + 2] - a),
                    shape=(int(rel[-1] - rel[0] + 1), self.shape[1]),
                )
                y_sub = y_full[rel - rel[0]]
                yield (
                    slice(pos, q),
                    0,
                    SimpleNamespace(shape=y_sub.shape, indptr=y_sub.indptr, indices=y_sub.indices, data=y_sub.data),
                )
            pos = q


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


def row_windows(Y, chunk_size, native=True):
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
        return RowWindows(Y, chunk_size, lib, major)
    except (AttributeError, TypeError, OSError, RuntimeError, ValueError):
        # A nonstandard sparse codec, unallocated/corrupt layout, changed dtype, or no local spill space:
        # the ordinary AnnData iterator remains the source of truth.
        return Y
