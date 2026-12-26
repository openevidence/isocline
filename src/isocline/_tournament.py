"""Lazy exact reduction of a nearest-leaf likelihood tournament."""

from __future__ import annotations

import numpy as np

from ._backends import _arguments, _load_cpp_lib


def reserve(k, g):
    # A bounded fast path (<= 256 MiB, K >= 3), not an estimator limit.
    # For K <= 2 (single edge) or above the scratch budget, the ordinary
    # matrix product visits every edge using bounded column blocks.
    if k < 3 or 8 * g * k * k > (256 << 20) or not hasattr(_load_cpp_lib(), "isocline_stars"):
        return None
    return np.zeros((k, g, k), np.float64)


def pack(stars, q, pairs, coeff):
    if stars is None:
        return
    a, b = np.asarray(pairs[q : q + coeff.shape[1]], dtype=np.intp).T
    stars[a, :, b] = coeff.T
    stars[b, :, a] = coeff.T


def reduce(stars, Y, lo, L, P, T, D, A, B, parameters, active, dp):
    n, m = P.shape
    k, g, _ = stars.shape
    assert (
        g == Y.shape[1]
        and len(A) == len(B) == m
        and lo + n <= Y.shape[0]
        and D.shape == (n, k)
        and len(T) == len(L) == n
        and len(active) == k
        and parameters.shape == (6, m)
    )
    if Y.data.dtype in (np.uint8, np.uint16) and Y.indices.dtype in (
        np.uint16,
        np.int32,
    ):
        ptr = np.ascontiguousarray(Y.indptr, np.int64)
        ix, x = Y.indices, Y.data
        lo_use = lo
    elif Y.data.dtype in (np.float32, np.float64):
        ptr = np.ascontiguousarray(Y.indptr, np.int64)
        ix = np.ascontiguousarray(Y.indices, np.int32 if Y.indices.dtype == np.int32 else np.int64)
        x = np.ascontiguousarray(Y.data)
        lo_use = lo
    else:
        # Slice only the active chunk [lo : lo + n] when promoting int32/int64 counts to float64
        # so multi-chunk in-memory CSR fits never copy the full matrix per chunk.
        ip = Y.indptr
        p0, p1 = int(ip[lo]), int(ip[lo + n])
        ptr = np.ascontiguousarray(ip[lo : lo + n + 1] - p0, dtype=np.int64)
        ix = np.ascontiguousarray(Y.indices[p0:p1], np.int32 if Y.indices.dtype == np.int32 else np.int64)
        x = np.ascontiguousarray(Y.data[p0:p1], np.float64)
        lo_use = 0
    out = np.empty(n, np.int64)
    f = _load_cpp_lib().isocline_stars
    sizes = [n, k, g, m, dp, lo_use, ix.itemsize, x.itemsize]
    arrays = [
        ptr,
        ix,
        x,
        L,
        stars,
        P,
        T,
        D,
        A,
        B,
        parameters,
        active,
        out,
    ]
    arrays = [np.ascontiguousarray(a) for a in arrays]
    count = f(*sizes, *_arguments(f, arrays))
    return out, count
