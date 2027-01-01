"""Evidence core: one model for bulk samples, cell states and 0/1 detections, for any design and any number of tested coefficients.

A node is a cell state (or an average over states) seen in several donors. For every gene of a node

* counts are Poisson around a rate that varies from donor to donor by a log-normal factor of unknown variance;
* the size of the effect, measured in the gene's own donor standard deviations, and the donor variance, given the gene's
  abundance, follow two distributions that are learned from all genes by maximum likelihood;
* the evidence of the gene is what a repeat of the experiment is expected to show: the posterior mean of effect^2 / variance.

Evidence adds up over cell states. Its null law is known gene by gene (no effect, the gene's own variance); averaged over genes
it turns evidence into a p-value: the share of unaffected genes that would show as much. States of the same donors share noise; how much
is measured on the donors' residuals, gene by gene through the donor part of the variance.
"""
from __future__ import annotations

import ctypes
from functools import partial
import math
import threading

import numpy as np
from scipy import sparse, special
from scipy.sparse import csgraph

# Quadrature grids. They resolve integrals over a gene's unknown donor variance and effect size; denser grids give the same results.
LOG_VAR = np.linspace(math.log(1e-5), math.log(6.0), 20)  # centres of the bells of which the distribution of the log donor variance is made
WIDTH = 0.75 * (LOG_VAR[1] - LOG_VAR[0])  # their width
RANGE = LOG_VAR[0] - 3.0 * WIDTH, LOG_VAR[-1] + 3.0 * WIDTH  # holds all of them: variances up to 30
POINTS = 25  # donor variances at which the likelihood of every gene is known
EFFECT_SD = np.r_[0.0, 0.05 * 2.0 ** np.arange(14)]
EVEN = 29
EFFECTS = np.r_[1e-3, np.arange(1, EVEN + 1) * 0.2, 6.0 * 2.0 ** (np.arange(14) / 4.0)]  # evenly spaced, then each 2^(1/4) times the last
BINS = 120
ZMAX = 37.0  # beyond it, probabilities leave the range of numbers
NOISE = np.r_[np.arange(0.0, 6.0, 0.15), np.geomspace(6.0, ZMAX, 26)]
RADII = np.r_[0.01, np.arange(0.15, 10.0, 0.15), np.geomspace(10.0, ZMAX, 24)]
ZFINE = np.linspace(0.0, ZMAX, 1541)
WINDOWS = 2.0 ** -np.arange(1, 6)  # how much of all genes informs a gene's donor variance: all alike, or a triangle as wide at half height; the data choose
LN2 = math.log(2.0)
TURNS, STEPS = 3, 10  # of `_tilted`: looks at the evidence, and steps to the sum
EVERYWHERE = 0.1  # part of the directions of an integral that is uniform: none weighs more than ten times what it should
MOST = 1 << 17  # directions of one integral, at most, so that every one ends; nearly all do with a hundredth of that
ENOUGH = 0.1  # an integral over directions ends when its standard error is this part of it: errors of that size put a hundredth more p-values below a cut than there should be

_TYPES = {"float64": ctypes.c_double, "float32": ctypes.c_float, "int64": ctypes.c_int64, "int8": ctypes.c_int8, "uint8": ctypes.c_uint8, "int32": ctypes.c_int32}
_D, _F, _I, _B, _U, _L = (ctypes.POINTER(t) for t in _TYPES.values())


def _ptr(a):
    """Address of an array for the compiled core, which reads arrays row by row."""
    if a is None:
        return None
    if not a.flags.c_contiguous:
        raise ValueError("The compiled core reads arrays row by row; this one is stored another way.")
    return a.ctypes.data_as(ctypes.POINTER(_TYPES[a.dtype.name]))


def configure(lib):
    """Declare the native kernels."""
    i64, i, f64, at = ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    source = [at, i, i64, _I, _I, _D]  # counts: values, bytes of one, values per row, rows and columns used, copies per molecule of every row
    for name, args in {
        "law_pair_free_c": [at],
        "law_pair_order_c": [at, i, i, i, _D, _I, _U, _D],
        "law_pair_cr2_c": [i, i64, i, i, at, _I] + [_D] * 6 + [_U],
        "law_final_cr2_c": [at, i64, _I] + [_D] * 8 + [_U, _D],
        "law_close_c": [at],
        "law_contrast_order_c": [i64, i64, i64, _D, _D, _D],
        "law_shift_c": [at, _D, _D],
        "law_look_c": [at, f64, f64, f64, i, _D, i64, _D, _D],
        "law_fit_c": [at, _D, _D, _D, _B, _I, _I, i64, f64, _D, f64],
        "law_offsets_c": [at, _D, _D],
        "law_apart_c": [at, _D, _D, f64],
        "law_scores_c": [at, _D, i, _D, _D, _D, _D],
        "law_odds_c": [at, i, _D, i, _D, i64, f64, _D],
        "law_lone_c": [at, _D, i, _D, _D, _D, _D],
        "law_totals_c": [i64, i64, *source, _D, _D, _D],
        "law_pairs_line_c": [i64, i64, *source] + [_D] * 9,
        "law_excess_c": [i64, i64, *source] + [_D] * 8,
        "law_average_c": [i64, i64, *source] + [_D] * 4 + [_I, _I, i64, _D, _D, _D],
        "law_estimable_c": [i64, i64, i, i, _D, _D, _U],
        "law_noise_c": [i, i64, i64] + [ctypes.POINTER(at)] * 3 + [_D, _D],
        "law_zero_c": [i64, i, i] + [_D] * 5 + [f64, f64, _D],
        "law_effects_c": [i64, i, i, i] + [_D] * 6 + [f64, _D, _D],
        "law_medians_c": [i64, i64, _D, _D, i, _D],
        "law_per_donor_scan_c": [i64, i64, at, i, _I, _D, _D, _D, _D],
        "law_evidence_c": [i64, i, i, i, i, i, i] + [_D] * 8 + [f64, f64, _D, _I, _D, _D, i, f64, _D, i, _D, _D, _D, _D, _F, _F, _F, _D],
        "law_pool_c": [i64, i, i64, _F, _F, _D, _D],
        "law_detect_c": [i64, i64, i, _D, _D, f64, _D, i] + [_D] * 5,
        "law_gram_c": [i64, i64, i, _D, _D, _D],
        "law_free_scores_c": [i, i64, _I, i, ctypes.POINTER(at), _I, _D, _D, _D, _D, f64, _D],
        "law_sum_indexed_c": [i, i64, _I, i, i, i, ctypes.POINTER(at), _I, _D, _D, _D, i, f64, _D, _D, _I, i64, f64, f64, i64, i, i, _D, _D],
        "law_cr2_c": [i, i64, i, i, _D, _D, _D, _D, _D, _D, _D, _D, _D, _D, _U, _D],
        "law_pursue_c": [i64, i, _D, _L, i, i, _D, i, i, _I, _L, _D],
        "law_gaps_c": [i64, i, _D, _L, i, i, _I, _L, _D],
        "law_between_c": [i64, i, _D, _D, _L, i, _D, _D],
        "law_ratios_c": [i64, i, _D, _D],
        "law_sides_c": [i64, _I, _I, i64, _I, at, at, i, i, i, _U, _D],
        "law_place_c": [i64, _I, _I, i64, _I, at, at, i, i, _D, i, _D, _L, _D, _D],
        "law_nearby_c": [i64, i, _D, i, _I, i64, _D],
        "law_strays_c": [i, i, i64, i64, _I, at, i, _U, _D, _D],
        "law_destinations_c": [i, i, i64, i64, _I, at, i, _U, _D, _I, _D, _D],
        "law_cloud_c": [i64, i, _D, _I, _D, _D],
        "law_turn_c": [i64, i, i, _D, _I, _D, _D, _D],
        "law_gram8_c": [i64, i64, _I, at, i, at, i, _D, _D, _D, _D],
        "law_onto_c": [i64, i64, i, _I, at, i, at, i, _D, _D, _D, _D],
        "law_apart_from_c": [i64, i64, i64, _D, _D, _D],
    }.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, None
    for name, args, back in (
        ("law_pair_table_c", [i, i64, *source] + [_D] * 4 + [_I], at),
        ("law_pair_open_c", [at, i, i64, i, i, _I] + [_D] * 5, at),
        ("law_final_cells_c", [at], _D),
        ("law_zero_fit_c", [i64, i, i] + [_D] * 6, f64),
        ("law_open_c", [i64, i64, i, i, *source, i64] + [_D] * 8 + [_I], at),
        ("law_table_c", [at, i, i, i, f64, f64, f64, f64, f64] + [_D] * 5, i64),
        ("law_shapes_c", [i64, i, i, _D, _D, _I, _D, f64, i, _I, i, _D, f64, _D, _D], i),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, back


def release_scratch(lib):
    """Give buffers that no fit is using back to the system. Changes no result."""
    if lib is not None and hasattr(lib, "law_arena_trim_c"):
        lib.law_arena_trim_c()


def _lib(backend):
    if backend == "numpy":
        return None
    from ._backends import _load_cpp_lib
    lib = _load_cpp_lib()
    return lib if lib is not None and hasattr(lib, "law_open_c") else None


def _even(a):
    """Digits beyond 2^-40 dropped: next to 6144 that is the last digit of a double."""
    return (np.asarray(a, dtype=np.float64) + 6144.0) - 6144.0


def _even_counts(a):
    """The same relative to each value: 40 of the 53 bits are kept."""
    return ((np.ascontiguousarray(a, dtype=np.float64).view(np.int64) + 4096) & ~8191).view(np.float64)


class Counts:
    """Counts of some donors and genes, left where they were added up: rows and columns of an array, every row divided by its copies per molecule."""

    def __init__(self, source, rows=None, cols=None, per=None):
        source = np.asarray(source)
        self.source = source if source.dtype.name in ("uint8", "uint16", "uint32", "float64") and source.flags.c_contiguous else np.ascontiguousarray(source, dtype=np.float64)
        self.rows, self.cols = (np.arange(n) if a is None else np.ascontiguousarray(a, dtype=np.int64) for a, n in ((rows, source.shape[0]), (cols, source.shape[1])))
        self.per = np.ones(len(self.rows)) if per is None else np.ascontiguousarray(per, dtype=np.float64)
        self.shape = len(self.rows), len(self.cols)

    def dense(self):
        return _even_counts(self.source[np.ix_(self.rows, self.cols)].astype(np.float64) / self.per[:, None])

    def take(self, cols):
        return Counts(self.source, self.rows, self.cols[cols], self.per)

    def native(self):
        return self.source.ctypes.data_as(ctypes.c_void_p), self.source.itemsize, self.source.shape[1], _ptr(self.rows), _ptr(self.cols), _ptr(self.per)

    def totals(self, lib):
        """Of every gene: sum, sum of squares, and a sum that tells which donors have the counts."""
        D, G = self.shape
        if lib is not None:
            out = np.empty(G), np.empty(G), np.empty(G)
            lib.law_totals_c(D, G, *self.native(), *map(_ptr, out))
            return out
        C = self.dense()
        return C.sum(axis=0), (C * C).sum(axis=0), np.sqrt(np.arange(2.0, D + 2.0)) @ C


class _PairTable:
    """Finite-exposure molecule pairs, in canonical gene and donor order."""

    @classmethod
    def make(cls, st, k, rows, genes, copies, lib):
        c = Counts(st["C"][k], rows, genes, copies[rows])
        y2, yl = st["squares"](k)
        z, curvature = _cell_line(st, k, rows)
        entries = np.zeros(1, dtype=np.int64)
        obj = cls()
        obj.lib, obj.shape = lib, c.shape
        obj.address = lib.law_pair_table_c(*c.shape, *c.native(), _ptr(y2), _ptr(yl), _ptr(z), _ptr(curvature), _ptr(entries))
        if entries[0] < 0:
            return None  # the dense layout requires less storage
        if not obj.address:
            raise MemoryError("Could not reserve memory for the molecule-pair table.")
        obj.complete = entries[0] == c.shape[0] * c.shape[1]
        return obj

    def __del__(self):
        if getattr(self, "address", None):
            self.lib.law_pair_free_c(self.address)

    def prepare(self, X, q):
        D, G = self.shape
        self.turn = np.lexsort((*np.round(X, 9).T, np.zeros(D)))
        inv = np.empty(D, dtype=np.int64)
        inv[self.turn] = np.arange(D)
        u = np.ascontiguousarray(X / np.linalg.norm(X, axis=0))
        ok = np.empty(G, dtype=np.uint8)
        self.moments = np.empty((3, G))
        self.lib.law_pair_order_c(self.address, D, X.shape[1], q, _ptr(u), _ptr(inv), _ptr(ok), _ptr(self.moments))
        return np.flatnonzero(ok)

    def totals(self, lib):
        return self.moments

    def open(self, X, q, order):
        D, G = self.shape
        self.at = order
        Q = np.ascontiguousarray(np.linalg.pinv(X))
        # If each possible sum on the 2^-40 grid fits in 53 bits, its
        # arithmetic is exact in any order. Otherwise repeat the dense sum.
        grid = np.ldexp(X, 40)
        exact = D * np.max(np.abs(grid)) <= 2.0 ** 53 and np.array_equal(grid, np.rint(grid))
        live = None if exact else np.zeros((D, G))
        self.sums = np.zeros((len(order), X.shape[1]))
        self.n = np.empty(len(order))
        node = self.lib.law_pair_open_c(self.address, D, len(order), X.shape[1], q, _ptr(order), _ptr(X), _ptr(Q), _ptr(self.sums), _ptr(live), _ptr(self.n))
        if not node:
            raise MemoryError("Could not reserve memory for fitting molecule pairs.")
        if live is not None:
            try:
                self.sums = (X.T @ live)[:, order].T
            except BaseException:
                self.lib.law_close_c(node)
                raise
        return node

    def typical(self, coef, X):
        if self.complete:
            return coef @ X.mean(axis=0)
        return np.einsum("gi,ig->g", coef, self.sums.T) / self.n


# ---------------------------------------------------------------------------
# Fits of all genes of a node. Their state (coefficients, donor effects, most likely donor variance) is kept from call to call: every fit starts from the last.
# Results are in the order of `order`. Two versions: native, and the same steps in NumPy.
# ---------------------------------------------------------------------------
class Fits:
    def __init__(self, C, LL, X, q, off, wt, pc, order, lib):
        self.lib, self.shape, self.p, self.q, self.top = lib, (C.shape[0], len(order)), X.shape[1], q, None
        if isinstance(C, _PairTable):
            self.pairs = C  # the node borrows its observations
            self.node = C.open(X, q, order)
            return
        pair = pc if isinstance(pc, tuple) else (None, None)
        self.node = lib.law_open_c(
            *self.shape, self.p, q, *C.native(), C.shape[1], _ptr(LL), _ptr(X), _ptr(np.ascontiguousarray(np.linalg.pinv(X))), _ptr(off), _ptr(wt), _ptr(None if isinstance(pc, tuple) else pc), *map(_ptr, pair), _ptr(order))
        if not self.node:
            raise MemoryError("Isocline could not reserve memory for the fits of one cell state.")

    def close(self):
        if self.node:
            self.lib.law_close_c(self.node)
            self.node = None

    __del__ = close

    def final_variance(self, span, order, LL, coef, E, off, pc, wt, fwl=False):
        """Use the just-fitted counts, then retire the node. No more fits are possible.

        Robust scores read unrounded cell variances, unlike the fit. If they
        factor into one number per gene and per donor, expand them directly
        into the node's now-unused variance buffer. No view escapes its owner.
        """
        try:
            D, G = self.shape
            R, nu, ok = np.empty(G), np.empty(G), np.empty(G, dtype=np.uint8)
            fwl_buf = np.ones(G, dtype=np.float64) if fwl else None
            if isinstance(pc, tuple):
                address = self.lib.law_final_cells_c(self.node)
                if not address:
                    raise ValueError("Fitted cell variances expected.")
                cells = np.ctypeslib.as_array(address, shape=(G, D))
                np.multiply(pc[1][order, None], pc[0][None, :], out=cells)
                np.log1p(cells, out=cells)
                del cells
                pc = None
            a = [np.ascontiguousarray(x, dtype=np.float64) for x in (LL, coef, E)]
            off_c = None if off is None else np.ascontiguousarray(off, dtype=np.float64)
            pc_c  = None if pc is None else np.ascontiguousarray(pc, dtype=np.float64)
            wt_c  = None if wt is None else np.ascontiguousarray(wt, dtype=np.float64)
            self.lib.law_final_cr2_c(
                self.node, span, _ptr(order),
                *map(_ptr, (*a, off_c, pc_c, wt_c, R, nu, ok, fwl_buf)),
            )
            return R, nu, ok.astype(bool), fwl_buf
        finally:
            self.close()

    def shift(self, m, zero=None):
        """Sizes of the donors change by the factor exp(m); zero: what this takes from the tested coefficients."""
        self.lib.law_shift_c(self.node, _ptr(np.ascontiguousarray(m)), _ptr(None if zero is None else np.ascontiguousarray(zero)))

    def look(self, grid, every=1):
        """A first look: log likelihood of the genes (every `every`-th eight of them; 0 for others) at some log donor variances, near enough to learn from all genes."""
        x, A = np.empty(self.shape[1]), np.zeros((self.shape[1], len(grid)))
        self.lib.law_look_c(self.node, FIRST, *RANGE, len(grid), _ptr(grid), every, _ptr(x), _ptr(A))
        return A

    def fit(self, E, tol=1e-6):
        """Coefficients and the variance of the tested ones at one donor variance per gene."""
        coef, var = np.empty((self.shape[1], self.p)), np.empty(self.shape[1])
        self.lib.law_fit_c(self.node, _ptr(E), _ptr(coef), _ptr(var), None, None, None, 0, 0.0, None, float(tol))
        return coef, var

    def residuals(self, E, order, unit, samples, wide):
        """Standardised donor effects in steps of 1/16, gene order[g] (row) x sample unit[d] (column); and the largest factor by which the variance of the contrast would grow if one
        donor's effect had variance `wide` more, as far as its residual could not show it."""
        coef, var, lone = np.empty((self.shape[1], self.p)), np.empty(self.shape[1]), np.empty(self.shape[1])
        R = np.zeros((self.shape[1], samples), dtype=np.int8)
        self.lib.law_fit_c(self.node, _ptr(E), _ptr(coef), _ptr(var), _ptr(R), _ptr(np.ascontiguousarray(order, dtype=np.int64)), _ptr(np.ascontiguousarray(unit, dtype=np.int64)), samples, float(wide), _ptr(lone), 1e-6)
        return R, lone

    def offsets(self, E):
        """Median over genes of what every donor's log count differs by from its rate without donor effect, weighted by information."""
        m = np.empty(self.shape[0])
        self.lib.law_offsets_c(self.node, _ptr(E), _ptr(m))
        return m

    def apart(self, E, X, tol):
        """A gene that holds much of the information of a donor sets the donor's size, and then looks steady. So every gene is measured against the sizes that the other genes give: what a
        median changes by without the gene, less what the design X takes up (weighted by donor information), is added to the gene's log exposures. Below tol it is left out."""
        self.lib.law_apart_c(self.node, _ptr(E), _ptr(np.ascontiguousarray(X)), tol)

    def scores(self, E):
        """Where "no change" lies seen from every gene. One step away from it, the tested coefficients held at zero, the others at their best: what it does to the tested ones is their score over its
        information. If nothing changes its mean is zero and its variance the one returned, however few the molecules; an estimate from counts of 0 and 1 has neither. How far a gene is from the
        zero: twice the log likelihood it costs. The square of a score would take one molecule where a tenth was expected for a large effect."""
        b, v, far = np.empty((self.shape[1], self.q)), np.empty(self.shape[1]), np.empty(self.shape[1])
        first = self.top is None
        if first:
            self.top = np.empty(self.shape[1])  # log likelihood of every gene at its best, wherever the zero is
        self.lib.law_scores_c(self.node, _ptr(E), first, _ptr(self.top), _ptr(b), _ptr(v), _ptr(far))
        return b, v, far

    def table(self):
        """The marginal likelihood of every gene as a function of its donor variance, at POINTS points over the range where it matters: log variances; log likelihood, all
        coefficients integrated out, plus the log weight of a point; signed root of the likelihood ratio in units of the coefficient; coefficient (0 if several are
        tested together); variance."""
        free, out = self.shape[0] - self.p, [np.empty((self.shape[1], POINTS)) for _ in range(5)]
        self.again = self.lib.law_table_c(self.node, _nodes(free), EVERY, POINTS, *RANGE, *_steps(free), ROUGH, *map(_ptr, out))
        return out

    def odds(self, E, sizes, every):
        """How often single donors are far off, by size: learned from all donors of every `every`-th eight genes, each given the others, at donor variances E (some x genes) to average over."""
        out = np.empty(len(sizes))
        self.lib.law_odds_c(self.node, len(E), _ptr(np.ascontiguousarray(E)), len(sizes), _ptr(sizes), every, 1e-6, _ptr(out))
        return out

    def lone(self, E, sizes, odds):
        weight, grow = (np.empty((self.shape[1], len(sizes))) for _ in range(2))
        self.lib.law_lone_c(self.node, _ptr(E), len(sizes), _ptr(sizes), _ptr(odds), _ptr(weight), _ptr(grow))
        return weight, grow


FIRST = -2.0  # log donor variance from which the first look starts
EVERY = 2  # likelihood fits, with and without what is tested, at every second node
ROUGH = 0.2  # what the last terms of a polynomial may still change: log likelihood, or standard deviations of the coefficient


def _nodes(free):
    """Donor variances at which a gene is fitted; a polynomial through them gives the rest. The fewer donors, the longer the range."""
    return 13 if free < 20 else 9


def _steps(free):
    """Lengths over which a posterior of the log donor variance and the bells of its distribution vary."""
    return 1.15 * math.sqrt(2.0 / max(free, 1)), WIDTH / 1.5


class _FitsNumpy:
    def __init__(self, C, LL, X, q, off, wt, pc, order, lib=None):
        self.shape, self.X, self.p, self.q, self.top = (C.shape[0], len(order)), X, X.shape[1], q, None
        take = lambda a, fill: np.full(self.shape, fill) if a is None else _even(np.log1p(np.outer(a[0], a[1][order])) if isinstance(a, tuple) else a[:, order])
        self.C, self.l, self.wt, self.pc = C.take(order).dense(), LL[:, None] + take(off, 0.0), take(wt, 1.0), take(pc, 0.0)
        self.be = (np.linalg.pinv(X) @ (np.log(self.C + 0.5) - self.l)).T
        self.u, self.x = np.zeros(self.shape), np.full(self.shape[1], FIRST)

    def close(self):
        pass

    def shift(self, m, zero=None):
        self.l = self.l + m[:, None]
        if zero is None: self._look_cache = None
        if zero is not None:
            self.be[:, -self.q:] -= zero

    def _begin(self, ph, p, be):
        """Donor effects near their mode."""
        m = np.exp(np.minimum(self.l + self.X[:, :p] @ be[:, :p].T, 40.0))
        return ph * m / (1.0 + ph * m) * np.log((self.C + 0.5) / (m + 0.5))

    def _score(self, g, ph, p, be, u, firth):
        """Rates, information, score, inverse of its Cholesky factor, leverage and Newton step of the genes g."""
        X, C, wt = self.X[:, :p], self.C[:, g], self.wt[:, g]
        e = np.minimum(self.l[:, g] + u + X @ be[:, :p].T, 40.0)
        m = np.exp(e)
        v = 1.0 / (1.0 + ph * m)
        w = wt * v * m * (1.0 + 0.5 * ph * v ** 3 * np.maximum(1.0 - ph * m, 0.0))
        s = wt * v * (C - m + m * u - 0.5 * ph * m * v)
        A, L = np.einsum("di,dg,dj->gij", X, w, X), np.zeros((len(g), p, p))
        for i in range(p):
            for j in range(i + 1):
                r = A[:, i, j] + (np.maximum(1e-10, 1e-12 * A[:, i, i]) if i == j else 0.0) - np.sum(L[:, i, :j] * L[:, j, :j], axis=1)
                L[:, i, j] = np.where(r > 1e-12, np.sqrt(np.maximum(r, 1e-12)), 1e-6) if i == j else r / L[:, j, j]
        F = np.linalg.solve(L, np.broadcast_to(np.eye(p), L.shape))
        h = np.sum(np.einsum("gij,dj->gdi", F, X) ** 2, axis=2).T * w
        step = np.einsum("gki,gkj,gj->gi", F, F, (s + (0.5 * h * v * v if firth else 0.0)).T @ X)
        t = X @ step.T
        du = v * (ph * (C - m - m * t) - u)
        big = np.max(np.where(wt > 0.0, np.maximum(np.abs(t), np.abs(du)), 0.0), axis=0)
        gain = np.sum(wt * (du ** 2 / ph + (t + du) ** 2 * m), axis=0)
        return e, m, v, w, F, h, step, du, big, gain

    def _run(self, E, p, be, u, firth, maxit, tol):
        """Joint Newton steps for coefficients be and donor effects u, both updated in place; every gene stops on its own: the corrected fit when a step changes no log rate by tol,
        the likelihood fit when a step adds less than tol to twice the log likelihood. Returns the log likelihood where the last step leads (up to second order, with what the step does
        to the spread of the donor effects around their mode) and the inverse Cholesky factor of the information."""
        G = self.shape[1]
        ll, out, live, back, was = np.zeros(G), np.zeros((G, p, p)), np.arange(G), np.zeros((G, p)), np.zeros(G)
        for it in range(maxit):
            ph, b, a = E[None, live] + self.pc[:, live], be[live], u[:, live]
            e, m, v, w, F, h, step, du, big, gain = self._score(live, ph, p, b, a, firth)
            f = np.where(big <= 1.5, 1.0, 1.5 / np.maximum(big, 1e-300))
            f = np.where((np.sum(step * back[live], axis=1) < 0.0) & (2.0 * big > was[live]), 0.5, 1.0) * f  # to and fro without getting smaller: meet in the middle
            back[live], was[live] = step, big
            stop = ((big if firth else gain) < tol) | (it == maxit - 1)
            t, C = self.X[:, :p] @ step.T + du, self.C[:, live]
            now = np.sum(self.wt[:, live] * (C * e - m - 0.5 * (a ** 2 / ph - np.log(v)) + (C - m) * t - a * du / ph - 0.5 * (du ** 2 / ph + m * t ** 2 + (1.0 - v) * t * (1.0 + 0.5 * v * t))), axis=0)
            ll[live[stop]], out[live[stop]] = now[stop], F[stop]
            b[:, :p] += f[:, None] * step
            be[live], u[:, live] = b, a + f * du
            live = live[~stop]
            if live.size == 0:
                break
        return ll, out

    def _var(self, F):
        return np.exp(2.0 / self.q * np.sum(np.log(np.diagonal(F, axis1=1, axis2=2)[:, -self.q:]), axis=1))

    def _locate(self, tol):
        """Most likely log donor variance of every gene, by joint steps of coefficients, donor effects and log variance until none is larger than tol, and what tells where its
        likelihood lies."""
        G, (low, high) = self.shape[1], RANGE
        S1, fr, one, live = np.zeros(G), np.zeros(G), np.zeros(G), np.arange(G)
        cap, prev_s = np.full(G, 2.5), np.zeros(G)
        for it in range(25):
            E = np.exp(self.x[live])
            ph, u, wt = E[None] + self.pc[:, live], self.u[:, live], self.wt[:, live]
            _, m, v, w, _, h, step, du, big, _ = self._score(live, ph, self.p, self.be[live], u, True)
            f = np.where(big > 1.5, 1.5 / np.maximum(big, 1.5), 1.0)
            u = u + f * du
            self.be[live] += f[:, None] * step
            self.u[:, live] = u
            r, h = E * m * v, np.minimum(h, 1.0)
            a = np.sum(wt * (E * (u / ph) ** 2 - r * (1.0 - h) - r * v * u) - h * v * v * E * (u / ph), axis=0)
            S1[live], fr[live], one[live] = a, np.sum(wt * r * (1.0 - h), axis=0), np.sum(wt * (1.0 - h), axis=0)
            raw = a / np.maximum(np.sum(wt * r * r * (1.0 - h), axis=0), 1e-300)
            ap = np.abs(prev_s[live])
            osc = (raw * prev_s[live] < 0.0) & (np.abs(raw) > 0.5 * ap)
            cap[live] = np.where(osc, np.minimum(cap[live], ap) * 0.5, cap[live])
            s = np.clip(self.x[live] + np.clip(raw, -cap[live], cap[live]), low, high) - self.x[live]
            prev_s[live] = s
            go = np.maximum(np.abs(s), big) >= tol
            if it < 24:
                self.x[live[go]] += s[go]
            live = live[go]
            if live.size == 0:
                break
        t = np.clip(np.log(np.exp(np.clip(-(self.l + self.u + self.X @ self.be.T), -40.0, 690.0)) + self.pc), low, high + 1.0)
        on, tot = self.wt > 0.0, np.maximum(self.wt.sum(axis=0), 1e-300)
        free = np.maximum(on.sum(axis=0) - self.p, 1.0)
        q, E, mean = np.clip(fr / np.maximum(one, 1e-300), 1e-12, 1.0 - 1e-9), np.exp(self.x), np.sum(self.wt * t, axis=0) / tot
        s = E * (1.0 - q) / q
        sd = np.sqrt(np.maximum(np.sum(self.wt * t * t, axis=0) / tot - mean ** 2, 0.0))
        return {"s": s, "S": (E + s) * np.maximum(1.0 + S1 / (q * free), 1e-3), "free": free, "some": np.clip((on & (self.C > 0.0)).sum(axis=0) - self.p, 1.0, free), "values": np.exp(mean[:, None] + sd[:, None] * FOUR)}

    def look(self, grid, every=1):
        self.u, self.x = self._begin(math.exp(FIRST) + self.pc, self.p, self.be), np.full(self.shape[1], FIRST)
        r = self._locate(0.1)
        if every == 1: self._look_cache = r
        t = np.exp(grid)[None] + r["s"][:, None]
        return np.where((np.arange(self.shape[1]) // 8 % every == 0)[:, None], -0.5 * r["free"][:, None] * (np.log(t) + r["S"][:, None] / t), 0.0)

    def fit(self, E, tol=1e-6):
        F = self._run(E, self.p, self.be, self.u, True, 100, tol)[1]
        return self.be.copy(), self._var(F)

    def _state(self, E):
        """At a finished fit: rates, information, leverage, and the squared weight of a donor's score in what is tested, in units of its information."""
        ph = E[None] + self.pc
        _, m, _, w, F, h, *_ = self._score(np.arange(self.shape[1]), ph, self.p, self.be, self.u, True)
        return ph, m, w, h, np.sum(np.einsum("gij,dj->gdi", F, self.X)[:, :, -self.q:] ** 2, axis=2).T

    def residuals(self, E, order, unit, samples, wide):
        self.fit(E)
        ph, m, w, h, own = self._state(E)
        r = np.where(self.wt > 0.0, self.u / ph / np.sqrt(np.maximum(m / (1.0 + ph * m), 1e-300)), 0.0)
        R = np.zeros((self.shape[1], samples), dtype=np.int8)
        R[np.ix_(order, unit)] = np.rint(np.clip(16.0 * r, -127.0, 127.0)).T
        return R, np.max(w * w * own * wide / (1.0 + wide * np.where(1.0 - h > 1e-6, w * (1.0 - h), 0.0)), axis=0)

    def offsets(self, E):
        e = np.minimum(self.l + self.X @ self.be.T, 40.0)
        m, on = np.exp(e), self.C > 0.0
        return weighted_medians(np.where(on, np.log(np.where(on, self.C, 1.0)) - e, 0.0), np.where(on, self.wt * m / (1.0 + (E[None] + self.pc) * m), 0.0), None)

    def apart(self, E, X, tol):
        self._look_cache = None
        e = np.minimum(self.l + self.X @ self.be.T, 40.0)
        m, T, all_ = np.exp(e), np.zeros(self.shape), np.zeros(self.shape[0])
        for d in range(self.shape[0]):
            j = np.flatnonzero(self.C[d] > 0.0)
            y, w = np.log(self.C[d, j]) - e[d, j], self.wt[d, j] * m[d, j] / (1.0 + (E[j] + self.pc[d, j]) * m[d, j])
            all_[d] = w.sum()
            by, last = np.argsort(y, kind="stable"), len(j) - 1
            if last < 1:
                continue
            j, y, w = j[by], y[by], w[by]
            mid, c, k = weighted_median(y, w), np.cumsum(w), np.arange(last + 1)
            light = 2.0 * min(w[(y >= mid - tol) & (y < mid)].sum(), w[(y > mid) & (y <= mid + tol)].sum())
            if w.max() <= light:
                continue  # no gene can move it by more

            def first(at, side):  # the first value, this one left out, up to which the weight reaches `at` (or exceeds it)
                i = np.searchsorted(c, at, side)
                i = np.where(i >= k, np.maximum(np.searchsorted(c, at + w, side), k + 1), i)
                return y[np.where(i > last, np.where(k < last, last, last - 1), i)]

            half = 0.5 * (c[-1] - w)
            T[d, j] = np.where((half > 0.0) & (w > light), 0.5 * (first(half * (1.0 - 1e-12), "left") + first(half * (1.0 + 1e-12), "right")) - mid, 0.0)
        half = np.sqrt(all_)[:, None]
        Q = np.linalg.qr(half * X)[0]
        T -= X @ np.linalg.lstsq(half * X, Q @ (Q.T @ (half * T)), rcond=None)[0]
        self.l = self.l + np.where(np.max(np.abs(T), axis=0) > tol, T, 0.0)

    def scores(self, E):
        ph, be = E[None] + self.pc, self.be.copy()
        if self.top is None:
            self.top = self._run(E, self.p, self.be.copy(), self.u.copy(), False, 100, 1e-6)[0]
        be[:, -self.q:] = 0.0
        u = self._begin(ph, self.p - self.q, be)
        ll = self._run(E, self.p - self.q, be, u, False, 100, 1e-6)[0]
        _, _, _, _, F, _, step, *_ = self._score(np.arange(self.shape[1]), ph, self.p, be, u, False)
        return step[:, -self.q:], self._var(F), np.maximum(2.0 * (self.top - ll), 0.0)

    def _ends(self, r, nats=22.0):
        """Where -(free / 2) (y + S exp(-y)), y = log(E + s), lies within `nats` of its top."""
        low, high = RANGE
        a, b = np.log(math.exp(low) + r["s"]), np.log(math.exp(high) + r["s"])
        t = np.clip(np.log(r["S"]), a, b)
        k = r["S"] * np.exp(-t)
        z, go = 2.0 * nats / r["some"] + 1.0, np.ones(len(t), dtype=bool)
        for _ in range(30):
            step = np.where(go, (z + k * (np.exp(-z) - 1.0) - 2.0 * nats / r["some"]) / np.maximum(1.0 - k * np.exp(-z), 1e-9), 0.0)
            z, go = z - step, go & (np.abs(step) >= 1e-6)
        hi = np.where(t + z >= b, high, np.log(np.maximum(np.exp(t + z) - r["s"], math.exp(low))))
        z, go = np.ones(len(t)), np.ones(len(t), dtype=bool)
        for _ in range(60):
            new = np.where(go, np.log((2.0 * nats / r["free"] + z) / k + 1.0), z)
            z, go = new, go & (np.abs(new - z) >= 1e-6)
        return np.where((t <= a) | (t - z <= a), low, np.log(np.maximum(np.exp(t - z) - r["s"], math.exp(low)))), hi

    def table(self):
        (D, G), p, (low, high) = self.shape, self.p, RANGE
        N, (fine, flat) = _nodes(D - p), _steps(D - p)
        r = self._look_cache if self._look_cache is not None else self._locate(0.25)
        lo, hi = self._ends(r)
        out, todo, whole = [np.empty((G, POINTS)) for _ in range(5)], np.arange(G), self.__dict__.copy()
        for _ in range(3):  # N points, or twice as many, for genes whose polynomial does not follow the likelihood
            coarse = []
            for turn in range(10):
                for name in ("C", "l", "wt", "pc"):
                    setattr(self, name, whole[name][:, todo])
                self.shape, v4, a, z = (D, todo.size), r["values"][todo], lo[todo], hi[todo]
                x, ll, b, v, root, ends = self._nodes(N, whole["be"][todo].copy(), v4, a, z)
                # the likelihood goes on beyond an end, or part of the range is empty
                top, at, wide = ll.max(axis=1), np.arange(todo.size), np.maximum(0.5 * (z - a), 0.5)
                full = ll >= (top - 40.0)[:, None]
                first, last = np.maximum(np.argmax(full[:, 1:], axis=1), 0), N - 1 - np.argmax(full[:, -2::-1], axis=1)
                goal_ll = top - 36.0
                f1 = np.minimum(first + 1, N - 1)
                dl_lo = ll[at, f1] - ll[at, first]
                fr_lo = np.where((ll[at, f1] > goal_ll) & (dl_lo > 1e-12), np.clip((goal_ll - ll[at, first]) / np.where(dl_lo > 1e-12, dl_lo, 1.0), 0.0, 1.0), 0.0)
                cut_lo = x[at, first] + fr_lo * (x[at, f1] - x[at, first])
                l1 = np.maximum(last - 1, 0)
                dl_hi = ll[at, l1] - ll[at, last]
                fr_hi = np.where((ll[at, l1] > goal_ll) & (dl_hi > 1e-12), np.clip((goal_ll - ll[at, last]) / np.where(dl_hi > 1e-12, dl_hi, 1.0), 0.0, 1.0), 0.0)
                cut_hi = x[at, last] - fr_hi * (x[at, last] - x[at, l1])
                na = np.where(ll[:, 0] > top - 16.0, np.maximum(a - wide, low), np.where(first > 0, cut_lo, a))
                nz = np.where(ll[:, -1] > top - 16.0, np.minimum(z + wide, high), np.where(last < N - 1, cut_hi, z))
                redo = ((na != a) | (nz != z)) & (turn < 9)
                *new, left = _interpolated(x, ll, b, v, root, v4, a, z, ends, fine, flat)
                for o, n in zip(out, new):
                    o[todo[~redo]] = n[~redo]
                lo[todo[redo]], hi[todo[redo]] = na[redo], nz[redo]
                coarse.append(todo[~redo & (left > ROUGH)])
                todo = todo[redo]
                if todo.size == 0:
                    break
            todo, N = np.concatenate(coarse), 2 * N - 1
            if todo.size == 0:
                break
        self.__dict__.update(whole)
        return out

    def _nodes(self, N, be, v4, lo, hi):
        """The three fits at N Chebyshev points between lo and hi: corrected at all of them, likelihood fits with and without the tested columns at every EVERY-th."""
        p, q, G = self.p, self.q, self.shape[1]
        ends = [_coordinate(a[:, None], v4)[:, 0] for a in (lo, hi)]
        x = _positions(0.5 * (ends[0] + ends[1])[:, None] - 0.5 * (ends[1] - ends[0])[:, None] * np.cos(np.pi * np.arange(N) / (N - 1))[None], lo, hi, lambda x: _coordinate(x, v4))
        ll, b, v, root = np.empty((G, N)), np.empty((G, N)), np.empty((G, N)), np.empty((G, (N - 1) // EVERY + 1))
        db = du = nb = nb_ = nu = nu_ = 0.0  # what the likelihood fits differ by from the corrected one
        ahead = lambda k, step: np.minimum((x[:, k] - x[:, k - step]) / np.maximum(x[:, k - step] - x[:, k - 2 * step], 1e-9), 2.0) if k >= 2 * step else np.zeros(G)
        for k in range(N):
            E = np.exp(x[:, k])
            if k == 0:
                u = self._begin(E[None] + self.pc, p, be)
                b_, u_ = be, u
            else:
                f = ahead(k, 1)
                be, b_, u, u_ = be + f[:, None] * (be - b_), be, u + f * (u - u_), u
            be, u = be.copy(), u.copy()
            l, F = self._run(E, p, be, u, True, 60, 1e-2)
            ll[:, k], v[:, k], b[:, k] = l - np.sum(np.log(1.0 / np.diagonal(F, axis1=1, axis2=2)), axis=1), self._var(F), be[:, -1] if q == 1 else 0.0
            if k % EVERY:
                continue
            b1, u1 = (be.copy(), u.copy()) if k == 0 else (be + db, u + du)
            l1 = self._run(E, p, b1, u1, False, 60, 1e-3)[0]
            db, du, l0 = b1 - be, u1 - u, np.zeros(G)
            if p > q:
                if k == 0:
                    b0, u0 = be.copy(), self._begin(E[None] + self.pc, p - q, be)
                else:
                    f = ahead(k, EVERY)
                    nb, nb_, nu, nu_ = nb + f[:, None] * (nb - nb_), nb, nu + f * (nu - nu_), nu
                    b0, u0 = be + nb, u + nu
                l0 = self._run(E, p - q, b0, u0, False, 60, 1e-3)[0]
                nb, nu = b0 - be, u0 - u
                if k == 0:
                    nb_, nu_ = nb, nu
            root[:, k // EVERY] = np.where((q == 1) & (b1[:, -1] < 0.0), -1.0, 1.0) * np.sqrt(np.maximum(2.0 * (l1 - l0), 0.0) * v[:, k]) - b[:, k]
        return x, ll, b, v, root, ends

    def odds(self, E, sizes, every):
        some, L, keep = np.flatnonzero(np.arange(self.shape[1]) // 8 % every == 0), 0.0, (self.be, self.u)
        for v in E:
            self.be, self.u = keep[0].copy(), keep[1].copy()
            self._run(v, self.p, self.be, self.u, True, 100, 1e-3)
            ph, m, w, h, _ = self._state(v)
            h = np.minimum(h, 1.0)
            see, by = (1.0 - h > 1e-6) & (w > 0.0), h / np.maximum(1.0 - h, 1e-12) / np.maximum(w, 1e-300)
            e = self.l + self.X @ self.be.T - np.clip(by * self.wt * (self.C - m), -20.0, 20.0)
            one, u = _marginal(self.C, e, ph + by)
            for j, s in enumerate(sizes):
                ll, u = _marginal(self.C, e, ph + by + s, u)
                more = np.exp(np.where(see, np.clip(ll - one, -300.0, 300.0), 0.0)) / len(E)
                L = L + more[:, :, None] * (np.arange(len(sizes)) == j)
        self.be, self.u = keep
        L = np.maximum(L[:, some].reshape(-1, len(sizes)), 1e-35)
        start = np.r_[1.0 - len(sizes) * 1e-4, np.full(len(sizes), 1e-4)]
        return _most_likely(np.column_stack([np.ones(len(L)), L]), 1e-6, start, 1.0)[1:]

    def lone(self, E, sizes, odds):
        self.fit(E)
        ph, m, w, h, own = self._state(E)
        seen, r, weight, grow = np.where(1.0 - h > 1e-6, w * (1.0 - h), 0.0), self.wt * (self.C - m), [], []
        for s, o in zip(sizes, odds):
            q = 1.0 + s * seen
            by = np.where(w > 0.0, w * w * own * s / q, 0.0)
            like = np.where(seen > 0.0, np.exp(np.minimum(0.5 * (r * r * s / q - np.log(q)), 0.0)), 1.0)
            weight.append(np.sum(np.where(by > 1.0, o * like, 0.0), axis=0))
            grow.append(np.max(np.where(by > 1.0, by, 0.0), axis=0))
        return np.stack(weight, axis=1), np.stack(grow, axis=1)


FOUR = np.array([[-1.3767, -0.3246, 0.3246, 1.3767]])  # four equally likely values that stand for a normal distribution


def _coordinate(x, v4):
    """Coordinate in which the likelihood of a gene is smooth: mean of log(E + s) over four values s that stand for its donors' counting variances."""
    return np.mean(np.log(np.exp(x)[:, :, None] + v4[:, None, :]), axis=2)


def _positions(goal, lo, hi, at):
    """Where the rising function `at` takes the values `goal`, between lo and hi."""
    a, b = np.broadcast_to(lo[:, None], goal.shape).copy(), np.broadcast_to(hi[:, None], goal.shape).copy()
    for _ in range(60):
        m = 0.5 * (a + b)
        up = at(m) > goal
        a, b = np.where(up, a, m), np.where(up, m, b)
    m = 0.5 * (a + b)
    m[:, 0], m[:, -1] = lo, hi
    return m


def _interpolated(x, ll, b, v, root, v4, lo, hi, ends, fine, flat):
    """Values at POINTS points, evenly spaced in coordinate / fine + log variance / flat, of the polynomials through the fits at the nodes; and how much their last two terms still
    change: log likelihood, or root of the likelihood ratio in standard deviations at the top."""
    at = lambda x: _coordinate(x, v4) / fine + x / flat
    first, last = (at(a[:, None]) for a in (lo, hi))
    new = _positions(first + (last - first) * np.linspace(0.0, 1.0, POINTS)[None], lo, hi, at)
    y, ex = _coordinate(new, v4), np.exp(new)[:, :, None]
    mid, half = 0.5 * (ends[0] + ends[1])[:, None], 0.5 * (ends[1] - ends[0])[:, None]
    t = np.clip((y - mid) / np.maximum(half, 1e-300), -1.0, 1.0)

    def terms(F):
        n = F.shape[1]
        return np.linalg.solve(np.polynomial.chebyshev.chebvander(-np.cos(np.pi * np.arange(n) / (n - 1)), n - 1), F.T).T

    through = lambda c: np.einsum("gkn,gn->gk", np.polynomial.chebyshev.chebvander(t, c.shape[1] - 1), c)
    slope, N = np.mean(ex / (ex + v4[:, None, :]), axis=2), ll.shape[1]
    cl, cr, coef = terms(ll), terms(root), through(terms(b))
    left = np.maximum(np.sum(np.abs(cl[:, -2:]), axis=1), np.sum(np.abs(cr[:, -2:]), axis=1) / np.sqrt(v[np.arange(len(v)), np.argmax(ll, axis=1)]))
    lv = through(terms(np.log(v) - (mid - np.cos(np.pi * np.arange(N) / (N - 1))[None] * half)))
    return new, through(cl) - np.log(slope / fine + 1.0 / flat), through(cr) + coef, coef, np.exp(lv + y), left


def _marginal(c, e, f, u=None):
    """Log likelihood of counts c with log rate e plus a normal effect of variance f, integrated out by Laplace's method (constants left out), and the effect at the mode; u: where to start."""
    m0 = np.exp(np.clip(e, -700.0, 40.0))
    u, live = f * m0 / (1.0 + f * m0) * np.log((c + 0.5) / (m0 + 0.5)) if u is None else u, 1.0
    for _ in range(40):
        m = m0 * np.exp(np.clip(u, -40.0, 40.0))
        s = live * np.clip((u - f * (c - m)) / (1.0 + f * m), -3.0, 3.0)
        u = u - s
        live = np.where(np.abs(s) > 1e-2, live, 0.0)
        if not np.any(live):
            break
    m = m0 * np.exp(np.clip(u, -40.0, 40.0))
    return c * (e + u) - m - 0.5 * (u * u / f + np.log1p(f * m)), u


# ---------------------------------------------------------------------------
# What genes have in common
# ---------------------------------------------------------------------------
def neighbours(like):
    """Genes in bins of equal rank by the property `like`, None: all in one (genes with the same value share a bin), and for every window the weight of a gene of
    any bin for every other bin: first all genes alike, then triangles that span a part of all genes at half height, reflected at both ends. Returns the order of
    the genes, the bin of every gene in that order, and the weights."""
    if like is None:
        return None, np.zeros(1, dtype=np.int64), np.ones((1, 1, 1))
    G, like = len(like), np.round(like, 10)
    order = np.argsort(like, kind="stable")
    first = np.r_[0, np.flatnonzero(np.diff(like[order])) + 1, G]
    rank = np.repeat(0.5 * (first[1:] + first[:-1]), np.diff(first))  # middle rank of the genes with the same value
    _, b = np.unique(np.minimum((rank * (BINS / G)).astype(np.int64), BINS - 1), return_inverse=True)
    at = np.bincount(b, weights=rank) / np.bincount(b)
    W = [np.ones((len(at), len(at)))]
    for width in WINDOWS * G:
        W.append(sum(np.maximum(1.0 - np.abs(d) / width, 0.0) for d in (at[:, None] - at[None], at[:, None] + at[None], 2.0 * G - at[:, None] - at[None])))
    return order, b.ravel().astype(np.int64), np.ascontiguousarray(W)


def _step(p, R, H, weight, extra):
    """One Newton step for the log of the shares p, none changing by more than a factor e^2 at once or falling below what the extra genes give it; and the log likelihood it
    should gain, infinite if it was cut short. R, H: sums over genes of total weight `weight` of posterior shares and their products."""
    n, total = len(p), weight + len(p) * extra
    grad = R + extra - total * p
    y = np.linalg.solve(H + np.eye(n) * extra, grad)
    big = np.max(np.abs(y))
    p = np.maximum(p * np.exp(y * min(1.0, 2.0 / max(big, 1e-300))), extra / total)
    return p / p.sum(), np.inf if big > 2.0 else 0.5 * grad @ y


def _most_likely(L, tol, start=None, extra=None):
    """Shares of n kinds that make genes most likely. L: genes x kinds, likelihoods. `extra` more genes of every kind (None: one gene, shared evenly among all) make the problem
    strictly concave: it has one solution. Newton steps from the shares `start` or, after five rounds of EM, from even ones, until one should gain less than tol of
    log likelihood."""
    (G, n), p = L.shape, start
    extra = 1.0 / n if extra is None else extra
    if start is None:
        p = np.full(n, 1.0 / n)
        for _ in range(5):
            p = (np.sum(L * p / (L @ p)[:, None], axis=0) + extra) / (G + n * extra)
    for _ in range(200):
        r = L * p / (L @ p)[:, None]
        p, gain = _step(p, r.sum(axis=0), r.T @ r, G, extra)
        if gain < tol:
            break
    return p


def _expected(A, x, rho):
    w = np.exp(A - A.max(axis=1, keepdims=True)) * rho
    return (w * x).sum(axis=1) / w.sum(axis=1)



def _inv_trigamma_scalar(target_var):
    lh = math.log(1.0 / math.sqrt(target_var) + 1.0 / target_var)
    for _ in range(15):
        hv = math.exp(lh)
        lh -= (float(special.polygamma(1, hv)) - target_var) / (hv * float(special.polygamma(2, hv)))
    return float(math.exp(lh))


_H_MIN_BELL = _inv_trigamma_scalar(float((LOG_VAR[-1] - LOG_VAR[0]) ** 2))
_H_MAX_BELL = _inv_trigamma_scalar(float((0.25 * WIDTH) ** 2))


def _shapes_npmle(A, x, like, lib, tol=1e-6):
    """Distribution of the log donor variance of every gene, as shares of bells (LOG_VAR, WIDTH), learned from genes near it in the property `like` (None: from all
    alike): from what donors of one arm differ by (A, log likelihood of every gene at its points x, all coefficients integrated out), so genes that change do not
    look variable. How near: windows count by how well they predict every bin of genes from the genes around it, its own left out. Returns the learned density at
    every gene's points, the window that counts most, and the expected log donor variance.

    Bins next to each other want nearly the same shares: sums over the genes of every bin, taken at one point, give the shares of one bin after the other by one
    Newton step from there. A step that gains g over genes of total weight t leaves about g^2 / t to gain: where that is more than `left`, the sums are taken anew
    where the step led."""
    (G, K), J = A.shape, len(LOG_VAR)
    order, b, W = neighbours(like)
    if like is None:
        order, b = np.arange(G), np.zeros(G, dtype=np.int64)
    B, rho = W.shape[1], np.empty((G, K))
    if lib is not None:
        x, mean = np.ascontiguousarray(x), np.empty(G)
        window = lib.law_shapes_c(G, K, J, _ptr(A), _ptr(x), _ptr(order), _ptr(LOG_VAR), WIDTH, B, _ptr(b), len(W), _ptr(W), tol, _ptr(rho), _ptr(mean))
        return rho, window, mean
    given, A, x = (A, x), A[order], x[order]
    H = np.exp(-0.5 * ((x[:, None, :] - LOG_VAR[None, :, None]) / WIDTH) ** 2)
    L = np.maximum(np.einsum("gk,gjk->gj", np.exp(A - A.max(axis=1, keepdims=True)), H), 1e-35)
    common = _most_likely(L, tol)
    if len(W) == 1:
        rho[order] = np.einsum("j,gjk->gk", common, H)
        return rho, 0, _expected(*given, rho)
    first, size, parts = np.searchsorted(b, np.arange(B + 1)), np.bincount(b, minlength=B), (B + 7) // 8

    def learn(v, own, point, row, left):
        """Shares of every bin, and where every part of eight bins was last expanded."""
        V, out, point = W[v], np.empty((B, J)), point.copy()
        for part in range(parts):
            if part % row:
                point[part] = point[part - 1]
            m, hi, R, S = point[part], min(8 * part + 8, B), np.zeros((B, J)), np.zeros((B, J, J))
            known = False
            for c in range(8 * part, hi):
                a = V[c].copy()
                if not own:
                    a[c] = 0.0
                weight, out[c] = a @ size, m
                for _ in range(200):
                    if not known:
                        for i in np.flatnonzero(np.any(V[c:hi] > 0.0, axis=0)):
                            r = L[first[i]:first[i + 1]] * m
                            r /= r.sum(axis=1, keepdims=True)
                            R[i], S[i] = r.sum(axis=0), r.T @ r
                    known = True
                    if weight <= 0.0:
                        out[c] = m
                        break
                    out[c], gain = _step(m, a @ R, np.einsum("i,ijk->jk", a, S), weight, weight / (J * G))
                    if gain * gain <= left * weight:
                        break
                    m, known = out[c].copy(), False
            point[part] = m
        return out, point

    start, score, points = np.tile(common, (parts, 1)), np.empty(len(W)), []
    for v in range(len(W)):  # from the widest window on
        p, point = learn(v, False, points[-1] if v > 1 else start, 4 if v == 1 else 1, 2e-4)
        points.append(point)
        score[v] = np.log(np.sum(L * p[b], axis=1)).sum()
    weight = np.exp(score - score.max())
    use = np.flatnonzero(weight >= 1e-3)
    rho[order] = np.einsum("gj,gjk->gk", (sum(weight[v] * learn(v, True, points[v], 1, 2e-7)[0] for v in use) / weight[use].sum())[b], H)
    return rho, int(np.argmax(score)), _expected(*given, rho)


def _shapes(A, x, like, lib, tol=1e-6):
    rho_np, window, mean_np = _shapes_npmle(A, x, like, lib, tol=tol)
    G_s, K_x = A.shape
    if like is None or G_s < 2 or K_x < 2:
        return rho_np, window, mean_np

    A_ev, x_ev, like_ev = _even(A), _even(x), _even(np.asarray(like, dtype=np.float64))
    ord_l, b_bin, W_win = neighbours(like_ev)
    B_n = W_win.shape[1]
    J_lv = len(LOG_VAR)
    if len(W_win) <= 1 or B_n < 2:
        return rho_np, window, mean_np

    # 1. Exact posterior-precision-excess weighted monotone PAV trend (0 weight on uninformative 0/1-read genes):
    Amx = A_ev.max(axis=1, keepdims=True)
    w_lik = np.exp(np.maximum(A_ev - Amx, -700.0))
    rho_np_ev = np.maximum(_even_counts(rho_np), 1e-300)
    w_post = w_lik * rho_np_ev
    w_post /= np.maximum(w_post.sum(axis=1, keepdims=True), 1e-300)
    x_hat = _even(mean_np)
    v_post = np.maximum((w_post * ((x_ev - x_hat[:, None]) ** 2)).sum(axis=1), 1e-6)
    w_pr = rho_np_ev / np.maximum(rho_np_ev.sum(axis=1, keepdims=True), 1e-300)
    m_pr = (w_pr * x_ev).sum(axis=1, keepdims=True)
    v_prior = np.maximum((w_pr * ((x_ev - m_pr) ** 2)).sum(axis=1), 1e-6)
    info_g = np.minimum(np.maximum(1.0 / v_post - 1.0 / v_prior, 0.0), 1.0 / (WIDTH * WIDTH))

    if not (float(info_g.sum()) > 0.0):
        return rho_np, window, mean_np

    V_k = W_win[window]
    info_ord = info_g[ord_l]
    num_c = np.bincount(b_bin, weights=info_ord * x_hat[ord_l], minlength=B_n)
    den_c = np.bincount(b_bin, weights=info_ord, minlength=B_n)
    win_den = V_k @ den_c
    tr_raw = np.where(win_den > 0.0, (V_k @ num_c) / np.maximum(win_den, 1e-300), float(np.sum(info_g * x_hat) / info_g.sum()))

    stk_v, stk_w, stk_n = [], [], []
    for bv, bw in zip(tr_raw, win_den):
        v_c, w_c, n_c = float(bv), float(bw), 1
        while stk_v and stk_v[-1] < v_c:
            vp, wp, np_ = stk_v.pop(), stk_w.pop(), stk_n.pop()
            tot_w = wp + w_c
            v_c = (vp * wp + v_c * w_c) / tot_w if tot_w > 0.0 else 0.5 * (vp + v_c)
            w_c = tot_w
            n_c += np_
        stk_v.append(v_c); stk_w.append(w_c); stk_n.append(n_c)
    tr_bin = np.repeat(stk_v, stk_n)
    trend = np.empty(G_s, dtype=np.float64)
    trend[ord_l] = tr_bin[b_bin]
    _, inv_t, cnt_t = np.unique(like_ev, return_inverse=True, return_counts=True)
    trend = _even(np.bincount(inv_t, weights=trend)[inv_t] / cnt_t[inv_t])

    if lib is not None and hasattr(lib, "law_smyth_poe_c") and J_lv <= 64 and K_x <= 128:
        can_g = np.ascontiguousarray(np.lexsort((A_ev[:, -1], A_ev[:, 0], like_ev)), dtype=np.int64)
        lh_grid = np.ascontiguousarray(np.linspace(math.log(_H_MIN_BELL), math.log(_H_MAX_BELL), J_lv), dtype=np.float64)
        hv_grid = np.ascontiguousarray(np.exp(lh_grid), dtype=np.float64)
        ch_grid = np.ascontiguousarray(special.digamma(hv_grid) - lh_grid, dtype=np.float64)
        out_ll = np.empty(J_lv, dtype=np.float64)
        out_tau, out_lh, out_h, out_ch = np.empty(1), np.empty(1), np.empty(1), np.empty(1)
        rho_mix = np.empty((G_s, K_x), dtype=np.float64)
        lib.law_smyth_poe_c(
            G_s, K_x, J_lv,
            _ptr(np.ascontiguousarray(w_lik, dtype=np.float64)),
            _ptr(np.ascontiguousarray(x_ev, dtype=np.float64)),
            _ptr(np.ascontiguousarray(rho_np_ev, dtype=np.float64)),
            _ptr(np.ascontiguousarray(LOG_VAR, dtype=np.float64)),
            _ptr(np.ascontiguousarray(trend, dtype=np.float64)),
            _ptr(can_g), _ptr(lh_grid), _ptr(hv_grid), _ptr(ch_grid),
            float(WIDTH), _ptr(out_ll), _ptr(out_tau), _ptr(out_lh), _ptr(out_h), _ptr(out_ch), _ptr(rho_mix),
        )
        rho_mix = _even_counts(rho_mix)
        return rho_mix, window, _expected(A, x, rho_mix)

    # 2. L3-cache-chunked bell convolution `L_bell` (<= 8 MiB temp, zero 100 MiB 3D tensor!):
    L_bell = np.empty((G_s, J_lv), dtype=np.float64)
    inv_w = 1.0 / WIDTH
    _BLK = 2048
    for g0 in range(0, G_s, _BLK):
        g1 = min(g0 + _BLK, G_s)
        z_blk = (x_ev[g0:g1, None, :] - LOG_VAR[None, :, None]) * inv_w
        H_blk = np.exp(-0.5 * (z_blk * z_blk))
        L_bell[g0:g1] = np.maximum(np.einsum("gk,gjk->gj", w_lik[g0:g1], H_blk), 1e-300)
    L_np = np.maximum((w_lik * _even(rho_np)).sum(axis=1), 1e-300)

    dx_lv = LOG_VAR[None, :] - trend[:, None]
    edx_lv = np.exp(np.clip(-dx_lv, -60.0, 60.0))
    can_g = np.lexsort((A_ev[:, -1], A_ev[:, 0], like_ev))
    lh_grid = np.linspace(math.log(_H_MIN_BELL), math.log(_H_MAX_BELL), J_lv)
    ll_grid = np.empty(J_lv, dtype=np.float64)
    for m_i, lh in enumerate(lh_grid):
        hv = math.exp(float(lh))
        c_h = float(special.digamma(hv)) - float(lh)
        log_th = -hv * ((dx_lv - c_h) + math.exp(c_h) * edx_lv)
        th_m = np.exp(np.maximum(log_th - log_th.max(axis=1, keepdims=True), -700.0))
        th_m /= th_m.sum(axis=1, keepdims=True)
        L_s = np.maximum(np.sum(L_bell * th_m, axis=1), 1e-300)
        ll_grid[m_i] = float(np.sum(np.log(0.5 * (L_s + L_np))[can_g]))

    wh_grid = np.exp(np.maximum(ll_grid - ll_grid.max(), -700.0))
    wh_grid /= wh_grid.sum()
    lh_opt = float(wh_grid @ lh_grid)
    h = math.exp(lh_opt)
    c_h = float(special.digamma(h)) - lh_opt
    log_th_opt = -h * ((dx_lv - c_h) + math.exp(c_h) * edx_lv)
    th_sl = np.exp(np.maximum(log_th_opt - log_th_opt.max(axis=1, keepdims=True), -700.0))
    th_sl /= th_sl.sum(axis=1, keepdims=True)

    L_sf = np.maximum(np.sum(L_bell * th_sl, axis=1), 1e-300)
    tau = float(np.mean((L_sf / np.maximum(L_sf + L_np, 1e-300))[can_g]))

    # 3. L3-cache-chunked two-sided Smyth log-linear pooling (PoE) + smooth right-tail outlier guard:
    sig_tot = math.sqrt(float(special.polygamma(1, h)) + WIDTH * WIDTH)
    rho_mix = np.empty((G_s, K_x), dtype=np.float64)
    for g0 in range(0, G_s, _BLK):
        g1 = min(g0 + _BLK, G_s)
        z_blk = (x_ev[g0:g1, None, :] - LOG_VAR[None, :, None]) * inv_w
        H_blk = np.exp(-0.5 * (z_blk * z_blk))
        rho_sl = np.einsum("gj,gjk->gk", th_sl[g0:g1], H_blk)
        rnp = rho_np_ev[g0:g1]
        rho_sl_n = np.maximum(rho_sl / np.maximum(rho_sl.max(axis=1, keepdims=True), 1e-300), 1e-300)
        rho_np_n = np.maximum(rnp / np.maximum(rnp.max(axis=1, keepdims=True), 1e-300), 1e-300)
        log_poe = tau * np.log(rho_sl_n) + (1.0 - tau) * np.log(rho_np_n)
        log_poe -= log_poe.max(axis=1, keepdims=True)
        rho_poe_n = np.exp(np.maximum(log_poe, -700.0))
        phi_r = special.ndtr((x_ev[g0:g1] - (trend[g0:g1] + c_h)[:, None]) / sig_tot)
        phi_r2 = phi_r * phi_r
        w_guard = (1.0 - tau) * (phi_r2 * phi_r2)
        rho_scale = np.maximum(rnp.max(axis=1, keepdims=True), 1e-300)
        rho_mix[g0:g1] = np.maximum(((1.0 - w_guard) * rho_poe_n + w_guard * rho_np_n) * rho_scale, 1e-300)
    rho_mix = _even_counts(rho_mix)
    return rho_mix, window, _expected(A, x, rho_mix)


def _zero(b, var, far, E, s2, lib):
    """Zero of a contrast: the most likely centre of the effects b (genes x coefficients), var their variance, if they are normal around it with variances s2 in units of the donor variance and
    unknown shares, reached uphill from 0. far: how far every gene is from 0 (see Fits.scores); from there distances change as those of normal numbers. Where many genes do not change,
    they decide; where all change a little, all do."""
    small, c = 1e-4 * math.sqrt(np.median(var)), np.zeros(b.shape[1])
    if lib is not None:
        b = np.ascontiguousarray(b)
        lib.law_zero_c(*b.shape, len(s2), _ptr(b), _ptr(var), _ptr(far), _ptr(E), _ptr(s2), 1e-2, small, _ptr(c))
        return c
    t, pi, high, start, step, cut = var[:, None] + s2[None] * E[:, None], None, -np.inf, c, 0.0, False
    for _ in range(200):
        d = b - c
        L = -0.5 * (np.maximum(far * var + np.sum(c * (c - 2.0 * b), axis=1), 0.0)[:, None] / t + b.shape[1] * np.log(t))
        top = L.max(axis=1, keepdims=True)
        L = np.maximum(np.exp(L - top), 1e-35)
        pi = _most_likely(L, 1e-2, pi)
        if len(pi) > 1 and pi[0] < 0.5:
            rest = float(pi[1:].sum())
            pi = pi.copy()
            pi[0] = 0.5
            pi[1:] = pi[1:] * (0.5 / rest) if rest > 0.0 else 0.5 / (len(pi) - 1)
        now = float(np.sum(top[:, 0] + np.log(L @ pi)))
        if now < high - 1e-2:  # a step that went down: half of it
            step = 0.5 * step
            if np.max(np.abs(step)) < small:
                return start
            c, cut = start + step, True
            continue
        if cut and now <= high + 1e-2:  # down at first, then nothing to gain: this is the top
            return start
        high, start, cut = now, c, False
        r = L * pi / (L @ pi)[:, None]
        one, two = np.sum(r / t, axis=1)[:, None], np.sum(r / t ** 2, axis=1)[:, None]
        step = np.sum(one * d, axis=0) / np.maximum(np.sum(one - (two - one ** 2) * d * d, axis=0), 0.1 * one.sum())  # Newton; at most ten times the step of EM
        c = c + step
        if np.max(np.abs(step)) < small:
            break
    return c

def _effects(A, bt, v, x, rho, s2, q, lib, tol=1e-6):
    """Shares of the effect sizes (variance s2 in units of the donor variance) under which all genes are most likely, given the density rho of the log donor variance
    at every gene's points x. bt, v: observed effect and its variance there. Returns the shares and the log likelihood."""
    if lib is not None:
        pi, ll = np.empty(len(s2)), np.empty(1)
        lib.law_effects_c(*A.shape, len(s2), q, _ptr(A), _ptr(bt), _ptr(v), _ptr(x), _ptr(s2), _ptr(rho), tol, _ptr(pi), _ptr(ll))
        return pi, float(ll[0])
    w, t = np.exp(A - A.max(axis=1, keepdims=True)) * rho, v[:, None, :] + s2[None, :, None] * np.exp(x)[:, None, :]
    l = -0.5 * (bt[:, None, :] ** 2 / t + q * np.log(t))
    shift = np.max(np.where(w[:, None, :] > 0.0, l, -np.inf), axis=(1, 2))
    shift = np.where(np.isfinite(shift), shift, 0.0)
    L = np.einsum("gk,gmk->gm", w, np.exp(np.maximum(np.minimum(l - shift[:, None, None], 0.0), -700.0)))
    best = np.maximum(L.max(axis=1), 1e-300)
    L = np.maximum(L / best[:, None], 1e-35)
    pi = _most_likely(L, tol)
    return pi, float(np.log(L @ pi).sum() + np.log(best).sum() + shift.sum())


def noise_tail(dims, sizes, df=None):
    """P(|noise| > size) for standard normal (df is None/inf) or Student-t / F(dims, df) noise in `dims` dimensions."""
    if df is not None and np.isfinite(df) and df < 1e5:
        z2 = np.asarray(sizes, dtype=np.float64) ** 2
        return np.ascontiguousarray(np.maximum(special.betainc(0.5 * df, 0.5 * dims, df / (df + z2)), 1e-320))
    z2 = 0.5 * np.asarray(sizes, dtype=np.float64) ** 2
    return np.ascontiguousarray(np.maximum(special.erfc(np.sqrt(z2)) if dims == 1 else special.gammaincc(0.5 * dims, z2), 1e-320))


def _tail_at(tab, z):
    z_arr = np.asarray(z, dtype=np.float64)
    nz = len(tab)
    x = np.maximum(z_arr, 0.0) * ((nz - 1) / ZMAX)
    xc = np.minimum(x, nz - 1.000001)
    i = xc.astype(int)
    out = tab[i] + (xc - i) * (tab[i + 1] - tab[i])
    t_end = float(tab[-1])
    if t_end > 1e-295 and nz >= 3 and float(tab[-2]) > t_end:
        over = x >= (nz - 1)
        if np.any(over):
            slope = math.log(float(tab[-2]) / t_end) / math.log((nz - 1) / (nz - 2))
            out = np.where(over, np.maximum(1e-300, t_end * np.power(np.maximum(z_arr / ZMAX, 1.0), -slope)), out)
    return out


def _inv_tail_at(tab, p):
    p_arr = np.asarray(p, dtype=np.float64)
    out = np.interp(p_arr, tab[::-1], ZFINE[::-1])
    t_end = float(tab[-1])
    nz = len(tab)
    if t_end > 1e-295 and nz >= 3 and float(tab[-2]) > t_end:
        under = p_arr < t_end
        if np.any(under):
            slope = math.log(float(tab[-2]) / t_end) / math.log((nz - 1) / (nz - 2))
            out = np.where(under, ZMAX * np.power(t_end / np.maximum(p_arr, 1e-300), 1.0 / slope), out)
    return out


def _excess2(m, s2, delta):
    s = np.sqrt(np.maximum(s2, 1e-300))
    out = 0.0
    for a in (m - delta, -m - delta):
        z = a / s
        out = out + (a * a + s2) * special.ndtr(z) + a * s * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return np.where(s2 > 0.0, out, np.maximum(np.abs(m) - delta, 0.0) ** 2)


def _evidence(A, bt, b, v, x2, s2, q, pi, rho, c0, delta, tail, lib, odd, order, ref_tail=None):
    """Evidence and null probability at the observed effects and along a grid of effects; root evidence at given noise sizes; posterior summaries. odd: (genes x sizes) probability that a
    donor is off without showing it, and the factor by which that adds to the variance of the contrast. order: row of every gene in what is returned."""
    (G, K), M, J, Z = A.shape, len(s2), len(EFFECTS), len(NOISE)
    e0, p0, E, lP, rE, summ = np.empty(G), np.empty(G), *(np.empty((G, n), dtype=np.float32) for n in (J, J, Z)), np.empty((G, 7))
    cal_t = (ref_tail is not None) and (ref_tail is not tail)
    rt = tail if not cal_t else np.ascontiguousarray(ref_tail, dtype=np.float64)
    if lib is not None:
        lib.law_evidence_c(G, K, M, q, J, EVEN, Z, _ptr(A), _ptr(bt), _ptr(b), _ptr(v), _ptr(x2), _ptr(s2), _ptr(pi), _ptr(rho), float(c0), float(delta), _ptr(EFFECTS), _ptr(order),
                           _ptr(tail), _ptr(rt) if cal_t else None, len(ZFINE), ZMAX, _ptr(NOISE), 0 if odd is None else odd[0].shape[1], *(map(_ptr, odd) if odd is not None else (None, None)), _ptr(e0), _ptr(p0), _ptr(E), _ptr(lP), _ptr(rE), _ptr(summ))
        return e0, p0, E, lP, rE, summ
    w = np.exp(A - A.max(axis=1, keepdims=True)) * rho
    w /= w.sum(axis=1, keepdims=True)
    mean = (w * v).sum(axis=1)
    x = delta + np.sqrt(mean)[:, None] * EFFECTS[None]
    w, t2 = np.where(w < 1e-12, 0.0, w), np.exp(x2)
    share = np.minimum(t2 * c0 / v, 1.0)
    widths = s2[None, :, None] * t2[:, None, :]
    it = 1.0 / (v[:, None, :] + widths)
    la = widths * it
    base = w[:, None, :] * pi[None, :, None] * it ** (0.5 * q)
    isd = 1.0 / np.sqrt(v)

    def null(z):
        a = np.abs(z)
        if delta <= 0.0:
            p = (w * _tail_at(tail, a * isd)).sum(axis=1)
        else:
            one = lambda z: np.where(z >= 0, 0.5, -0.5) * _tail_at(tail, np.abs(z)) + (z < 0)
            p = (w * (one((a - delta) * isd) + one((a + delta) * isd))).sum(axis=1)
        if odd is None:
            return p
        off, far = odd[0].sum(axis=1), np.maximum(np.abs((w * z).sum(axis=1)) - delta, 0.0)[:, None] / np.sqrt(mean[:, None] * (1.0 + odd[1]))
        o = (odd[0] * _tail_at(tail, far)).sum(axis=1)
        return np.where(off < 1.0, (1.0 - off) * p + o, o / np.maximum(off, 1e-300))

    for j in range(-1, J):
        z = bt if j < 0 else np.broadcast_to(x[:, j:j + 1], (G, K))
        le = -0.5 * z[:, None, :] ** 2 * it
        lmx = np.max(np.where(base > 0.0, le, -np.inf), axis=(1, 2), keepdims=True)
        lmx = np.where(np.isfinite(lmx), lmx, 0.0)
        d = base * np.exp(np.maximum(le - lmx, -700.0))
        tot = d.sum(axis=(1, 2))
        gain = la * la * z[:, None, :] ** 2 / v[:, None, :] + q * la if delta <= 0.0 else _excess2(la * z[:, None, :], la * v[:, None, :], delta) / v[:, None, :]
        ev, pv = (d * gain).sum(axis=(1, 2)) / tot, null(z)
        if j >= 0:
            E[:, j], lP[:, j] = ev, np.log(np.maximum(pv, 1e-300))
            continue
        e0, p0 = ev, pv
        _uz = la * b[:, None, :] / np.sqrt(np.maximum(la * v[:, None, :], 1e-300)); neg = np.where(widths > 0, np.where(_uz >= 0.0, 0.5 * _tail_at(tail, _uz), 1.0 - 0.5 * _tail_at(tail, -_uz)), 0.5)
        zero = np.zeros(G)
        summ = np.stack([(w * b).sum(1), (w * v).sum(1), (w * x2).sum(1), ((d * la).sum(1) * b).sum(1) / tot if q == 1 else zero, (d * neg).sum((1, 2)) / tot if q == 1 else zero,
                         d[:, s2 == 0].sum((1, 2)) / tot, (w * share).sum(1)], axis=1)
    if cal_t:
        zr0 = _inv_tail_at(tail, p0)
        zq0 = _inv_tail_at(rt, p0)
        sc0 = np.where(zr0 > 1e-12, np.minimum(zq0 / np.where(zr0 > 1e-12, zr0, 1.0), 1.0), 1.0)
        e0 = e0 * (sc0 * sc0)
        p_grid = np.exp(lP.astype(np.float64))
        zr_g = _inv_tail_at(tail, p_grid)
        zq_g = _inv_tail_at(rt, p_grid)
        sc_g = np.where(zr_g > 1e-12, np.minimum(zq_g / np.where(zr_g > 1e-12, zr_g, 1.0), 1.0), 1.0)
        E = (E.astype(np.float64) * (sc_g * sc_g)).astype(np.float32)
    E = np.maximum.accumulate(E, axis=1)
    for g in range(G):
        ze = np.maximum.accumulate(_inv_tail_at(rt, np.exp(lP[g].astype(np.float64))))
        j = np.clip(np.searchsorted(ze[1:J - 1], NOISE), 0, J - 2)
        d = ze[j + 1] - ze[j]
        re = np.sqrt(np.maximum(E[g] - E[g, 0], 0.0))
        rE[g] = re[j] + np.where(d > 1e-9, np.maximum((NOISE - ze[j]) / np.maximum(d, 1e-300), 0.0), 0.0) * (re[j + 1] - re[j])
    back = np.empty(G, dtype=np.int64)
    back[order] = np.arange(G)
    return tuple(a[back] for a in (e0, p0, E, lP, rE, summ))


def _pool(E, lP, T, lib):
    """Mean over genes of P(evidence >= T)."""
    G, J = E.shape
    out = np.zeros(len(T))
    if lib is not None:
        lib.law_pool_c(G, J, len(T), _ptr(E), _ptr(lP), _ptr(T), _ptr(out))
        return out
    for e, l in zip(E.astype(np.float64), lP.astype(np.float64)):
        j = np.minimum(np.searchsorted(e, T), J - 1)
        i = np.maximum(j - 1, 0)
        de = e[j] - e[i]
        r = np.where(j == 0, np.where(e[0] >= T, 0.0, l[0]), l[i] + (T - e[i]) / np.maximum(de, 1e-300) * (l[j] - l[i]))
        r = np.where(e[j] < T, np.where(de < 1e-12, -1e9, l[j] + (l[j] - l[i]) / np.maximum(de, 1e-12) * (T - e[j])), r)
        out += np.exp(np.minimum(np.maximum(r, -746.0), 0.0)) * (r > -745.0)
    return out / G


def _mix(key):
    with np.errstate(over="ignore"):
        z = (key + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _unit(key):
    return ((_mix(key) >> np.uint64(11)).astype(np.float64) + 0.5) / 9007199254740992.0


def weighted_medians(Y, W, lib):
    """Weighted median of every row of Y; W: weights of the same shape, or one row for all. Values of weight 0 do not count; a row without weight gives 0."""
    if lib is not None:
        Y, W, out = np.ascontiguousarray(Y), np.ascontiguousarray(W), np.empty(len(Y))
        lib.law_medians_c(*Y.shape, _ptr(Y), _ptr(W), int(W.ndim == 1), _ptr(out))
        return out
    W = np.broadcast_to(W, Y.shape)
    return np.array([weighted_median(y[w > 0], w[w > 0]) if np.any(w > 0) else 0.0 for y, w in zip(Y, W)])


def weighted_median(y, w):
    j = np.argsort(y, kind="stable")
    c = np.cumsum(w[j])
    half, n = 0.5 * c[-1], len(y) - 1
    return 0.5 * float(y[j][min(int(np.searchsorted(c, half * (1 - 1e-12))), n)] + y[j][min(int(np.searchsorted(c, half * (1 + 1e-12), side="right")), n)])


def orthogonal_design(X0, X1, block=None):
    """Same model and same test with orthonormal nuisance columns (block means, if given, included) and tested columns orthogonal to them, scaled to the
    spread of two equal groups. Several tested columns become an orthogonal basis of what the design can estimate of them. Returns the design, the number of
    tested columns, and the factor that takes a single fitted coefficient back to its unit; None if nothing is estimable or no residual is left. Units do not
    matter: every column is centred and scaled before it is compared with others."""
    if len(X1) == 0:
        return None
    X0, X1 = (np.asarray(a, dtype=np.float64).reshape(len(X1), -1) for a in (X0, X1))
    D, q = X1.shape

    def unit(X):
        n = np.max(np.abs(X), axis=0, initial=0.0)
        X = X / np.where(n > 0, n, 1.0)
        return X / np.maximum(np.linalg.norm(X, axis=0), 1e-300), n > 0

    if block is None:
        U, ok = unit(X0)
        one = np.full((D, 1), 1.0 / math.sqrt(D))
        r = one - U[:, ok] @ np.linalg.lstsq(U[:, ok], one, rcond=None)[0] if ok.any() else one
        block = np.zeros(D, dtype=np.int64) if np.linalg.norm(r) < 1e-9 else None  # an intercept is part of the model
    if block is not None:
        _, first, inv, n = np.unique(block, return_index=True, return_inverse=True, return_counts=True)
        inv = inv.ravel()

        def centred(X):
            X = X - X[first[inv]]  # exact, however large the common part
            m = np.zeros((len(n), X.shape[1]))
            np.add.at(m, inv, X)
            return X - (m / n[:, None])[inv]

        size0, size1 = np.max(np.abs(X0), axis=0, initial=0.0), np.max(np.abs(X1), axis=0, initial=0.0)
        Z0, Z1 = centred(X0), centred(X1)
        Z0 = Z0[:, np.max(np.abs(Z0), axis=0, initial=0.0) > 1e-13 * size0]
        Z1 = Z1[:, np.max(np.abs(Z1), axis=0, initial=0.0) > 1e-13 * size1]
        means = np.zeros((D, len(n)))
        means[np.arange(D), inv] = 1.0 / np.sqrt(n[inv])
    else:
        Z0, Z1, means = X0, X1, np.zeros((D, 0))
    U0, ok = unit(Z0)
    U0 = U0[:, ok]
    if U0.shape[1]:
        W, s, _ = np.linalg.svd(U0, full_matrices=False)
        U0 = W[:, s > 1e-9 * s[0]]
    U1, ok = unit(Z1)
    U1, Z1 = U1[:, ok], Z1[:, ok]
    if means.shape[1]:  # rounding left by large common parts
        U0, U1 = U0 - means @ (means.T @ U0), U1 - means @ (means.T @ U1)
    R = U1 - U0 @ (U0.T @ U1)
    R -= U0 @ (U0.T @ R)
    left = np.linalg.norm(R, axis=0)
    R, left, Z1 = R[:, left > 1e-8], left[left > 1e-8], Z1[:, left > 1e-8]
    if R.shape[1] == 0:
        return None
    spread = 0.5 * math.sqrt(D)  # norm of a centred 0/1 column of two equal groups
    if q == 1:
        top = np.max(np.abs(Z1[:, 0]))
        X, back = R / left * spread, spread / (left[0] * np.linalg.norm(Z1[:, 0] / top)) / top
    else:
        W, s, _ = np.linalg.svd(R / left, full_matrices=False)
        W = W[:, s > 1e-8 * s[0]]
        X, back = W * np.where(W[np.argmax(np.abs(W), axis=0), np.arange(W.shape[1])] < 0, -1.0, 1.0) * spread, 1.0
    X = np.ascontiguousarray(np.column_stack([means, U0, X]))
    return (X, W.shape[1] if q > 1 else 1, back) if X.shape[0] > X.shape[1] else None


FAR = 4.0 ** np.arange(-3.0, 4.0)  # how much larger than usual the variance of a donor's effect may, rarely, be



_LOG_PMIN = math.log(1e-300)



def _averaging(X, q):
    """How far a contrast (the last q columns of X) averages over samples: one minus the leverage in it of the samples that carry it. 1 - 1 / D for D equal samples, 0 where it rests on one alone.
    The excess kurtosis of an effect is that of single samples times this leverage, so it says how far the effect's noise can be taken as normal."""
    p = X.shape[1]
    h = np.sum(np.linalg.qr(X)[0] ** 2, axis=1) - (np.sum(np.linalg.qr(X[:, :p - q])[0] ** 2, axis=1) if p > q else 0.0)
    h = np.clip(h, 0.0, 1.0)
    return 1.0 - float(np.sum(h * h) / max(float(np.sum(h)), 1e-300))


def _smyth_moderated_pown(pown, A, bt, v_cal, x, rho, q, free_df, cr2_df, delta, odd, order, w_nu, lib=None):
    G_n = len(pown)
    if G_n < 2:
        return pown
    if lib is not None and hasattr(lib, "law_smyth_mod_prep_c") and bt.ndim == 2 and x.shape[1] <= 128:
        z_bar_sq = np.empty(G_n, dtype=np.float64)
        iqr_diff = np.empty(G_n, dtype=np.float64)
        lib.law_smyth_mod_prep_c(
            G_n, x.shape[1],
            _ptr(np.ascontiguousarray(A, dtype=np.float64)),
            _ptr(np.ascontiguousarray(bt, dtype=np.float64)),
            _ptr(np.ascontiguousarray(v_cal, dtype=np.float64)),
            _ptr(np.ascontiguousarray(x, dtype=np.float64)),
            _ptr(np.ascontiguousarray(rho, dtype=np.float64)),
            _ptr(z_bar_sq), _ptr(iqr_diff),
        )
        sig_iqr = max(float(np.median(iqr_diff)) / (2.0 * float(special.ndtri(0.75))), float(0.25 * WIDTH))
    else:
        w_p = np.exp(np.maximum(A - A.max(axis=1, keepdims=True), -700.0)) * rho
        w_p /= np.maximum(w_p.sum(axis=1, keepdims=True), 1e-300)
        inv_sd = 1.0 / np.sqrt(np.maximum(v_cal, 1e-300))
        if bt.ndim == 2:
            z_bar_sq = ((w_p * (bt * inv_sd)).sum(axis=1)) ** 2
        else:
            z_vec = np.einsum("gk,gkj->gj", w_p, bt * inv_sd[:, :, None])
            z_bar_sq = np.sum(z_vec * z_vec, axis=1)
        r_cs = np.cumsum(rho / np.maximum(rho.sum(axis=1, keepdims=True), 1e-300), axis=1)
        ga_i = np.arange(G_n)
        x_q25 = x[ga_i, np.clip(np.sum(r_cs < 0.25, axis=1), 0, x.shape[1] - 1)]
        x_q75 = x[ga_i, np.clip(np.sum(r_cs < 0.75, axis=1), 0, x.shape[1] - 1)]
        sig_iqr = max(float(np.median(x_q75 - x_q25)) / (2.0 * float(special.ndtri(0.75))), float(0.25 * WIDTH))
    d0_prior = 2.0 * _inv_trigamma_scalar(sig_iqr * sig_iqr)
    df_tot = float(free_df) + d0_prior
    if cr2_df is not None and np.isfinite(cr2_df):
        df_tot = min(df_tot, float(cr2_df))
    a_b, b_b = 0.5 * df_tot, 0.5 * float(q)

    def log_tail(z_sq):
        p_mod = special.betainc(a_b, b_b, df_tot / np.maximum(df_tot + z_sq, 1e-300))
        lp = np.log(np.maximum(p_mod, 1e-300))
        under = p_mod <= 1e-290
        if np.any(under):
            fu = np.maximum(z_sq[under] / float(q), 1.0)
            log_B = float(special.betaln(a_b, b_b))
            uu = df_tot / (df_tot + float(q) * fu)
            lp[under] = np.maximum(a_b * np.log(np.maximum(uu, 1e-300)) + (b_b - 1.0) * np.log1p(-uu) - math.log(a_b) - log_B, _LOG_PMIN)
        return lp

    if delta <= 0.0:
        lp_mod_ord = log_tail(z_bar_sq)
    else:  # both tails beyond delta, in the errors of the same average; at delta = 0 they add up to the p-value above
        w_p = np.exp(np.maximum(A - A.max(axis=1, keepdims=True), -700.0)) * rho
        d = delta * np.sum(w_p / np.sqrt(np.maximum(v_cal, 1e-300)), axis=1) / np.maximum(np.sum(w_p, axis=1), 1e-300)
        near = np.sqrt(z_bar_sq) - d
        lp_near, far = log_tail(near ** 2), 0.5 * np.exp(log_tail((near + 2.0 * d) ** 2))
        p_mod = np.where(near >= 0.0, 0.5 * np.exp(lp_near), 1.0 - 0.5 * np.exp(lp_near)) + far
        lp_mod_ord = np.where(p_mod > 1e-290, np.log(np.maximum(p_mod, 1e-300)), lp_near - LN2)
    back = np.empty(G_n, dtype=np.int64)
    back[order] = np.arange(G_n)
    lp_mod = lp_mod_ord[back]
    lp_own = np.log(np.maximum(pown, 1e-300))
    lg_bonf = math.log(float(G_n + 1))
    beta_bonf = special.ndtr((-lp_own - 2.0 * lg_bonf) / lg_bonf)
    if odd is not None:
        w_eff = w_nu * beta_bonf * (1.0 - np.clip(odd[0].sum(axis=1)[back], 0.0, 1.0))
    else:
        w_eff = w_nu * beta_bonf
    return _even_counts(np.exp(np.clip((1.0 - w_eff) * lp_own + w_eff * lp_mod, _LOG_PMIN, 0.0)))


def _donor_share_ebsafe_pown(pown, beyond, table, lP, share, w_eb, backend):
    G_n = len(beyond)
    w_mass = min(max(float(w_eb), 0.0), 1.0)
    if G_n <= 1 or w_mass <= 0.0:
        return pown
    E_b = np.ascontiguousarray(np.maximum(table - table[:, :1], 0.0), dtype=np.float32)
    b_pos = np.maximum(beyond, 1e-30)
    grid = np.exp(_levels(np.log(b_pos), 256))
    tail_p = _pool(E_b, lP, grid, _lib(backend))
    valid = tail_p > 1e-300
    if int(valid.sum()) < 2:
        return pown
    lp_own = np.log(np.maximum(pown, 1e-300))
    g_v = grid[valid]
    lp_v = np.log(tail_p[valid])
    lp_pool = np.interp(b_pos, g_v, lp_v)
    over = b_pos > g_v[-1]
    if np.any(over) and g_v[-1] > g_v[-2]:
        sl_end = min((lp_v[-1] - lp_v[-2]) / (g_v[-1] - g_v[-2]), 0.0)
        lp_pool = np.where(over, np.maximum(lp_v[-1] + sl_end * (b_pos - g_v[-1]), _LOG_PMIN), lp_pool)
    alpha = 0.5 * np.clip(share, 0.0, 1.0) * w_mass
    lp_safe = np.maximum(lp_own, lp_pool)
    return _even_counts(np.exp(np.clip((1.0 - alpha) * lp_own + alpha * lp_safe, _LOG_PMIN, 0.0)))

def _mad_pathway_vzero(residual, order, unit_in, X_design, cluster_in, post_w, b, v_cal, c0):
    """Zero-knob shortest-half breakdown variance Var(c_hat) across G_eff correlated gene modules."""
    D_r = X_design.shape[0]
    G_n = len(order)
    if unit_in is None or len(unit_in) != D_r or int(np.unique(unit_in).size) != D_r:
        return 0.0
    if cluster_in is not None:
        _, first_idx, inv_c = np.unique(cluster_in, return_index=True, return_inverse=True)
        inv_c = np.argsort(np.argsort(first_idx))[inv_c.ravel()]
        Z_cl = np.zeros((D_r, int(inv_c.max()) + 1), dtype=np.float64)
        Z_cl[np.arange(D_r), inv_c] = 1.0
        X_f = np.column_stack([X_design, Z_cl])
    else:
        X_f = X_design
    evals, evecs = np.linalg.eigh(X_f.T @ X_f)
    keep_e = evals > 1e-10 * max(float(evals[-1]), 1e-30)
    nu_r = D_r - int(np.sum(keep_e))
    if nu_r < 2:  # squared residual correlations of a gene pair average 1 / nu_r: below two there is nothing left to compare
        return 0.0

    b_m = (post_w * b).sum(axis=1)
    v_m = np.maximum((post_w * v_cal).sum(axis=1), 1e-300)
    qm = v_m <= float(np.median(v_m))
    b_i = b_m[qm]
    vq_m = float(np.median(v_m[qm]))
    c_mad = 1.0 / float(special.ndtri(0.75))
    mad_b = c_mad * float(np.median(np.abs(b_i - np.median(b_i))))
    G_q = float(int(qm.sum()))
    v_exc = mad_b * mad_b - vq_m * (1.0 + math.sqrt(math.pi / max(G_q, 1.0)))
    if not (v_exc > 0.0):
        return 0.0
    # Exact covariate-unit-invariant Wiener scale `u_scale = c0 * D / 4` (`== 1.0` on balanced [0,1] arms, scales as ||X1||^-2!):
    u_scale = max(float(c0) * float(D_r) * 0.25, 1e-300)
    v_eff = (v_exc * v_exc) / (u_scale + v_exc)

    # Correlation of donors over the residual directions of the quiet genes, summed over blocks of genes: memory D x D, not G x D
    Q_f = X_f @ (evecs[:, keep_e] / np.sqrt(evals[keep_e])[None, :])
    quiet, block = np.asarray(order)[qm], max(D_r, 1024)
    M_don, Gv_m = np.zeros((D_r, D_r)), 0
    for g0 in range(0, len(quiet), block):
        R_perp = residual[np.ix_(quiet[g0:g0 + block], unit_in)].astype(np.float64) / 16.0
        R_perp -= (R_perp @ Q_f) @ Q_f.T
        rn_m = np.sqrt(np.einsum("gd,gd->g", R_perp, R_perp))
        ok_m = rn_m > 1e-9
        Um = R_perp[ok_m] / rn_m[ok_m, None]
        M_don += Um.T @ Um
        Gv_m += int(ok_m.sum())
    if Gv_m < 2:
        return 0.0
    frob2 = float(np.sum(M_don * M_don))
    rho2_r = max(0.0, (frob2 - Gv_m - Gv_m * (Gv_m - 1.0) / float(nu_r)) / max(Gv_m * (Gv_m - 1.0) * (1.0 - 1.0 / float(nu_r)), 1e-12))
    G_eff = float(Gv_m) / (1.0 + float(Gv_m - 1) * rho2_r)
    vz = 0.5 * v_eff / max(G_eff, float(nu_r))
    return float(_even_counts(np.array([vz]))[0])


def _odd_donors(fits, A, x, rho, E):
    """One donor's effect in one gene is, rarely, far larger than the gene's donors vary: a gene the donor lacks, say. How often and how far is learned from every donor of every gene, each
    predicted from the others, and one more case of every size. A donor whose effect the residuals show needs nothing: it has raised the variance. One they cannot show
    (alone in its arm, or beside donors with almost no molecules) leaves the possibility open. Leverage decides, not the number of donors. Returns, for every gene and
    size, the probability that a donor is off without showing it, and the factor by which that adds to the variance of the contrast."""
    (D, G), c = fits.shape, np.cumsum(np.exp(A - A.max(axis=1, keepdims=True)) * rho, axis=1)
    at = lambda t: np.exp(x[np.arange(G), np.minimum(np.sum(c < t * c[:, -1:], axis=1), x.shape[1] - 1)])
    odds = fits.odds(np.stack([at(t) for t in (0.15, 0.5, 0.85)]), FAR, max(1, D * G // 2_000_000))  # over what is known of the gene's variance; that many pairs of donor and gene tell enough
    return fits.lone(E, FAR, odds)


def _own_basis(Q):
    """Basis of the span of the orthogonal, equally long columns Q that depends on the span alone: the projections of single donors, each orthogonal to those before."""
    Q, B, size = Q.copy(), np.empty_like(Q), np.linalg.norm(Q[:, :1])
    for j in range(Q.shape[1]):
        n = np.sum(Q * Q, axis=1)
        v = Q @ Q[np.argmax(n > 0.618 * n.max())]
        v /= np.linalg.norm(v)
        Q -= np.outer(v, v @ Q)
        B[:, j] = v * size
    return B



def _smyth_d0(var_excess):
    """Exact inverse of trigamma(d0 / 2) = var_excess via Newton iteration (Smyth 2004, zero magic constants)."""
    if var_excess <= 1e-6:
        return math.inf
    x = max(0.5, (1.0 + math.sqrt(1.0 + 2.0 * var_excess)) / (2.0 * var_excess))
    for _ in range(25):
        f = float(special.polygamma(1, x)) - var_excess
        fp = float(special.polygamma(2, x))
        if abs(fp) < 1e-30:
            break
        dx = f / fp
        x = max(1e-3, x - dx)
        if abs(dx) <= 1e-9 * max(x, 1.0):
            break
    return 2.0 * x


def _eb_cr2_scale(R_g, nu_g, ok_g):
    """Smyth EB moderation of per-gene CR2/model variance ratios using both MAD and exact upper-half chi2 variance."""
    G = R_g.shape[0]
    if not np.any(ok_g):
        return np.ones(G), math.inf
    r_ok = np.maximum(R_g[ok_g], 1e-6)
    nu_ok = nu_g[ok_g]
    med_chi2 = np.log(np.maximum(special.chdtri(nu_ok, 0.5) / nu_ok, 1e-12))
    e_ok = np.log(r_ok) - med_chi2
    log_r0 = float(np.median(e_ok))
    R0 = max(1.0, float(math.exp(log_r0)))
    mad_e = 1.4826 * float(np.median(np.abs(e_ok - log_r0)))
    var_sampling = float(np.median(special.polygamma(1, 0.5 * nu_ok)))
    ve_mad = max(0.0, mad_e * mad_e - var_sampling)
    dev = e_ok - log_r0
    half = dev.size // 2  # of the genes lie above the median; those that rounding alone puts there or not add nothing
    if half >= 5:
        up = dev[dev > 0.0]
        nu_med = float(np.median(nu_ok))
        qs = (np.arange(1, 100) + 0.5) / 200.0 + 0.5
        ref_up = np.log(np.maximum(special.chdtri(nu_med, 1.0 - qs) / nu_med, 1e-12)) - math.log(max(float(special.chdtri(nu_med, 0.5) / nu_med), 1e-12))
        ve_up = max(0.0, float(np.sum(up * up)) / half - float(np.mean(ref_up * ref_up)))
    else:
        ve_up = 0.0
    d0 = _smyth_d0(max(ve_mad, ve_up))
    if not np.isfinite(d0):
        return np.full(G, R0), math.inf
    scale = np.where(ok_g, (d0 * R0 + nu_g * np.maximum(R_g, 0.0)) / (d0 + nu_g), R0)
    return np.clip(scale, 1.0, 1e6), float(d0 + np.median(nu_ok))



def _fwl_replication_scale(LL, X, q, coef, E_vec, off, pc, wt, inv_cl, C_n):
    """Exact dimensionless FWL directional replication factor (1 - 1/C_n) / (1 - sum_c s_{c,g}^2) >= 1.0.

    Measures the Kish/Simpson effective cluster replication n_eff = 1 / sum_c s_c^2 along each gene's
    fitted Frisch-Waugh-Lovell contrast direction u_{d,g} . b1_g. Equals 1.000000 identically on every
    balanced design, is strictly scale/rotation/permutation invariant, and protects multi-df splines and
    skewed continuous contrasts against singleton boundary-donor leverage masking (h_dd -> 1).
    """
    D, p = X.shape
    G = len(E_vec)
    p0 = p - q
    if C_n <= 1 or p0 <= 0 or G == 0:
        return np.ones(G, dtype=np.float64)
    X0 = np.ascontiguousarray(X[:, :p0], dtype=np.float64)
    X1 = np.ascontiguousarray(X[:, p0:], dtype=np.float64)
    cf = coef.T if (coef.shape == (p, G) and p != G) else coef  # (G, p)
    b1 = np.ascontiguousarray(cf[:, p0:], dtype=np.float64)     # (G, q)
    base = LL[:, None] + (0.0 if off is None else off)
    mu = np.exp(np.clip(base + X @ cf.T, -35.0, 35.0))
    pc_v = 0.0 if pc is None else (np.log1p(np.outer(pc[0], pc[1])) if isinstance(pc, tuple) else pc)
    phi = np.maximum(E_vec[None, :] + pc_v, 0.0)
    W = mu / np.maximum(1.0 + phi * mu, 1e-30)
    if wt is not None:
        W = W * wt

    # Pure 2D BLAS projection of (X1 @ b1.T) orthogonal to X0 under W_g (ZERO 3D (D, G, q) allocations!):
    y1 = X1 @ b1.T  # (D, G)
    if p0 == 1:
        x0 = X0[:, 0]
        h00 = (x0 * x0) @ W + 1e-12              # (G,)
        rhs = (x0[:, None] * W * y1).sum(axis=0) # (G,)
        res = y1 - np.outer(x0, rhs / h00)       # (D, G)
    else:
        X0_out = (X0[:, :, None] * X0[:, None, :]).reshape(D, p0 * p0)  # (D, p0*p0)
        H0 = (W.T @ X0_out).reshape(G, p0, p0)                          # (G, p0, p0)
        H0[:, np.arange(p0), np.arange(p0)] += 1e-10
        rhs = (W * y1).T @ X0                                           # (G, p0)
        g0 = np.linalg.solve(H0, rhs[:, :, None])[:, :, 0]              # (G, p0)
        res = y1 - X0 @ g0.T                                            # (D, G)

    # Exact weighted FWL contrast contribution per donor (or aggregated per independent cluster):
    ub = np.sqrt(np.maximum(W, 0.0)) * res  # (D, G)
    if C_n == D:
        ub2 = ub * ub
    else:
        ub2 = np.zeros((C_n, G), dtype=np.float64)
        np.add.at(ub2, inv_cl, ub * ub)

    tot = np.sum(ub2, axis=0)
    ok = tot > 1e-18
    out = np.ones(G, dtype=np.float64)
    if np.any(ok):
        s = ub2[:, ok] / tot[None, ok]
        one_minus_h = np.maximum(1.0 - np.sum(s * s, axis=0), 1e-6)
        unif = 1.0 - 1.0 / float(C_n)
        out[ok] = np.clip(unif / one_minus_h, 1.0, 1e6)
    return out


def _cluster_cr2_eb(C_mat, LL, X, q, coef, E_vec, off, pc, wt, cluster, lib=None, pc_fwl=None, fwl=True, *, fits=None, order=None):
    """Bell-McCaffrey cluster-robust CR2 sandwich variance ratio + Satterthwaite df + Smyth EB moderation.

    Uses the exact log-normal-Poisson Laplace score u_hat / phi (so homoscedastic log-normal nulls have R == 1.000
    even at large donor SD = 0.9), exact chi-square median centering, and a one-sided protective floor >= 1.0 so
    discrete sparse Poisson counts never under-estimate Fisher variance.
    """
    D, p = X.shape
    G = len(E_vec)
    if D <= p or G == 0:
        return np.ones(G), math.inf
    cl = np.arange(D, dtype=np.int64) if cluster is None else np.asarray(cluster, dtype=np.int64)
    uniq_cl, inv_cl = np.unique(cl, return_inverse=True)
    C_n = int(uniq_cl.size)
    if C_n <= 1:
        return np.ones(G), math.inf

    if fits is not None:
        R_g, nu_g, ok_b, fwl_out = fits.final_variance(
            C_mat.shape[1], order, LL, coef, E_vec, off, pc, wt,
            fwl=bool(fwl and not isinstance(C_mat, _PairTable)),
        )
        res = _eb_cr2_scale(R_g, nu_g, ok_b)
        if fwl_out is None:
            return res
        sc, df = res
        return np.clip(sc * fwl_out, 1.0, 1e6), df

    if C_n == D and lib is not None and hasattr(lib, 'law_cr2_c'):
        R_g = np.ones(G, dtype=np.float64)
        nu_g = np.full(G, float(max(D - p, 1)), dtype=np.float64)
        ok_u8 = np.zeros(G, dtype=np.uint8)
        LL_c = np.ascontiguousarray(LL, dtype=np.float64)
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        cf_c = np.ascontiguousarray(coef, dtype=np.float64)
        E_c = np.ascontiguousarray(E_vec, dtype=np.float64)
        off_c = None if off is None else np.ascontiguousarray(off, dtype=np.float64)
        pc_c = None if pc is None else np.ascontiguousarray(pc, dtype=np.float64)
        wt_c = None if wt is None else np.ascontiguousarray(wt, dtype=np.float64)
        fwl_buf = np.ones(G, dtype=np.float64) if (fwl and not isinstance(C_mat, _PairTable)) else None
        if isinstance(C_mat, _PairTable):
            lib.law_pair_cr2_c(D, G, p, q, C_mat.address, _ptr(C_mat.at), _ptr(LL_c), _ptr(X_c), _ptr(cf_c), _ptr(E_c), _ptr(R_g), _ptr(nu_g), _ptr(ok_u8))
        else:
            C_c = np.ascontiguousarray(C_mat, dtype=np.float64)
            lib.law_cr2_c(D, G, p, q, _ptr(C_c), _ptr(LL_c), _ptr(X_c), _ptr(cf_c), _ptr(E_c), _ptr(off_c), _ptr(pc_c), _ptr(wt_c), _ptr(R_g), _ptr(nu_g), _ptr(ok_u8), _ptr(fwl_buf))
        res = _eb_cr2_scale(R_g, nu_g, ok_u8.astype(bool))
        if fwl_buf is None:
            return res
        sc, df = res
        return np.clip(sc * fwl_buf, 1.0, 1e6), df

    eta = LL[:, None] + X @ coef.T
    if off is not None:
        eta = eta + off
    mu0 = np.exp(np.minimum(eta, 40.0))
    phi = np.maximum(E_vec[None, :] + (0.0 if pc is None else pc), 0.0)
    # Exact log-normal-Poisson Laplace mode u solving u / phi + mu0 * exp(u) = C (6 Newton steps, O(D*G) vectorized!)
    # Where phi == 0 (pure Poisson), u -> 0 and u / phi -> C - mu0 cleanly via exact limit!
    pos_phi = phi > 1e-12
    iphi = np.where(pos_phi, 1.0 / np.maximum(phi, 1e-12), 0.0)
    u = np.zeros_like(mu0)
    if np.any(pos_phi):
        # Fast closed-form start u_0 = (C - mu0) / (iphi + mu0), then 6 damped Newton steps!
        u = np.where(pos_phi, np.clip((C_mat - mu0) / np.maximum(iphi + mu0, 1e-30), -10.0, 10.0), 0.0)
        for _ in range(6):
            mu_u = mu0 * np.exp(np.clip(u, -20.0, 20.0))
            step = (u * iphi + mu_u - C_mat) / np.maximum(iphi + mu_u, 1e-30)
            u = np.where(pos_phi, u - np.clip(step, -2.0, 2.0), 0.0)
    mu_u = mu0 * np.exp(np.clip(u, -20.0, 20.0))
    # Exact Laplace marginal score & Fisher weight (matches Lanes::newton!)
    s = np.where(pos_phi, u * iphi, C_mat - mu0)
    w = mu_u / (1.0 + phi * mu_u)
    if wt is not None:
        w = w * wt
        s = s * wt

    XX_flat = (X[:, :, None] * X[:, None, :]).reshape(D, p * p)
    I_mat = (w.T @ XX_flat).reshape(G, p, p)
    diag_idx = np.arange(p)
    I_mat[:, diag_idx, diag_idx] += np.maximum(1e-10, 1e-12 * I_mat[:, diag_idx, diag_idx])
    try:
        F_mat = np.linalg.inv(I_mat)
    except np.linalg.LinAlgError:
        F_mat = np.linalg.pinv(I_mat)

    B_mat = F_mat[:, -q:, :]
    v_mod = np.einsum("gqq->g", F_mat[:, -q:, -q:])
    valid_v = v_mod > 1e-15
    bx = np.einsum("gqp,dp->dgq", B_mat, X)

    if C_n == D:
        h = w * (F_mat.reshape(G, p * p) @ XX_flat.T).T
        h = np.clip(h, 0.0, 1.0)
        one_m_h = 1.0 - h
        bx2 = np.sum(bx * bx, axis=2)
        ident_share = np.sum(np.where(one_m_h > 1e-4, bx2 * w, 0.0), axis=0) / np.maximum(v_mod, 1e-300)
        ok_g = valid_v & (ident_share > 0.85)
        inv_sqrt = np.where(one_m_h > 1e-4, 1.0 / np.sqrt(np.maximum(one_m_h, 1e-4)), 0.0)
        v_cr2 = np.sum(bx2 * (s * s) * (inv_sqrt * inv_sqrt), axis=0)
        R_g = np.where(ok_g, v_cr2 / np.maximum(v_mod, 1e-300), 1.0)

        # Zero-warning per-donor relative dispersion phi_d
        m_ok = (w[:, ok_g] > 1e-12) & (one_m_h[:, ok_g] > 1e-4)
        r2_ok = np.where(m_ok, np.minimum((s[:, ok_g] ** 2) / np.maximum(w[:, ok_g] * one_m_h[:, ok_g], 1e-300), 100.0), 0.0)
        cnt_d = np.sum(m_ok, axis=1)
        phi_d = np.where(cnt_d > 0, np.sum(r2_ok, axis=1) / np.maximum(cnt_d, 1), 1.0)
        phi_d = np.where(np.isfinite(phi_d) & (phi_d > 1e-4), phi_d, 1.0)

        b2_het = bx2 * (inv_sqrt * inv_sqrt) * w * phi_d[:, None]
        tr_G = np.sum(b2_het * one_m_h, axis=0)
        M_mat = (b2_het * w).T @ XX_flat
        FM = np.matmul(F_mat, M_mat.reshape(G, p, p))
        tr_FM2 = np.einsum("gij,gji->g", FM, FM)
        tr_G2 = np.maximum(np.sum((b2_het * b2_het) * (1.0 - 2.0 * h), axis=0) + tr_FM2, 1e-300)
        nu_g = np.clip((tr_G * tr_G) / tr_G2, 1.0, float(max(D - p, 1)))
    else:
        cl_rows = [np.flatnonzero(inv_cl == c) for c in range(C_n)]
        v_cr2 = np.zeros(G)
        ident_num = np.zeros(G)
        g_cl_list = []
        for rows_c in cl_rows:
            nc = rows_c.size
            Xc = X[rows_c]
            wc = w[rows_c]
            sc = s[rows_c]
            bxc = bx[rows_c]
            sw = np.sqrt(np.maximum(wc, 0.0))
            XF = np.einsum("ap,gpq->gaq", Xc, F_mat)
            XFX = np.einsum("gap,bp->gab", XF, Xc)
            H_cc = XFX * sw.T[:, :, None] * sw.T[:, None, :]
            I_m_H = np.eye(nc)[None, :, :] - H_cc
            I_m_H = 0.5 * (I_m_H + np.swapaxes(I_m_H, -1, -2))
            eigv, eigvec = np.linalg.eigh(I_m_H)
            inv_s = np.where(eigv > 1e-6, 1.0 / np.sqrt(np.maximum(eigv, 1e-6)), 0.0)
            A_c = np.einsum("gak,gk,gbk->gab", eigvec, inv_s, eigvec)
            inv_sw = np.where(sw > 1e-15, 1.0 / np.maximum(sw, 1e-15), 0.0)
            r_c = sc.T * inv_sw.T
            u_c = np.einsum("gab,gb->ga", A_c, r_c)
            z_c = np.einsum("agq,ga->gq", bxc * sw[:, :, None], u_c)
            v_cr2 += np.sum(z_c * z_c, axis=1)
            proj_c = np.einsum("gak,gk,gbk->gab", eigvec, (eigv > 1e-6).astype(np.float64), eigvec)
            bw_c = np.transpose(bxc * sw[:, :, None], (1, 0, 2))
            ident_num += np.einsum("gaq,gab,gbq->g", bw_c, proj_c, bw_c)
            g_cl_list.append(np.sum(z_c * z_c, axis=1))
        ok_g = valid_v & ((ident_num / np.maximum(v_mod, 1e-300)) > 0.85)
        if not np.any(ok_g):
            return np.ones(G), math.inf
        R_g = np.where(ok_g, v_cr2 / np.maximum(v_mod, 1e-300), 1.0)
        cl_w = np.stack(g_cl_list, axis=0)
        cl_m = np.mean(cl_w[:, ok_g], axis=1)
        s1 = float(np.sum(cl_m))
        s2 = float(np.sum(cl_m * cl_m))
        nu_cl = max(1.0, min(float(C_n - 1), (s1 * s1 / max(s2, 1e-300)) - 1.0)) if C_n > 2 else 1.0
        nu_g = np.full(G, nu_cl)

    res = _eb_cr2_scale(R_g, nu_g, ok_g)
    if not fwl:
        return res
    sc, df = res
    if fwl and not isinstance(C_mat, _PairTable):
        fwl_sc = _fwl_replication_scale(LL, X, q, coef, E_vec, off, pc if pc_fwl is None else pc_fwl, wt, inv_cl, C_n)
        sc = np.clip(sc * fwl_sc, 1.0, 1e6)
    return sc, df

def _short_half(level, b, median, lib):
    """Order the coefficients once when every level is a scalar multiple."""
    if b.shape[1] == 1 and lib is not None and np.isfinite(b).all() and np.isfinite(level).all():
        x, values = np.ascontiguousarray(level[:, 0]), np.sort(b[:, 0])
        n = len(values)
        if n and math.isfinite(float(np.max(np.abs(x), initial=0.0)) * float(np.max(np.abs(values)))):
            out = np.empty(len(x))
            lib.law_contrast_order_c(n, n if n < 6 else n // 2 + 1, len(x), _ptr(values), _ptr(x), _ptr(out))
            return out
    return np.array([median(row) for row in (level @ b.T)])



def fit_node(C, LL, X, q=1, *, keep=None, off=None, pc=None, wt=None, sizes=True, depth=None, delta=0.0, unit=None, samples=None, cluster=None, backend="auto"):
    """Fit one node. C: donors x genes counts, an array or `Counts` (every donor with exposure); keep: genes used, each of them seen (None: all); LL: log size of every donor;
    X: design from `orthogonal_design`, tested coefficients last; off: log exposures relative to LL; pc: variance added by the donor's own cells, donors x genes or
    a pair (of every donor, of every gene) for log(1 + product); sizes: sizes are known up to a factor for every donor, found from all genes, and most genes do not change; False: exposures are
    known, and so is zero; depth: log depth of every donor (x gene) for data whose response to depth is unknown between none and proportional; unit: number of every
    donor among all `samples`."""
    lib = _lib(backend)
    C = C if isinstance(C, (Counts, _PairTable)) else Counts(C)
    keep = np.arange(C.shape[1]) if keep is None else np.asarray(keep)
    D, G, p = C.shape[0], len(keep), X.shape[1]
    # Donors in an order of their own, bases that depend on what they span alone, and digits that rounding does not reach (see `_even`): the same data give the same numbers to the last
    # digit, whatever the order of donors, the units of covariates and weights, or the way several tested coefficients are written
    LL = _even(np.asarray(LL, dtype=np.float64))
    turn = np.lexsort((*np.round(X, 9).T, LL))
    if isinstance(C, _PairTable):
        if sizes or not np.array_equal(turn, C.turn) or np.any(LL) or any(a is not None for a in (off, pc, wt, depth, cluster)):
            raise ValueError("The pair table needs unit exposures and independent samples in canonical order.")
    else:
        C = Counts(C.source, C.rows[turn], C.cols, C.per[turn])
    LL, X = LL[turn], X[turn]
    X = np.column_stack([_own_basis(X[:, :-q]), X[:, -1:] if q == 1 else _own_basis(X[:, -q:])])
    off, wt = (None if a is None else np.asarray(a)[turn] for a in (off, wt))
    cluster = None if cluster is None else np.asarray(cluster)[turn]
    pc = None if pc is None else (pc[0][turn], pc[1]) if isinstance(pc, tuple) else np.asarray(pc)[turn]
    depth = None if depth is None else np.asarray(depth, dtype=np.float64)[turn]
    unit, samples = (turn, D) if unit is None else (np.asarray(unit)[turn], samples)
    # genes in an order of their own (total, spread, then which donors have the counts): sums do not depend on the order in which genes are given
    total, square, mark = (a[keep] for a in C.totals(lib))
    order = np.lexsort((mark, square, total))
    at = np.ascontiguousarray(keep[order], dtype=np.int64)
    off, wt = (None if a is None else np.ascontiguousarray(a, dtype=np.float64) for a in (off, wt))
    pc = None if pc is None else tuple(np.ascontiguousarray(a, dtype=np.float64) for a in pc) if isinstance(pc, tuple) else np.ascontiguousarray(pc, dtype=np.float64)
    X = np.ascontiguousarray(_even(X))
    c0 = math.exp(-np.linalg.slogdet(X[:, -q:].T @ X[:, -q:])[1] / q)  # donor variance to variance of the contrast
    s2 = c0 * D / (2.0 * (q + 1)) * EFFECT_SD ** 2  # effects in donor standard deviations between equal groups

    fits = (_FitsNumpy if lib is None else Fits)(C, LL, X, q, off, wt, pc, at, lib)
    rough = np.linspace(LOG_VAR[0], LOG_VAR[-1], 15)  # a first look: the same few points for all genes
    if sizes:
        # Donor offsets: median residual of each donor, weighted by information at one donor variance for all genes (the one that makes them, or 4,096 of them, most likely), until steps are small
        # or no longer shrink. With a variance of its own, a gene that happens to be steady at the sizes assumed so far would weigh most, and keep them where they are.
        Q, alike, last = np.linalg.qr(X)[0], np.full(G, math.exp(rough[np.argmax(fits.look(rough, max(1, G // 4096)).sum(axis=0))])), np.inf
        fits.fit(alike, tol=1e-3)
        for _ in range(50):
            m = fits.offsets(alike)
            m -= Q @ (Q.T @ m)
            LL += m
            fits.shift(m)
            step = np.max(np.abs(m), initial=0.0)
            if step < 1e-4 or step >= last:
                fits.fit(alike, tol=1e-6)
                break
            fits.fit(alike, tol=max(1e-6, min(1e-3, 0.01 * step)))
            last = step
        fits.apart(alike, X, 0.01 * math.sqrt(alike[0]))
    A = fits.look(rough)
    E = np.exp(_shapes(A, np.broadcast_to(rough, (G, 15)), None, lib)[2])
    coef, var = fits.fit(E)
    if sizes:
        X1 = X[:, -q:]
        level, member = np.unique(np.round(X1, 12), axis=0, return_inverse=True)  # donors of one group have one fitted value
        def _shortest_half_mode(vals):
            # Rousseeuw-Leroy exact 50%-mass shortest-half (pigeonhole-immune to any <50% DE module; still inside 55% null peak on asym_45pct)
            v = np.sort(vals[np.isfinite(vals)])
            n = v.size
            if n < 6:
                return float(np.median(v)) if n else 0.0
            k = n // 2 + 1
            i = int(np.argmin(v[k - 1:] - v[:n - k + 1]))
            return float(np.median(v[i:i + k]))
        # Zero-constant dual-start [0.0, 50%-mass shortest-half(all genes)] selected by exact majority-null (pi[0] >= 0.5) log-likelihood:
        #   - On ISO-P0-01 tight minority DE modules, shortest-half wins by >1,000 nats (pigeonhole-immune to <50% DE hijack);
        #   - On sparse/thinning nulls (Kong 5x, few-molecule arms) & extreme cell-count imbalance (Wilk plasmablast), 0.0 wins cleanly with zero truncation bias!
        m_sh = _short_half(level, coef[:, -q:], _shortest_half_mode, lib)[member.ravel()]
        c_sh = np.linalg.lstsq(X1, m_sh, rcond=None)[0]
        small = 0.01 * math.sqrt(np.median(var))
        E_zero = np.maximum(E, np.maximum(var, 1e-2))
        sb0, sv0, sf0 = fits.scores(E)
        G_z, zero_at = len(sv0), tuple(np.ascontiguousarray(a, dtype=np.float64) for a in (sb0, sv0, sf0, E_zero, s2))

        def _zero_ll(c_try):
            if lib is not None:
                return lib.law_zero_fit_c(G_z, q, len(s2), *map(_ptr, zero_at), _ptr(np.ascontiguousarray(c_try, dtype=np.float64)))
            t_m = sv0[:, None] + s2[None] * E_zero[:, None]
            r2_m = np.maximum(sf0 * sv0 + np.sum(c_try * (c_try - 2.0 * sb0), axis=1), 0.0)
            logL = -0.5 * (r2_m[:, None] / t_m + q * np.log(t_m))
            mx = logL.max(axis=1, keepdims=True)
            Lm = np.maximum(np.exp(logL - mx), 1e-35)
            pm = _most_likely(Lm, 1e-2, None)
            if len(pm) > 1 and pm[0] < 0.5:
                rest = float(pm[1:].sum())
                pm = pm.copy(); pm[0] = 0.5
                pm[1:] = pm[1:] * (0.5 / rest) if rest > 0.0 else 0.5 / (len(pm) - 1)
            return float(np.sum(mx[:, 0] + np.log(np.maximum(Lm @ pm, 1e-300))))
        centre = c_sh if _zero_ll(c_sh) > _zero_ll(np.zeros(q)) else np.zeros(q)
        for step in range(100):  # from the interior 50%-mass shortest-half uphill to the majority-null centre over all genes
            LL += X1 @ centre
            fits.shift(X1 @ centre, centre)
            coef[:, -q:] -= centre
            if step and np.max(np.abs(centre)) < small:
                break
            score = (sb0, sv0, sf0) if not step and not centre.any() else fits.scores(E)
            centre = _zero(*score, E_zero, s2, lib)
            centre /= max(1.0, np.max(np.abs(X1 @ centre)))  # no donor by more than one log unit at a time: scores are straight lines, rates are not
    # log rate of a gene in a typical donor
    typical = C.typical(coef, X) if isinstance(C, _PairTable) else coef @ X.mean(axis=0) if wt is None else np.einsum("gi,ig->g", coef, (X.T @ wt)[:, at]) / wt.sum(axis=0)[at]
    x, A, bt, b, v = fits.table()
    rho, window, E = _shapes(A, x, typical, lib)
    E = np.exp(E)
    residual, lone = fits.residuals(E, order, unit, samples, FAR[-1])
    odd = _odd_donors(fits, A, x, rho, E) if np.any(lone > 1.0) else None
    if depth is not None:
        # rates that vary between cells bend the response: d log rate = s d log depth, 0 <= s <= 1, s unknown for every gene. What the common centre does not take
        # out of a contrast with depth difference d lies within [-d, d]: variance d^2 / 3
        coef, var = fits.fit(E)
        mu = np.exp(np.minimum(LL[:, None] + (0.0 if off is None else off[:, at]) + X @ coef.T, 40.0))
        w = mu / (1.0 + (E[None] + (0.0 if pc is None else pc[:, at])) * mu) * (1.0 if wt is None else wt[:, at])
        F = np.linalg.inv(_gram(X, w, lib) + 1e-10 * np.eye(p))
        d = np.einsum("gij,gj->gi", F, np.einsum("di,dg->gi", X, w * (depth[:, at] if depth.ndim == 2 else depth[:, None])))[:, -q:]
        v = np.ascontiguousarray(v + (var * np.einsum("gi,gi->g", d, np.linalg.solve(F[:, -q:, -q:], d[:, :, None])[:, :, 0]) / 3.0)[:, None])
    terminal = fits if (isinstance(fits, Fits) and lib is not None and cluster is None) else None
    if terminal is None:
        fits.close()
    post_w = np.exp(A - A.max(axis=1, keepdims=True)) * rho
    post_w /= np.maximum(post_w.sum(axis=1, keepdims=True), 1e-300)
    E_post = (post_w * np.exp(x)).sum(axis=1)
    if terminal is not None:
        cr2_scale, cr2_df = _cluster_cr2_eb(
            C, LL, X, q, coef, E_post, off, pc, wt,
            cluster, lib=lib, fwl=sizes, fits=terminal, order=at,
        )
    else:
        pc_at = None if pc is None else (np.log1p(np.outer(pc[0], pc[1][at])) if isinstance(pc, tuple) else pc[:, at])
        cr2_scale, cr2_df = _cluster_cr2_eb(
            C if isinstance(C, _PairTable) else C.take(at).dense(), LL, X, q, coef, E_post,
            None if off is None else off[:, at],
            pc_at,
            None if wt is None else wt[:, at],
            cluster, lib=lib, fwl=sizes,
        )
    v_cal = np.ascontiguousarray(v * cr2_scale[:, None])
    if sizes and q == 1 and not isinstance(C, _PairTable):
        vz_mp = _mad_pathway_vzero(residual, order, unit, X, cluster, post_w, b, v_cal, c0)
        if vz_mp > 0.0:
            v_cal = np.ascontiguousarray(v_cal + vz_mp)
    pi, ll = _effects(A, bt, v_cal, x, rho, s2, q, lib)
    ref_tail = noise_tail(q, ZFINE)
    tail = ref_tail if cr2_df is None else noise_tail(q, ZFINE, df=cr2_df)
    e, pown, table, lP, rE, s = _evidence(A, bt, b, v_cal, x, s2, q, pi, rho, c0, delta, tail, lib, odd, order, ref_tail=ref_tail)
    size = np.empty(D)
    size[turn] = LL
    beyond = np.maximum(e - table[:, 0], 0.0)
    back = np.empty(G, dtype=np.int64)
    back[order] = np.arange(G)
    way = coef[:, -q:].copy() if q > 1 else np.sign((post_w * b).sum(axis=1))[:, None]
    way[~np.any(way, axis=1)] = 1.0
    way /= np.linalg.norm(way, axis=1)[:, None]
    here, contrast, span = np.zeros(samples), np.zeros((samples, q)), np.zeros((samples, p))
    tested, r_x = np.linalg.qr(X[:, -q:])
    here[unit], contrast[unit], span[unit] = 1.0, tested * np.where(np.diag(r_x) < 0.0, -1.0, 1.0), np.linalg.qr(X)[0]
    pown = _smyth_moderated_pown(pown, A, bt, v_cal, x, rho, q, D - p, cr2_df, delta, odd, order, _averaging(X, q), lib=lib)
    pown = _donor_share_ebsafe_pown(pown, beyond, table, lP, s[:, 6], float(pi[1:].sum()), backend)
    return {
        "evidence": e, "beyond": beyond, "p_own": pown, "E": table, "lP": lP, "rE": rE, "effect": s[:, 0], "var": s[:, 1], "donor_var": np.exp(s[:, 2]),
        "shrunk": s[:, 3], "lfsr": np.minimum(s[:, 4], 1.0 - s[:, 4]), "p_null": s[:, 5], "share": s[:, 6], "log_size": size, "residual": residual, "molecules": total,
        "free": D - p, "way": way[back], "here": here, "contrast": contrast, "span": span, "effect_prior": pi, "loglik": ll, "window": float(np.r_[1.0, WINDOWS][window]),
    }


# ---------------------------------------------------------------------------
# P-values
# ---------------------------------------------------------------------------
def _levels(lo, n):
    g = np.unique(np.quantile(lo, np.linspace(0, 1, n)))
    return np.unique(np.r_[g, np.linspace(g[0], g[-1], n)])


def pooled_pvalues(nodes, backend="auto"):
    """P-values of every gene in every node against one null: all genes of all nodes, each without effect at its own variance."""
    grid = np.exp(_levels(np.log(np.maximum(np.concatenate([n["evidence"] for n in nodes]), 1e-300)), 500))
    tail = sum(len(n["E"]) * _pool(n["E"], n["lP"], grid, _lib(backend)) for n in nodes) / sum(len(n["E"]) for n in nodes)
    lp = np.log(np.maximum(tail, 1e-320))
    return [np.exp(np.minimum(np.interp(n["evidence"], grid, lp), 0.0)) for n in nodes]


def noise_correlation(nodes, G, lib):
    """Correlation of the donors' noise between nodes, by least squares over the genes both nodes see: a gene's residual products average
    sqrt(free free' share share') r. Of every node: residual: standardised residuals in steps of 1/16 (its genes x all samples), share: donor part of the variance of its genes,
    free: residual degrees of freedom. Returns it as it bears on sums of states, and per donor: over what the two designs leave of the donors in common."""
    N = len(nodes)
    top, low, place = np.zeros((N, N)), np.zeros((N, N)), np.full((N, G), -1, dtype=np.int64)
    for i, n in enumerate(nodes):
        place[i, n["genes"]] = np.arange(len(n["genes"]))
    if lib is not None:
        share = [np.ascontiguousarray(n["share"], dtype=np.float64) for n in nodes]
        at = lambda arrays: (ctypes.c_void_p * N)(*(ctypes.cast(_ptr(a), ctypes.c_void_p) for a in arrays))
        lib.law_noise_c(N, nodes[0]["residual"].shape[1], G, at([n["residual"] for n in nodes]), at(place), at(share), _ptr(top), _ptr(low))
    else:
        for i in range(N):
            for j in range(i):
                g = np.flatnonzero((place[i] >= 0) & (place[j] >= 0))
                s = np.clip(nodes[i]["share"][place[i, g]], 0.0, 1.0) * np.clip(nodes[j]["share"][place[j, g]], 0.0, 1.0)
                a, b = (nodes[k]["residual"][place[k, g]].astype(np.float64) / 16.0 for k in (i, j))
                top[i, j] = top[j, i] = np.sum(np.sqrt(s) * np.sum(a * b, axis=1))
                low[i, j] = low[j, i] = np.sum(s)
    free = np.sqrt([n["free"] for n in nodes])
    here, spans = np.stack([n["here"] for n in nodes], axis=1), np.concatenate([n["span"] for n in nodes], axis=1)
    first = np.r_[0, np.cumsum([n["span"].shape[1] for n in nodes])[:-1]]
    apart = np.stack([np.sum(n["span"] ** 2, axis=1) for n in nodes]) @ here
    both = np.stack([np.add.reduceat(np.sum((n["span"].T @ spans) ** 2, axis=0), first) for n in nodes])
    common = here.T @ here - apart - apart.T + both

    def valid(C):
        np.fill_diagonal(C, 1.0)
        w, V = np.linalg.eigh(C)
        C = (V * np.maximum(w, 1e-4)) @ V.T
        d = np.sqrt(np.diag(C))
        return np.ascontiguousarray(C / np.outer(d, d))

    alone = common <= 1e-6  # nothing left in common: no correlation to see
    return tuple(valid(np.clip(np.where(alone & off, 0.0, top / np.maximum(low * scale, 1e-300)), -0.999, 0.999)) for scale, off in ((np.outer(free, free), False), (np.where(alone, 1.0, common), True)))


def _summed_scores(nodes, row, share, r, rE, lib):
    """Of every gene the evidence at its states' moderated p-values, summed twice: as they are, and after the noise that donors carry from state to state is taken out.
    The scores z of a gene (signed; one per state and tested column) have covariance C: one on the diagonal, sqrt(share share') r times the overlap of the two contrasts beside it. C^(-1/2) z are the independent scores
    closest to z (ZCA whitening; Kessy et al. 2018): a change in one state stands against what its donors do in the others."""
    G, at = len(row), np.r_[0, np.cumsum([n["q"] for n in nodes])].astype(np.int64)
    M, state = int(at[-1]), np.repeat(np.arange(len(nodes)), [n["q"] for n in nodes])
    Z, S = np.zeros((G, M)), np.zeros((G, M))
    for i, n in enumerate(nodes):
        on, own = row[:, i] >= 0, slice(at[i], at[i + 1])
        ix = row[on, i]
        Z[on, own] = np.minimum(_inv_tail_at(noise_tail(n["q"], ZFINE), n["p_own"][ix]), ZMAX)[:, None] * n["way"][ix]
        S[on, own] = np.sqrt(np.clip(share[on, i], 0.0, 1.0))[:, None]
    U = np.concatenate([n["contrast"] for n in nodes], axis=1)
    B = np.ascontiguousarray((U.T @ U) * r[np.ix_(state, state)])
    out = np.zeros((2, G))
    if lib is not None:
        roots = (ctypes.c_void_p * len(nodes))(*(ctypes.cast(_ptr(a), ctypes.c_void_p) for a in rE))
        lib.law_free_scores_c(len(nodes), G, _ptr(at), len(NOISE), roots, _ptr(row), _ptr(Z), _ptr(S), _ptr(B), _ptr(NOISE), ZMAX, _ptr(out))
        return out
    for g0 in range(0, G, 64):
        block = slice(g0, g0 + 64)
        C = S[block, :, None] * S[block, None, :] * B
        C[:, np.arange(M), np.arange(M)] = 1.0
        w, V = np.linalg.eigh(C)
        free = np.einsum("gij,gj->gi", V, np.einsum("gji,gj->gi", V, Z[block]) / np.sqrt(np.maximum(w, 1e-6)))
        for i in range(len(nodes)):
            on = np.flatnonzero(row[block, i] >= 0)
            roots, g = rE[i][row[block, i][on]], np.arange(len(on))
            for k, z in enumerate((Z[block], free)):
                far = np.minimum(np.linalg.norm(z[on, at[i]:at[i + 1]], axis=1), ZMAX)
                a = np.clip(np.searchsorted(NOISE, far, side="right") - 1, 0, len(NOISE) - 2)
                f = (far - NOISE[a]) / (NOISE[a + 1] - NOISE[a])
                out[k, block][on] += (roots[g, a] + f * (roots[g, a + 1] - roots[g, a])) ** 2
    return out


def _tilted(Q, use, tables, T, pos):
    """Normal noise under which the evidence of a gene's states comes to T on average. Under no change the scores of its states are z = Q x for every tested coefficient; with the evidence of a
    state w |z|^2 / 2, x has precision I - theta Q' diag(w) Q, and theta brings the sum to T (exponential tilting; Glasserman, Heidelberger & Shahabuddin 2000). w is what the evidence of every state is
    at the size that its score has under this very noise. Steps are fixed in number: the noise only says where to look. Returns the Cholesky factor of every coefficient's precision (the identity where
    a state lacks it), theta w, and the log of the bound on the probability that it gives."""
    n = len(Q)

    def at(theta, S):
        """Factors, variance of every state's score, and the mean sum (infinite beyond the last theta)."""
        L, v = [], np.zeros(n)
        for e, on in enumerate(use):
            try:
                L.append(np.linalg.cholesky(np.eye(n) - theta * S[e]))
            except np.linalg.LinAlgError:
                return None, None, np.inf
            v += np.where(on, np.sum(np.linalg.solve(L[-1], Q.T) ** 2, axis=0), 0.0)
        return L, v, 0.5 * float(w @ v)

    w = np.ones(n)
    for turn in range(TURNS):
        S = [Q.T @ ((w * on)[:, None] * Q) for on in use]
        x, f0 = S[0][int(np.argmax(np.diag(S[0])))] + np.diag(S[0]), 0.5 * float(sum((w * on) @ np.sum(Q ** 2, axis=1) for on in use))
        for _ in range(32):  # the largest eigenvalue (the first coefficient has all states), from below
            x = S[0] @ x
            x /= max(np.linalg.norm(x), 1e-300)
        top = max(float(x @ S[0] @ x), 1e-300)
        theta = 0.0
        if f0 < T:
            low, high, last, was, best, near = 0.0, 1.0 / top, 0.0, f0, 0.0, T - f0
            theta = max(1.0 - 0.5 * top / max(T - f0 + 0.5 * top, 1e-300), 0.0) / top * (1.0 - 1e-9)
            for _ in range(STEPS):  # one over the sum is close to a line in theta
                f = at(theta, S)[2]
                if abs(f - T) < near:
                    best, near = theta, abs(f - T)
                if f <= T:
                    low = theta
                    slope = (1.0 / was - 1.0 / f) / (theta - last) if theta > last and f > was else 0.0
                    last, was = theta, f
                    step = theta + (1.0 / f - 1.0 / T) / slope if slope > 0.0 else high
                else:
                    high = theta
                    step = low + (theta - low) * (1.0 / was - 1.0 / T) / max(1.0 / was - 1.0 / f, 1e-300) if np.isfinite(f) else high
                theta = step if low < step < high else 0.5 * (low + high)
            theta = best
        L, v, _ = at(theta, S)
        if turn < TURNS - 1:
            z = np.minimum(np.sqrt(v) * ((len(pos) - 1) / ZMAX), len(pos) - 1.000001)
            i = z.astype(int)
            z = pos[i] + (z - i) * (pos[i + 1] - pos[i])
            i = np.minimum(z.astype(int), tables.shape[1] - 2)
            r = np.arange(n)
            w = 0.5 * w + (tables[r, i] + (z - i) * (tables[r, i + 1].astype(np.float64) - tables[r, i])) ** 2 / np.maximum(v, 1e-300)
    return L, theta * w, -float(sum(np.sum(np.log(np.diag(a))) for a in L)) - theta * T


def _sum_own(rE, row, share, dims, corr, ident, T_obs, ndir, seed, lib):
    """Of every gene the probability P_0(sum_i E_i(Z_i) >= T_obs[g]) under no change, zero cross-gene pooling. corr: correlation of the noise that donors carry from state to state; None: independent states.

    Noise = radius * direction, and along a direction the sum passes T once: only directions are drawn. They lie near the axes along which the null comes to T soonest, one state alone or all
    together, as near and as often as the distance to T along each axis says; a part EVERYWHERE is uniform. Rounds of ndir directions follow until the standard error is ENOUGH of the probability.
    Where twice as many directions as there are states do not do, some of the states change together, and `_tilted` noise finds which."""
    G, N = row.shape
    Z = len(NOISE)
    R, q = len(RADII), int(dims[0])
    lsurv = np.ascontiguousarray(np.log([noise_tail(n, RADII) for n in range(1, int(dims.sum()) + 1)]))
    pos = np.minimum(np.interp(ZFINE, NOISE, np.arange(Z, dtype=np.float64)), Z - 1.000001)
    T_obs = np.ascontiguousarray(T_obs, dtype=np.float64)
    out = np.ones(G, dtype=np.float64)
    if lib is not None:
        roots = (ctypes.c_void_p * N)(*(ctypes.cast(_ptr(a), ctypes.c_void_p) for a in rE))
        lib.law_sum_indexed_c(N, G, _ptr(dims), Z, R, ndir, roots, _ptr(row), _ptr(share), None if corr is None else _ptr(corr), _ptr(pos), len(pos), ZMAX, _ptr(RADII), _ptr(lsurv),
                              _ptr(ident), seed, EVERYWHERE, ENOUGH, MOST, TURNS, STEPS, _ptr(T_obs), _ptr(out))
        return out
    for g in range(G):
        on = np.flatnonzero(row[g] >= 0)
        n = on.size
        if n == 0:
            continue
        dn, sg = dims[on], share[g, on]
        M, use = int(dn.sum()), np.arange(q)[:, None] < dn[None]
        ls, tg = lsurv[M - 1], float(T_obs[g])
        C = np.eye(n) if corr is None else np.sqrt(np.outer(sg, sg)) * corr[np.ix_(on, on)]
        np.fill_diagonal(C, 1.0)
        Q = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1):
                t = C[i, j] - Q[i, :j] @ Q[j, :j]
                Q[i, j] = math.sqrt(max(t, 1e-6)) if i == j else t / Q[j, j]
        tables = np.stack([rE[i][row[g, i]] for i in on])  # (n, Z)

        def passes(size):
            """Where along each direction, given by the size of every state's score at radius one, the sum comes to T: log of the null beyond, and the radius."""
            x = np.minimum(size[:, :, None] * RADII[None, None] * ((len(pos) - 1) / ZMAX), len(pos) - 1.000001)
            i_x = x.astype(int)
            zp = pos[i_x] + (x - i_x) * (pos[i_x + 1] - pos[i_x])
            zi = np.minimum(zp.astype(int), Z - 2)
            each = np.arange(n)[None, :, None]
            vals = tables[each, zi] + (zp - zi) * (tables[each, zi + 1] - tables[each, zi])
            s = np.sum(vals * vals, axis=1)  # (directions, R)
            return np.array([(0.0, RADII[0]) if tg <= a[0] else (ls[-1], RADII[-1]) if tg >= a[-1] else (np.interp(tg, a, ls), np.interp(tg, a, RADII)) for a in s]).T

        def value(z):
            """Evidence of every state at the size z of its score, along the grids as above."""
            x = np.minimum(z * ((len(pos) - 1) / ZMAX), len(pos) - 1.000001)
            i_x = x.astype(int)
            zp = pos[i_x] + (x - i_x) * (pos[i_x + 1] - pos[i_x])
            zi = np.minimum(zp.astype(int), Z - 2)
            return (tables[np.arange(n), zi] + (zp - zi) * (tables[np.arange(n), zi + 1].astype(np.float64) - tables[np.arange(n), zi])) ** 2

        def together(add):
            """The axis on which every state changes by so much, in every coefficient."""
            s = np.stack([add[u] @ Q[u] for u in use])
            return s / np.maximum(np.linalg.norm(s, axis=1), 1e-300)[:, None]

        axes = np.zeros((n + 1, q, n))
        axes[:n] = Q[:, None] * use.T[:, :, None]
        z = Q @ together(np.ones(n))[0]  # all alike, then each as much as it adds to the sum where that comes to T
        z = z * passes(np.abs(z)[None])[1, 0]
        axes[n] = together(value(np.abs(z)) * z / np.maximum(z * z, 1e-12))
        often, far = passes(np.abs(np.vstack([C, Q @ axes[n, 0]])))
        often, far = np.exp(often - often.max()), np.maximum(far, 1.0)
        often /= often.sum()
        until, rank = np.cumsum(often), np.r_[dn, dn[0]]
        thin = (1.0 - EVERYWHERE) * often / far ** rank
        with np.errstate(over="ignore"):
            start = np.uint64(np.int64(seed)) + _mix(np.atleast_1d(ident[g]).astype(np.uint64))[0]
        total, squares, drawn, before, tilt = 0.0, 0.0, 0, 0, None
        while True:
            with np.errstate(over="ignore"):
                key = start + np.arange(before + drawn, before + drawn + ndir, dtype=np.uint64) * np.uint64(2 * N * q + 2)
                U = np.stack([np.sqrt(-2.0 * np.log(_unit(key + np.uint64(2 * i)))) * np.cos(2.0 * math.pi * _unit(key + np.uint64(2 * i + 1))) for i in range(n * q)], axis=1).reshape(ndir, q, n) * use
                pick = (np.arange(ndir) + _unit(key + np.uint64(2 * N * q))) / ndir
            k = np.minimum(np.searchsorted(until, (pick - EVERYWHERE) / (1.0 - EVERYWHERE), side="right"), n)
            along = np.einsum("hqn,hqn->hq", U, axes[k])[:, :, None] * axes[k]
            bent = pick >= EVERYWHERE
            if tilt is not None:
                own = bent & (k == n)
                for e in range(q):
                    U[own, e] = np.linalg.solve(tilt[0][e].T, U[own, e].T).T
                bent &= k < n
            U = U + np.where(bent, far[k] - 1.0, 0.0)[:, None, None] * along
            U /= np.sqrt(np.sum(U ** 2, axis=(1, 2)))[:, None, None]
            near = np.sum(np.einsum("hqn,kqn->hkq", U, axes) ** 2, axis=2)
            less = 1.0 - near * (1.0 - 1.0 / far ** 2)
            if tilt is not None:
                less[:, n] = np.maximum(1.0 - near[:, :n] @ tilt[1], 1e-300)
            v = np.exp(passes(np.sqrt(near[:, :n]))[0]) / (EVERYWHERE + np.sum(thin * less ** (-0.5 * M), axis=1))
            total, squares, drawn = total + float(np.sum(v)), squares + float(np.sum(v * v)), drawn + ndir
            p = total / drawn
            if not (squares / drawn - p * p) / drawn > ENOUGH ** 2 * p * p or drawn >= MOST:
                break
            if tilt is None and drawn >= 2 * n:  # as much work as to look where the sum comes from
                L, _, mass = tilt = _tilted(Q, use, tables, tg, pos)
                often = np.append([np.interp(far[i], RADII, lsurv[dn[i] - 1]) for i in range(n)], mass)
                often = np.exp(often - often.max())
                often = 0.5 * often / often.sum() + 0.25 * np.append(often[:n] / max(often[:n].sum(), 1e-300), 1.0)
                until = np.cumsum(often)
                thin = (1.0 - EVERYWHERE) * often / np.append(far[:n] ** dn, 1.0 / np.prod([np.prod(np.diag(a)) for a in L]))
                total, squares, drawn, before = 0.0, 0.0, 0, before + drawn
        out[g] = min(max(p, 1e-300), 1.0)
    return out


def summed_pvalues(nodes, G, *, directions=64, seed=0, backend="auto"):
    """Evidence summed over nodes, and per gene the p-value of a change in any node under noise that donors share, for genes 0..G-1 (zero cross-gene pooling!)."""
    nodes = sorted(nodes, key=lambda n: (-n["q"], n["molecules"].sum(), n["evidence"].sum()))
    N, Z = len(nodes), len(NOISE)
    dims = np.array([n["q"] for n in nodes], dtype=np.int64)
    has, T, share, size = np.zeros((G, N), dtype=np.uint8), np.zeros(G), np.zeros((G, N)), np.zeros(G)
    p = np.ones(G)
    single_p = np.ones(G)
    for i, n in enumerate(nodes):
        ix = n["genes"]
        has[ix, i], share[ix, i] = 1, n["share"]
        T[ix] += n.get("beyond", n["evidence"])
        size[ix] += n["molecules"]
        single_p[ix] = n["p_own"]
    cnt = has.sum(axis=1)
    only1 = np.flatnonzero(cnt == 1)
    if only1.size:
        p[only1] = single_p[only1]
    multi = np.flatnonzero(cnt >= 2)
    if multi.size:
        place = np.zeros(G, dtype=np.int64)
        place[multi] = np.arange(multi.size)
        # Each gene asks only the states that measured it. Keep local row
        # numbers; the root-evidence tables already belong to those states.
        row = np.full((multi.size, N), -1, dtype=np.int64)
        rE = []
        for i, n in enumerate(nodes):
            ix = n["genes"]
            table = np.require(n["rE"], dtype=np.float32, requirements=["C", "A"])
            if table.shape != (len(ix), Z):
                raise ValueError("Root evidence needs one grid per gene.")
            rE.append(table)
            local = np.flatnonzero(cnt[ix] >= 2)
            row[place[ix[local]], i] = local
        share_m = np.ascontiguousarray(share[multi])
        sz_m = np.log(np.maximum(size[multi], 1e-300))
        ident = np.round((sz_m - np.median(sz_m)) * 1e6).astype(np.int64)
        # Two questions with powers that complement each other: do states change together (their plain sum), does one change against what its donors do elsewhere (the sum of independent scores)
        lib = _lib(backend)
        corr, donors = noise_correlation(nodes, G, lib)
        asked = [_sum_own(rE, row, share_m, dims, c, ident, np.ascontiguousarray(v), directions, seed, lib) for c, v in zip((corr, None), _summed_scores(nodes, row, share_m, donors, rE, lib))]
        p[multi] = _either(asked, np.ones((2, len(multi)), dtype=bool))
    return T, p

def standard_average(nodes, share, D, G, lib):
    """Every donor's expression averaged over states with one composition for all donors, as a count with its exposure. Of every node: genes, unit, rate (counts
    over exposure of every gene), size (log, of every donor), again (reads counts and log exposures relative to the sizes); share: part of every state in the common composition.
    A change in the share of cell types cannot move it. The mean rate of a gene stays in its exposure: how much donors vary is learned from genes of like rate."""
    s = np.zeros((len(nodes), G))
    for a, n in enumerate(nodes):
        s[a, n["genes"]] = share[a] * n["rate"]
    level = np.maximum(s.sum(axis=0), 1e-300)
    s /= level
    num, den, var = np.zeros((D, G)), np.zeros((D, G)), np.zeros((D, G))
    for a, n in enumerate(nodes):
        C, off = n["again"]()
        size, part = np.exp(n["log_size"]), np.ascontiguousarray(s[a, n["genes"]])
        if lib is not None:
            unit, genes, rate = (np.ascontiguousarray(n[k]) for k in ("unit", "genes", "rate"))
            lib.law_average_c(*C.shape, *C.native(), _ptr(size), _ptr(off), _ptr(rate), _ptr(part), _ptr(unit), _ptr(genes), G, _ptr(num), _ptr(den), _ptr(var))
            continue
        exposure = np.broadcast_to(size[:, None], C.shape) if off is None else size[:, None] * np.exp(off)
        mu, at, sk = np.maximum(exposure * n["rate"], 1e-12), np.ix_(n["unit"], n["genes"]), np.where(exposure > 0.0, part, 0.0)
        num[at] += sk * (C.dense() / mu)
        den[at] += sk
        var[at] += sk ** 2 / mu
    for d in range(D):  # in place, one donor after the other: these are the largest arrays of the whole analysis
        information = np.where(den[d] > 0, den[d] ** 2 / np.maximum(var[d], 1e-300), 0.0)
        num[d] = information * num[d] / np.maximum(den[d], 1e-300)
        den[d] = information / level
    return num, den, s


# ---------------------------------------------------------------------------
# 0/1 detections
# ---------------------------------------------------------------------------
def _gram(X, w, lib):
    """Information of every gene: sum over donors of X_i w X_j, (G, p, p). w: donors x genes."""
    if lib is None:
        return np.einsum("di,dg,dj->gij", X, w, X)
    X, w = np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64)
    F = np.empty((w.shape[1], X.shape[1], X.shape[1]))
    lib.law_gram_c(*w.shape, X.shape[1], _ptr(X), _ptr(w), _ptr(F))
    return F


def _depth_bins(n):
    """Cells grouped by their number of detected genes, in steps of 5%."""
    x = np.log(n)
    lo, width = float(x.min()), max((float(x.max()) - float(x.min())) / 256.0, 0.05)
    b = np.floor((x - lo) / width + 1e-9).astype(np.int64)
    u, inv = np.unique(b, return_inverse=True)
    return inv.ravel(), np.bincount(inv.ravel(), weights=n) / np.bincount(inv.ravel()), len(u)


def detection_counts(n, donor, C, X, lib=None):
    """Detections of one state as counts for the count model.

    A cell of depth l shows a gene of rate r with probability 1 - exp(-l r). Depth comes from the cell's number of detected genes under one rate
    per gene. Each donor is expanded around the level eta that the design predicts for it: with information I and score U at eta, I + U behaves as
    a Poisson count with exposure I exp(-eta); it is the number of detections and the summed depth when detection is rare, and stays finite when
    every cell is positive. Returns counts, log exposures and every donor's mean log depth.
    n: detected genes of every cell; donor: 0..D-1; C: donors x genes, number of cells that show the gene; X: design (donors x columns)."""
    D, G = C.shape
    b, nb, B = _depth_bins(np.asarray(n, dtype=np.float64))
    M = np.zeros((D, B))
    np.add.at(M, (donor, b), 1.0)
    m = M.sum(axis=0)
    N, many = np.unique(C.sum(axis=0), return_counts=True)  # genes that equally many cells show have one rate
    l = nb / float(m @ nb / m.sum())
    lam = -np.log1p(-np.minimum(N / m.sum(), 1.0 - 0.5 / m.sum()))
    for _ in range(200):  # depth of every bin and rate of every gene: both margins matched
        E = np.exp(-np.outer(l, lam))
        lam = np.maximum(lam - (m @ (1.0 - E) - N) / np.maximum((m * l) @ E, 1e-300), 0.2 * lam)
        E = np.exp(-np.outer(l, lam))
        new = np.maximum(l - ((1.0 - E) @ many - nb) / np.maximum(E @ (many * lam), 1e-300), 0.2 * l)
        s = float(m @ new / m.sum())
        step = float(np.max(np.abs(np.log(new / s / l))))
        l, lam = new / s, lam * s
        if step < 1e-8:
            break
    cells = M.sum(axis=1)
    depth = (M @ np.log(l)) / cells
    # mean detections, their slope in eta and their variance, for every donor on a fine grid of eta
    eta = np.linspace(-25.0, math.log(60.0 / float(l.min())), 4001)
    r = np.outer(np.exp(eta), l)
    q = np.exp(-r)
    lmu, lsl, lva = (np.log(np.maximum(a @ M.T, 1e-300)) for a in (-np.expm1(-r), r * q, -np.expm1(-r) * q))

    def at(e):
        e = np.clip(e, eta[0], eta[-1])
        return (np.exp(np.stack([np.interp(e[d], eta, t[:, d]) for d in range(D)])) for t in (lmu, lsl, lva))

    p = X.shape[1]
    h = p / (2.0 * D)  # half a detected and half an undetected cell per coefficient, spread over the donors
    part = cells / (cells + 2.0 * h)
    coef = np.linalg.pinv(X) @ np.repeat(np.log(np.maximum(np.einsum("dg,d->g", C, part) + h * part.sum(), 1e-300) / float(cells @ np.exp(depth)))[None], D, axis=0)
    if lib is not None:
        tab, first, x, seen = (np.ascontiguousarray(a, dtype=np.float64) for a in (np.stack([lmu.T, lsl.T, lva.T]), coef, X, C))
        count, off = np.empty((D, G)), np.empty((D, G))
        lib.law_detect_c(D, G, p, _ptr(x), _ptr(seen), h, _ptr(part), len(eta), _ptr(eta), _ptr(tab), _ptr(first), _ptr(count), _ptr(off))
        return count, off, depth
    y = (C + h) * part[:, None]
    for _ in range(100):
        mu, sl, va = at(X @ coef)
        w = sl / np.maximum(va, 1e-300)
        F = np.einsum("di,dg,dj->gij", X, sl * w, X) + 1e-12 * np.eye(p)
        step = np.linalg.solve(F, np.einsum("di,dg->gi", X, (y - mu) * w)[:, :, None])[:, :, 0].T
        big = np.max(np.abs(X @ step), axis=0)
        coef = coef + step * np.where(big <= 1.0, 1.0, 1.0 / np.maximum(big, 1e-300))
        if float(big.max()) < 1e-8:
            break
    e = X @ coef
    mu, sl, va = at(e)
    w = sl / np.maximum(va, 1e-300)
    info = sl * w
    return np.maximum(info + (C - mu) * w, 0.0), np.log(np.maximum(info, 1e-300)) - np.clip(e, eta[0], eta[-1]), depth


# ---------------------------------------------------------------------------
# Whole analysis
# ---------------------------------------------------------------------------
def _averaged(X, inv, first):
    """Mean row of every group; exact for groups of equal rows."""
    a = np.zeros((len(first), X.shape[1]))
    np.add.at(a, inv, X - X[first[inv]])
    return X[first] + a / np.bincount(inv)[:, None]


def comparisons(X0, X1, block):
    """The independent comparisons a design offers. Without blocks: samples with each other. With blocks (patients, say) every block enters one of two:
    "within", its samples compared with each other, if the tested columns vary inside it; "between", the block as one sample, if they do not. Repeated
    samples of a block under one condition are one sample. If no residual is left within (a single pair, say), all samples are compared with each other
    ("apart") where the common level of a block can only make that comparison more exact than it looks; else blocks are single samples. Each comparison:
    kind, rows used, sample that every row belongs to, first row of every sample, design (covariates averaged over the rows of a sample), number of tested
    columns, factor back to the unit."""
    D = len(X1)
    if block is None:
        block, inside, same = np.arange(D), np.zeros(D, dtype=bool), None
    else:
        _, first, block = np.unique(block, return_index=True, return_inverse=True)
        block = block.ravel()
        varies_x1 = np.zeros(len(first), dtype=bool)
        np.logical_or.at(varies_x1, block, np.any(X1 != X1[first[block]], axis=1))
        if varies_x1.any():
            full_X = np.column_stack([X0, X1])
            varies = np.zeros(len(first), dtype=bool)
            np.logical_or.at(varies, block, np.any(full_X != full_X[first[block]], axis=1))
        else:
            varies = varies_x1
        inside, same = varies[block], np.unique(np.column_stack([block, X0, X1]), axis=0, return_inverse=True)[1].ravel()

    def one(kind, rows, sample):
        _, first, inv = np.unique(sample[rows], return_index=True, return_inverse=True)
        inv, first = np.argsort(np.argsort(first))[inv.ravel()], np.sort(first)  # samples in the order of their first rows
        d = orthogonal_design(_averaged(X0[rows], inv, first), _averaged(X1[rows], inv, first), block[rows[first]] if kind == "within" else None)
        return [] if d is None else [(kind, rows, inv, rows[first], *d)]

    if not inside.any():
        return one("between", np.arange(D), block)
    within = one("within", np.flatnonzero(inside), same)
    if within:
        return within + one("between", np.flatnonzero(~inside), block)
    apart = one("apart", np.arange(D), same)
    if apart:
        _, _, _, head, X, dims, _ = apart[0]
        total = np.zeros((len(first), dims))
        np.add.at(total, block[head], X[:, -dims:])
        if np.sum(total ** 2) <= np.sum(X[:, -dims:] ** 2) * (1.0 + 1e-9):  # effect = sum of X y: variance of the levels of blocks, then of the samples
            return apart
    return one("between", np.arange(D), block)


def testable(X0, X1, block=None, replicated=False):
    """Whether a design can estimate something of what is tested, with a residual left; `replicated`: also when any one unit (a sample, or a block with all
    its samples) is left out."""
    parts = comparisons(X0, X1, block)
    if not parts or not replicated:
        return bool(parts)
    unit = np.arange(len(X1)) if block is None else np.unique(block, return_inverse=True)[1].ravel()
    n = int(unit.max()) + 1
    doubt = np.ones(n, dtype=bool)
    for kind, _, _, head, X, _, _ in parts:  # a unit that carries less than half of any direction can go, if a residual is left without it
        own, inside = unit[head], int(kind == "within")
        size = np.bincount(own, minlength=n)
        Q = X[:, np.count_nonzero(size) * inside:]  # without the levels of the blocks
        weight = np.bincount(own, weights=np.sum((Q / np.linalg.norm(Q, axis=0)) ** 2, axis=1), minlength=n)
        doubt &= (weight >= 0.5) | (size - inside * (size > 0) >= X.shape[0] - X.shape[1])
    return all(comparisons(X0[unit != u], X1[unit != u], None if block is None else block[unit != u]) for u in np.flatnonzero(doubt))


def _cell_line(st, k, rows, ratio=False):
    """The cells of every given donor in state k, for a line through their sizes (D, 9), plus curvature `n - 1 - fourth` for the affine fitted-share exposure."""
    n, L, S2, S3, S4 = (np.asarray(st[x][k], dtype=np.float64)[rows] for x in ("full", "L", "S2", "S3", "S4"))
    t2, t3, t4, rest = n * S2 / L ** 2, n ** 2 * S3 / L ** 3, n ** 3 * S4 / L ** 4, np.maximum(n - 1.0, 1.0)
    line = t2 - 1.0 > 1e-12
    c2, most = np.where(line, t2 - 1.0, 0.0), np.maximum(n - 2.0, 0.0) / np.sqrt(rest)
    c, per, none = np.sqrt(c2), 1.0 / np.sqrt(np.where(line, c2, 1.0)), np.zeros(len(n))
    third = np.clip((t3 - 3.0 * t2 + 2.0) * per ** 3, -most, most)
    fourth = np.clip((t4 - 4.0 * t3 + 6.0 * t2 - 3.0) * per ** 4, 1.0 + third ** 2, np.maximum(n - 2.0 + 1.0 / rest, 1.0 + third ** 2))
    third, fourth = (np.where(line, np.round(x * 2.0 ** 20) * 2.0 ** -20, 0.0) for x in (third, fourth))
    if ratio:
        kind, w = (c, none + 1.0, c2, none), (1.0 + c2) * (n - 1.0 + c2) - 2.0 * c2 * (2.0 + c * third)
    else:
        kind, w = (none, none, line, third), n - 1.0 - line - 2.0 * c * third + c2 * (n - 1.0 - fourth)
    Z = np.ascontiguousarray(np.column_stack([1.0 / L, n, np.where(line, per, 0.0), *kind, np.maximum(w, 0.0) / n ** 2, S2 / L ** 2]))
    return Z, np.ascontiguousarray(n - 1.0 - fourth, dtype=np.float64)

def _cells(st, k, rows, ratio=False):
    return _cell_line(st, k, rows, ratio)[0]


def _line_shares(S, yl, Z, curvature):
    """Sums of squared fitted shares around the affine count-vs-depth line, after and before residual projection."""
    il, n, ic, line, skew = (Z[:, i:i + 1] for i in (0, 1, 2, 5, 6))
    u = ic * (il * yl - S / n)
    r = np.divide(n * u, S, out=np.zeros_like(u), where=S > 0.0)
    w = n - 1.0 - line - 2.0 * skew * r + curvature[:, None] * r ** 2
    return np.maximum(w, 0.0) / n ** 2, (1.0 + r ** 2) / n

def _left(S, y2, yl, Z):
    """Squared residuals of the counts from the line, and what copies turn into what they are without variation (NumPy; compiled: Cells::of)."""
    il, n, ic, slope, held, less, skew = (Z[:, i:i + 1] for i in range(7))
    a = S / n
    u = ic * (il * yl - a)
    return y2 - n * (a * a + u * u - held * (u - slope * a) ** 2), (n - 1.0 - less) * a - skew * u


def _begin(F, x, B, n, lib):
    """Where the Fano factors F of the genes begin as the count per cell x falls: F = k + slope x by least absolute deviations, k and slope in turns. A gene strays from that line by its noise with k
    copies, k sqrt(k / B + 2 / n) for B counts in n cells, and by its own variation, slope x. Returns k, slope, and the noise of every gene."""
    middle = lambda y, w: float(weighted_medians(np.ascontiguousarray(y)[None], np.ascontiguousarray(w)[None], lib)[0])
    k, slope = max(middle(F, np.sqrt(B)), 1.0), 0.0
    for _ in range(200):
        last, noise = (k, slope), k * np.sqrt(k / B + 2.0 / n)
        slope = max(middle((F - k) / x, x / (noise + slope * x)), 0.0)
        k = max(middle(F - slope * x, 1.0 / (noise + slope * x)), 1.0)
        if abs(k - last[0]) <= 1e-7 * k and abs(slope - last[1]) <= 1e-7 * slope:
            break
    return k, slope, k * np.sqrt(k / B + 2.0 / n)


def copies_per_molecule(st, k, lib=None):
    """Per-donor Fano copies per molecule (1.0 for raw integer UMI counts; 2k-1 for Geometric-k PCR reads; k for scaled reads).

    Uses strictly per-donor information — NEVER pooling biological dispersion psi_g across arms/donors!
    1. When cell-level integrated PGF quadratic (d_g, b_g, a_g) is available on integer counts (n >= 3 cells):
       solves the exact leave-one-cell-out integrated PGF identity A*c^2 + B*c + D = 0 with across-gene sandwich SE
       continuous Bayes-factor shrinkage toward c = 0 (raw UMI), giving exact 1.000 on raw UMI (even under 40v280
       unequal cells, 108-gene expression shifts, or 100% differential dispersion) and exact 2c+1 on PCR reads!
    2. Otherwise (non-integer counts or synthetic sufficient-stat dicts without cell-level PGF): falls back strictly
       to each donor's OWN low-mean Fano intercept `_begin(F_d, x_d, B_d)` (still zero cross-arm psi_g pooling!).
    """
    _cc = st.get("_cpm_cache")
    if _cc is not None and int(k) in _cc:
        return _cc[int(k)].copy()
    out, on = np.ones(len(st["L"][k])), np.flatnonzero(np.asarray(st["full"][k]) >= 2)
    if st["squares"] is None or on.size == 0:
        return out
    y2, yl = st["squares"](k)
    pgf_fn = getattr(st["squares"], "pgf_integral", None)
    reduce_fn = getattr(st["squares"], "pgf_summary", None)
    pgf = compact = None
    C = st["C"][k]
    if pgf_fn is not None and float(st.get("frac_non_int", 0.0)) < 1e-6:
        if reduce_fn is not None:
            compact = reduce_fn(k, C, y2)
        if compact is None:
            pgf = pgf_fn(k, np.asarray(C, dtype=np.float64), y2)
    unit = compact[1] if compact is not None else pgf[3] if pgf is not None else None
    n_cells = np.asarray(st["full"][k], dtype=np.float64)
    g_n = C.shape[1]
    needed, capped = [], []
    for d in on:
        d = int(d)
        used_pgf = False
        if unit is not None and float(n_cells[d]) >= 3.0 and int(unit[d]) == 1:
            if compact is not None:
                D_s, B_s, A_s, squares = map(float, compact[0][d])
            else:
                s_d = Counts(C, [d]).dense()[0]
                w_bal = 1.0 / (s_d * s_d + float(n_cells[d]))
                d_g, b_g, a_g = (pgf[j][d] * w_bal for j in range(3))
                D_s, B_s, A_s = float(d_g.sum()), float(b_g.sum()), float(a_g.sum())
                squares = float(np.sum((d_g - d_g.mean()) ** 2))
            if not (A_s == 0.0 and B_s >= 0.0):
                raw = B_s * B_s - 4.0 * A_s * D_s
                if A_s == 0.0:
                    x_root = -D_s / B_s
                elif raw < 0.0:
                    x_root = -B_s / (2.0 * A_s)
                elif B_s < 0.0:
                    x_root = (2.0 * D_s) / (-B_s + math.sqrt(raw))
                else:
                    x_root = (-B_s - math.sqrt(raw)) / (2.0 * A_s)
                if x_root <= 0.0:
                    out[d] = 1.0
                else:
                    se_D = math.sqrt(squares * (g_n / max(g_n - 1, 1)))
                    if se_D <= 1e-30 or D_s <= 0.0:
                        out[d] = 1.0
                    else:
                        z_0 = D_s / se_D
                        se_c = se_D / max(abs(B_s), 1e-30)
                        log_bf = 0.5 * (z_0 * z_0) / (1.0 + se_c * se_c) - 0.5 * math.log(1.0 + 1.0 / max(se_c * se_c, 1e-12))
                        w_amp = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, log_bf))))
                        out[d] = max(1.0, 1.0 + 2.0 * w_amp * x_root)
                        if out[d] > 1.0 + 1e-12:
                            capped.append(d)
                used_pgf = True
        if not used_pgf:
            needed.append(d)
    check_d = needed + capped
    if not check_d:
        return _even(out)
    cap_set = set(capped)
    counts, Z = Counts(C, check_d), _cells(st, k, check_d)
    if lib is not None:
        y2_c, yl_c = (np.ascontiguousarray(a, dtype=np.float64) for a in (y2, yl))
        if y2_c.shape != counts.source.shape or yl_c.shape != counts.source.shape:
            raise ValueError("Count and moment arrays must have the same donor and gene dimensions.")
        k_c = np.empty(len(check_d), dtype=np.float64)
        lib.law_per_donor_scan_c(*counts.shape, counts.source.ctypes.data_as(ctypes.c_void_p), counts.source.itemsize,
                                 _ptr(counts.rows), _ptr(y2_c), _ptr(yl_c), _ptr(Z), _ptr(k_c))
        for idx_d, d in enumerate(check_d):
            if not np.isfinite(k_c[idx_d]):
                if d not in cap_set:
                    out[d] = 1.0
                continue
            b_val = max(float(k_c[idx_d]), 1.0)
            out[d] = min(out[d], b_val) if d in cap_set else b_val
    else:
        S = counts.dense()
        T_mat, b_mat = _left(S, y2[check_d], yl[check_d], Z)
        q_mat = Z[:, 7:8] / np.maximum(1.0 - Z[:, 8:], 1e-300) * np.maximum(S * S - y2[check_d], 0.0)
        for idx_d, d in enumerate(check_d):
            Bd, Td, Qd = b_mat[idx_d], T_mat[idx_d], q_mat[idx_d]
            seen = np.flatnonzero((Bd > 1e-9 * np.max(Bd, initial=0.0)) & (Qd > 0.0))
            if seen.size >= 3:
                Fd = 1.0 + (Td[seen] - Bd[seen]) / Bd[seen]
                xd = Qd[seen] / Bd[seen]
                first_d, _, _ = _begin(Fd, xd, Bd[seen], float(Z[idx_d, 1]), lib)
                b_val = max(float(first_d), 1.0)
                out[d] = min(out[d], b_val) if d in cap_set else b_val
            elif d not in cap_set:
                out[d] = 1.0
    res_c = _even(out)
    st.setdefault("_cpm_cache", {})[int(k)] = res_c
    return res_c.copy()

def _exposed(st, k, rows, genes, off, wt, copies, lib, brief=False):
    """Molecules of the given donors and genes in one state, sizes, log exposures relative to them, variance added within donors (left out if brief), weights.

    A donor of few cells tells less than one of many: with psi, the squared coefficient of variation between the cells of a donor, and rho, one over the effective number of
    its cells, its mean varies by log(1 + psi rho) more. psi comes from all donors' pairs of molecules that share a cell; one more pair with the typical ratio settles
    genes with few."""
    L, within = np.asarray(st["L"][k], dtype=np.float64)[rows], None
    if st.get("squares") is not None and not brief:
        c, e = _pairs(st, k, rows, genes, None, None, copies, lib, True)
        on = e > 0.0
        if on.any():
            typical = weighted_median(c[on] / e[on], e[on] / (1.0 + e[on]))
            within = np.asarray(st["S2"][k], dtype=np.float64)[rows] / L ** 2, np.maximum((c + typical) / (e + 1.0) - 1.0, 0.0)
    at = np.ix_(rows, genes)
    return Counts(st["C"][k], rows, genes, copies[rows]), L / copies[rows], None if off is None else off[at], within, None if wt is None else wt[at]


def _pairs(st, k, rows, genes, off, wt, copies, lib, together=False):
    """The variation between the cells of a donor as a count with an exposure. If cells differed in size only, S molecules would fall into cells in proportion to size, and e = S (S - 1) w / 2 pairs
    would share one, w = sum of squared relative sizes (as far as they are free, see `_cells`). The squared residuals of the counts tell how many do: e (1 + psi), psi = squared coefficient of
    variation between cells. Copies of one molecule are pairs, too, (copies - 1) / 2 copies for every molecule that is free. All pairs together are a count: never negative, and Poisson if psi = 0, at
    any depth, number and size of cells. Its exposure is what it would be if psi were that of all donors together. Its variance on the log scale is larger by 2 psi (psi + 2 / m) rho / (1 + psi) for
    gamma cells of m molecules, times the squared share of pairs that are no copies. together: only the sums over donors of pairs that are no copies, and of e, for the variance of the donors' means; these are
    ratios of sums over cells (see _cells)."""
    C, (y2, yl) = Counts(st["C"][k], rows, genes, copies[rows]), st["squares"](k)
    Z, curvature = _cell_line(st, k, rows, together)
    if lib is not None:
        both, out = [np.empty(C.shape[1]) for _ in range(2)], [None] * 3 if together else [np.empty(C.shape) for _ in range(3)]
        lib.law_pairs_line_c(*C.shape, *C.native(), _ptr(y2), _ptr(yl), _ptr(Z), _ptr(curvature), *map(_ptr, out), *map(_ptr, both))
        if together:
            return both
        c, le, pc = out
    else:
        at, kd, m = np.ix_(rows, genes), copies[rows][:, None], C.dense()
        S, cross = np.asarray(st["C"][k], dtype=np.float64)[at], yl[at]
        T, b = _left(S, y2[at], cross, Z)
        w, rho = (Z[:, 7:8], Z[:, 8:]) if together else _line_shares(S, cross, Z, curvature)
        e = np.maximum(m * (m - 1.0), 0.0) * w / 2.0
        c, b = (np.where(e > 0.0, x, 0.0) for x in (np.maximum(e + (T - b) / (2.0 * kd ** 2), 0.0), (kd - 1.0) * b / (2.0 * kd ** 2)))
        if together:
            return (c - b).sum(axis=0), e.sum(axis=0)
        typical = np.maximum((c - b).sum(axis=0) / np.maximum(e.sum(axis=0), 1e-300), 0.0)
        psi = np.maximum(np.maximum(np.where(e > 0.0, (c - b) / np.maximum(e, 1e-300), 1.0), typical) - 1.0, 0.0)  # of the donor or of all together, whichever is larger
        here, mean = e * (1.0 + psi), e * typical + b
        pc = (here / np.maximum(here + b, 1e-300)) ** 2 * np.minimum(2.0 * psi * (psi + 2.0 / np.maximum(m * rho, 1e-300)) * rho / (1.0 + psi), 1e3)
        c = np.where(mean > 0.0, c, 0.0)
        with np.errstate(divide="ignore"):
            le = np.log(mean)
    return c, np.ones(len(rows)), le, pc, None if wt is None else wt[np.ix_(rows, genes)]


def _read(st, k, there, genes, rows, inv, head, X, off, wt, copies, cells, spread, lib, brief=False, independent=True):
    """What one comparison of state k is fitted on: counts, sizes, log exposures, variance added within samples (not if brief), weights, log depth.
    there: samples with cells; rows: those of the comparison; inv: the unit of each; head: first row of every unit."""
    at, dep = there[rows], None
    if spread and independent and cells is None and wt is None and off is None and len(head) == len(rows) and lib is not None:
        pairs = _PairTable.make(st, k, at, genes, copies, lib)
        if pairs is not None:
            return pairs, np.ones(len(at)), None, None, None, None
    if cells is None:
        C, L, o, pc, w = _pairs(st, k, at, genes, off, wt, copies, lib) if spread else _exposed(st, k, at, genes, off, wt, copies, lib, brief)
    else:
        state, donor, n = cells
        c = (state == k) & (n > 0)
        where = np.full(len(st["L"][k]), -1)
        where[there] = np.arange(there.size)
        full = np.zeros((there.size, X.shape[1]))
        full[rows] = X[inv]
        rest = np.setdiff1d(np.arange(there.size), rows)  # samples outside this comparison keep levels of their own
        full = np.column_stack([full, np.eye(there.size)[:, rest]])
        C, o, dep = (a[rows] for a in detection_counts(n[c], where[donor[c]], np.asarray(st["C"][k], dtype=np.float64)[np.ix_(there, genes)], full, lib))
        L, pc, o, w = np.ones(rows.size), None, o if off is None else o + off[np.ix_(at, genes)], None if wt is None else wt[np.ix_(at, genes)]
    if len(head) < len(rows):
        C, pc = C.dense() if isinstance(C, Counts) else C, np.log1p(np.outer(*pc)) if isinstance(pc, tuple) else pc
        C, L, o, pc, w, dep = _merge(inv, C, L, o, pc, w, dep, None if dep is None else np.asarray(st["count"][k], dtype=np.float64)[at])
    return C if isinstance(C, Counts) else Counts(C), L, o, pc, w, dep


def _merge(inv, C, L, off, pc, wt, depth=None, cells=None):
    """Repeated samples of one unit become one sample."""
    n = int(inv.max()) + 1
    S = np.zeros((n, len(inv)))
    S[inv, np.arange(len(inv))] = 1.0
    E = L[:, None] * (np.ones_like(C) if off is None else np.exp(off))
    if wt is not None:
        w = wt / np.maximum((S.T @ (S @ (wt * E))) / np.maximum(S.T @ (S @ E), 1e-300), 1e-300)
        wt = (S @ (wt * E)) / np.maximum(S @ E, 1e-300)
        C, E = C * w, E * w
    Eb, Lb = S @ E, S @ L
    pcb = None if pc is None else (S @ (E ** 2 * pc)) / np.maximum(Eb ** 2, 1e-300)
    if depth is not None:
        depth = (S @ (depth * cells.reshape(-1, *[1] * (depth.ndim - 1)))) / np.maximum(S @ cells, 1e-300).reshape(-1, *[1] * (depth.ndim - 1))
    with np.errstate(divide="ignore"):
        return S @ C, Lb, np.log(Eb / Lb[:, None]), pcb, wt, depth


def _estimable(X, q, live, lib):
    """Genes whose tested coefficients can be estimated, with a residual left, from the samples that tell something about them."""
    U, (D, G) = np.ascontiguousarray(X / np.linalg.norm(X, axis=0)), live.shape
    if lib is not None:
        live, ok = np.ascontiguousarray(live, dtype=np.float64), np.empty(G, dtype=np.uint8)
        lib.law_estimable_c(D, G, X.shape[1], q, _ptr(U), _ptr(live), _ptr(ok))
        return ok.astype(bool)
    live, p = live > 0.0, X.shape[1]
    ok, some = np.ones(G, dtype=bool), np.flatnonzero(~live.all(axis=0))
    for s in range(0, some.size, 4096):
        g = some[s:s + 4096]
        A = np.einsum("di,dg,dj->gij", U, live[:, g].astype(np.float64), U)
        full, rest = ((np.linalg.eigvalsh(B) > 1e-9).sum(axis=1) if B.shape[1] else 0 for B in (A, A[:, :p - q, :p - q]))
        ok[g] = (full - rest == q) & (live[:, g].sum(axis=0) > full)
    return ok


def _relative(w):
    """Weights of every gene relative to their mean over the samples that count: only ratios of weights carry meaning."""
    if w is None:
        return None
    top = w.max(axis=0)
    w = w / np.where(top > 0, top, 1.0)
    return w / np.maximum(w.sum(axis=0) / np.maximum((w > 0).sum(axis=0), 1), 1e-300)


def _either(p, asked):
    """Exact unit-weight Cauchy combination across questions (state-level omnibus & standardized global mean)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1.0)
    w = np.asarray(asked, dtype=np.float64)
    w = w / np.maximum(w.sum(axis=0, keepdims=True), 1e-300)
    says = np.where(p < 1e-8, 1.0 / (np.pi * p), np.tan((0.5 - np.clip(p, 1e-8, 1.0 - 1e-12)) * np.pi))
    t = np.sum(w * says, axis=0)
    one = np.where(t > 1e7, 1.0 / (np.pi * np.maximum(t, 1.0)), 0.5 - np.arctan(t) / np.pi)
    return np.where(asked.sum(axis=0) > 1, one, np.min(np.where(asked, p, 1.0), axis=0))


def infer(st, states, X0, X1, *, block=None, off=None, wt=None, delta=0.0, cells=None, spread=False, backend="auto"):
    """Differential expression from the sufficient statistics of cell states.

    states: states to use; X0, X1: nuisance and tested columns of the design over all samples; block: unit of every sample when units were sampled repeatedly;
    cells: for 0/1 input (state, sample, detected genes) of every cell; spread: compare the variation between the cells of a donor instead of the level.
    Every state gives one node per comparison that the design offers to its samples; the evidence of a gene is the sum over its nodes."""
    K, (_, D, G) = len(states), st["C"].shape
    X0, X1 = (np.asarray(a, dtype=np.float64).reshape(D, -1) for a in (X0, X1))
    q = X1.shape[1]
    if q > 1 and delta > 0.0:
        raise ValueError("lfc_threshold needs a single tested coefficient (q == 1).")
    lib = _lib(backend)
    # a sample made of several rows is known by the first of them, the same one in every state
    first = {"between": np.arange(D)}
    if block is not None:
        for name, key in (("between", np.asarray(block)[:, None]), ("within", np.column_stack([block, X0, X1]))):
            _, head, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            first[name] = head[inv.ravel()]
        first["apart"] = first["within"]

    def fit(kind, read, X, dims, back, genes, unit, cluster=None):
        """One node with its genes and samples. read() gives counts, sizes, log exposures, variance added within samples, weights, log depth."""
        C, L, o, pc, w, dep = read()
        if isinstance(C, _PairTable):
            keep = C.prepare(X, dims)
        else:
            w = _relative(w)
            if o is not None and not np.isfinite(o).all():  # no exposure, no information
                here = np.isfinite(o)
                o, w = np.where(here, o, 0.0), (None if here.all() else here.astype(np.float64)) if w is None else _relative(w * here)
            total = C.totals(lib)[0]
            seen = total > 0 if w is None else np.einsum("dg,dg->g", C.dense(), w) > 0
            if w is not None:
                seen &= _estimable(X, dims, w, lib)
            keep = np.flatnonzero(seen)
        if keep.size == 0:
            return None
        node = fit_node(C, np.log(L), X, dims, keep=keep, off=o, pc=pc, wt=w, sizes=not spread, depth=dep, delta=delta / back, unit=unit, samples=D, cluster=cluster, backend=backend)
        for name, f in (("effect", back), ("shrunk", back), ("var", back ** 2)):
            node[name] = node[name] * f
        node.update(kind=kind, q=dims, genes=genes[keep], unit=unit, depth=dep[:, keep] if dep is not None and dep.ndim == 2 else dep)
        if spread:
            return node
        size = np.exp(node["log_size"])
        node["rate"] = node["molecules"] / np.maximum(np.full(keep.size, size.sum()) if o is None else size @ np.exp(o[:, keep]), 1e-300)

        def again():
            C, _, o, *_ = read(brief=True)
            return C.take(keep), None if o is None else np.ascontiguousarray(o[:, keep])

        node["again"] = again
        return node

    def pvalues(group):
        if len(group) == 1:
            e, p = np.zeros(G), np.ones(G)
            e[group[0]["genes"]], p[group[0]["genes"]] = group[0]["evidence"], group[0]["p_own"]
            return e, p
        return summed_pvalues(group, G, backend=backend)

    def effect(group):
        """log2 effect, shrunken effect, standard error, local false sign rate: comparisons weighted by their information."""
        w, b, s, l = np.zeros(G), np.zeros(G), np.zeros(G), np.ones(G)
        for n in group:
            ix, v = n["genes"], 1.0 / n["var"]
            w[ix] += v
            b[ix] += v * n["effect"]
            s[ix] += v * n["shrunk"]
            l[ix] = np.minimum(l[ix], n["lfsr"])
        ok, u = w > 0, np.where(w > 0, w, 1.0)
        return ok, b / u / LN2, s / u / LN2, 1.0 / np.sqrt(u) / LN2, l

    known = st.setdefault("copies", {})  # the same for every question asked of these sums
    has_omp = False
    cur_t = 1
    if lib is not None:
        _has_omp = getattr(lib, "law_has_openmp_c", None)
        if _has_omp is not None:
            _has_omp.restype = ctypes.c_int
            has_omp = bool(_has_omp())
        _pw = getattr(lib, "pql_workers_c", None)
        if _pw is not None:
            _pw.restype = ctypes.c_int
            cur_t = max(1, int(_pw()))

    reading = threading.Lock()  # sums over cells are kept for one state at a time: states fitted side by side read them in turn, and fit on arrays of their own

    def _forget(k=None):
        for held in (st["C"], st.get("squares")):
            if hasattr(held, "release"):
                held.release(k)

    def _read_state(k, *args, last=False, **how):
        with reading:
            out = _read(st, k, *args, **how)
            if last and not how.get("brief", False):
                _forget(k)  # the fit has what it needs
            return out

    def _run_one_state(k_st):
        grp_out = []
        there = np.flatnonzero(np.asarray(st["L"][k_st]) > 0)
        with reading:
            genes = np.flatnonzero(np.asarray(st["C"][k_st]).sum(axis=0) > 0)
        if there.size == 0 or genes.size == 0:
            return k_st, None, grp_out
        if spread and not testable(X0[there], X1[there], None if block is None else block[there], replicated=True):
            return k_st, None, grp_out
        with reading:
            cp_k = known[k_st] if (cells is None and k_st in known) else (copies_per_molecule(st, k_st, lib) if cells is None else None)
        blk_there = None if block is None else block[there]
        asked = list(comparisons(X0[there], X1[there], blk_there))
        for i, (kind, rows, inv, head, X, dims, back) in enumerate(asked):
            cl_node = None
            if blk_there is not None:
                bk_sub = blk_there[head]
                if any(int(np.sum(bk_sub == bv)) > 1 + dims for bv in np.unique(bk_sub)):
                    cl_node = bk_sub
            node = fit(kind, partial(_read_state, k_st, there, genes, rows, inv, head, X, off, wt, cp_k, cells, spread, lib, independent=cl_node is None, last=i == len(asked) - 1), X, dims, back, genes, first[kind][there[head]], cluster=cl_node)
            if node is not None:
                grp_out.append(node)
        return k_st, cp_k, grp_out

    squares = st.get("squares")
    if has_omp and len(states) >= 2 and cur_t >= 4 and (squares is None or getattr(squares, "in_memory", False)):
        from concurrent.futures import ThreadPoolExecutor
        # sums alone: as many states side by side as threads for each; with single cells behind them every fit holds much more memory: two
        n_outer = min(len(states), cur_t // max(1, math.isqrt(cur_t)) if squares is None else 2)
        inner_t = max(1, math.isqrt(cur_t)) if squares is None else cur_t // n_outer
        with ThreadPoolExecutor(max_workers=n_outer, initializer=lib.law_share_threads_c, initargs=(inner_t,)) as ex:
            st_res = list(ex.map(_run_one_state, states))
        by_state = []
        for k_st, cp_k, grp_out in st_res:
            if cells is None and cp_k is not None and k_st not in known:
                known[k_st] = cp_k
            by_state.append(grp_out)
    else:
        by_state = []
        for k_st in states:
            _, cp_k, grp_out = _run_one_state(k_st)
            if cells is None and cp_k is not None and k_st not in known:
                known[k_st] = cp_k
            by_state.append(grp_out)

    _forget()
    release_scratch(lib)
    nodes = [n for group in by_state for n in group]
    out = {name: np.full((K, G), np.nan) for name in ("log2fc", "shrunk", "se", "lfsr", "pval")}
    tested_k = np.zeros((K, G), dtype=bool)
    for i, group in enumerate(by_state):
        for n in group:
            tested_k[i, n["genes"]] = True
    tested = tested_k.any(axis=0)
    fill = np.nan if q > 1 else 0.0
    gene = {"pval": np.ones(G), "pval_global": np.ones(G), "evidence": np.zeros(G), "tested": tested, "log2fc": np.full(G, fill), "shrunk": np.full(G, fill), "peak_log2fc": np.full(G, fill), "se": np.full(G, np.nan), "lfsr": np.full(G, np.nan if q > 1 else 1.0)}
    used = [i for i, group in enumerate(by_state) if group]
    result = {"states": out, "tested_states": tested_k, "gene": gene, "nodes": nodes, "used": used, "q": q, "kinds": {n["kind"] for n in nodes}}
    if not nodes:
        return result
    single = [i for i in used if len(by_state[i]) == 1]
    for i in single:
        out["pval"][i] = 1.0
        out["pval"][i, by_state[i][0]["genes"]] = by_state[i][0]["p_own"]
    for i in used:
        if i not in single:
            out["pval"][i] = pvalues(by_state[i])[1]
    if q == 1:
        best = np.full(G, -1.0)
        for i in used:
            ok, *v = effect(by_state[i])
            for name, a in zip(("log2fc", "shrunk", "se", "lfsr"), v):
                out[name][i, ok] = a[ok]
            e = np.zeros(G)
            for n in by_state[i]:
                e[n["genes"]] += n["evidence"]
            up = ok & (e > best)
            gene["peak_log2fc"][up], best[up] = v[0][up], e[up]
    if len(nodes) == 1:
        gene["evidence"][nodes[0]["genes"]] = nodes[0]["evidence"]
        gene["pval"] = np.where(tested, out["pval"][used[0]], 1.0)
    else:
        gene["evidence"], gene["pval"] = pvalues(nodes)
        if len(used) > 1 and not spread:  # the null tables of single states are done with; the average over states gets its own
            for n in nodes:
                for name in ("E", "lP", "rE", "residual"):
                    n.pop(name, None)
    # the average over states at one composition for all samples: the mean share of a state among the cells of a sample
    average = [] if spread else nodes
    if len(used) > 1 and not spread:
        average = []
        n_cells = np.asarray(st["count"], dtype=np.float64)[np.asarray(states, dtype=int)]
        share = np.mean((n_cells / np.maximum(n_cells.sum(axis=0), 1.0))[:, n_cells.sum(axis=0) > 0], axis=1)
        for kind in ("within", "between", "apart"):
            part = [(i, n) for i in used for n in by_state[i] if n["kind"] == kind]
            if not part:
                continue
            unit = np.unique(np.concatenate([n["unit"] for _, n in part]))
            place = np.zeros(D, dtype=np.int64)
            place[unit] = np.arange(unit.size)
            link = np.zeros((unit.size, len(part)))
            for a, (_, n) in enumerate(part):
                link[place[n["unit"]], a] = 1.0
            # samples that share no state, not even through others, have no common scale: one level for every connected group
            groups, member = csgraph.connected_components(sparse.csr_matrix(link @ link.T), directed=False)
            heads, inv = np.unique(first[kind], return_inverse=True)
            x0, x1 = (_averaged(a, inv.ravel(), heads)[np.searchsorted(heads, unit)] for a in (X0, X1))
            d = orthogonal_design(np.column_stack([x0, np.eye(groups)[member]]) if groups > 1 else x0, x1, block[unit] if kind == "within" else None)
            if d is None:
                continue
            X, dims, back = d
            C, E, s = standard_average([n for _, n in part], share[[i for i, _ in part]], D, G, lib)
            seen = np.flatnonzero((C[unit].sum(axis=0) > 0) & (E[unit].max(axis=0) > 0))
            dep = None
            if cells is not None:
                dep, pos = np.zeros((D, G)), np.zeros((D, G))
                for a, (_, n) in enumerate(part):
                    dep[np.ix_(n["unit"], n["genes"])] += s[a, n["genes"]] * n["depth"][:, None]
                    pos[np.ix_(n["unit"], n["genes"])] += s[a, n["genes"]]
                dep = (dep / np.maximum(pos, 1e-300))[np.ix_(unit, seen)]
            o = E[np.ix_(unit, seen)]
            del E
            with np.errstate(divide="ignore"):
                np.log(o, out=o)
            values = Counts(C, unit, seen), np.ones(unit.size), o, None, None if wt is None else wt[np.ix_(unit, seen)], dep
            node = fit(kind, lambda brief=False: values, X, dims, back, seen, unit)
            if node is not None:
                average.append(node)
    gene["pval_level"] = gene["pval"].copy()
    if average:
        if average is nodes:
            gene["pval_global"] = gene["pval"].copy()
        else:
            p_g = pvalues(average)[1]
            gene["pval_global"] = p_g
            ok_l = np.zeros(G, dtype=bool)
            for n in nodes:
                ok_l[n["genes"]] = True
            ok_g = np.zeros(G, dtype=bool)
            for n in average:
                ok_g[n["genes"]] = True
            both = ok_l | ok_g
            if both.any():
                gene["pval"][both] = _either(
                    np.vstack([gene["pval_level"][both], p_g[both]]),
                    np.vstack([ok_l[both], ok_g[both]]),
                )
        if q == 1:
            ok, *v = effect(average)
            for name, a in zip(("log2fc", "shrunk", "se", "lfsr"), v):
                gene[name][ok] = a[ok]
    else:
        gene["pval_global"] = gene["pval"].copy()
    if st.get("squares") is not None and hasattr(st["squares"], "_reuse_buf"):
        st["squares"]._reuse_buf = None
        st["squares"].out = None
        st["squares"].first = -1
    for n in nodes + average:  # what only the p-values need
        for name in ("E", "lP", "rE", "residual", "again"):
            n.pop(name, None)
    return result
