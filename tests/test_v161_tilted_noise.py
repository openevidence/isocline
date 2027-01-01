"""The null of evidence summed over cell states (`evidence._sum_own`) where some of the states change together, and not the others: no single state and not all of them together lead there."""
import numpy as np
import pytest
from isocline import evidence as ev


def _two_families(size, shared, far):
    """Two families of states; scores within a family share noise. Evidence is half the squared score, so the sum is half of x' C x with two large eigenvalues, and its tail is known."""
    N, genes, large = 2 * size, 4, 1.0 + (size - 1) * shared
    C = np.kron(np.eye(2), np.full((size, size), shared))
    np.fill_diagonal(C, 1.0)
    roots = [np.tile((ev.NOISE / np.sqrt(2.0)).astype(np.float32), (genes, 1)) for _ in range(N)]
    row = np.tile(np.arange(genes)[:, None], (1, N)).astype(np.int64)
    args = roots, row, np.ones((genes, N)), np.ones(N, dtype=np.int64), np.ascontiguousarray(C), np.arange(genes, dtype=np.int64), np.full(genes, far * large)
    return args, np.exp(-far) * (1.0 - (1.0 - shared) / large) ** -(size - 1.0)


@pytest.mark.parametrize("size,shared,far", [(6, 0.9, 12.0), (15, 0.7, 40.0)])
def test_v161_sum_over_states_ends_where_some_change_together(monkeypatch, size, shared, far):
    args, true = _two_families(size, shared, far)
    drawn, unit = [], ev._unit

    def count(key):
        drawn.append(len(key))
        assert sum(drawn) < 2_000 * 64 * size  # a few hundred directions of every gene do; 1.6.0 went on without end
        return unit(key)

    monkeypatch.setattr(ev, "_unit", count)
    p = ev._sum_own(*args, 64, 0, None)
    assert np.max(np.abs(np.log(p / true))) < 0.4
    lib = ev._lib("auto")
    if lib is not None:
        np.testing.assert_allclose(ev._sum_own(*args, 64, 0, lib), p, rtol=1e-8)
        many = np.array([ev._sum_own(*args, 64, seed, lib) for seed in range(20)])
        assert abs(np.mean(many) / true - 1.0) < 0.04


@pytest.mark.parametrize("q", [1, 2, 3])
def test_v161_tilted_noise_brings_the_sum_to_the_evidence_seen(q):
    """Half the squared scores as evidence: their mean under the tilted noise is the evidence seen, whatever the number of coefficients, and the bound on the probability holds."""
    rg, n = np.random.default_rng(q), 9
    A = rg.normal(size=(n, 2 * n))
    C = A @ A.T
    C /= np.sqrt(np.outer(np.diag(C), np.diag(C)))
    Q, dims = np.linalg.cholesky(C), np.sort(rg.integers(1, q + 1, n))[::-1]
    dims[0] = q
    use = np.arange(q)[:, None] < dims[None]
    grid = np.minimum(np.interp(ev.ZFINE, ev.NOISE, np.arange(len(ev.NOISE), dtype=np.float64)), len(ev.NOISE) - 1.000001)
    L, tilt, mass = ev._tilted(Q, use, np.tile((ev.NOISE / np.sqrt(2.0)).astype(np.float32), (n, 1)), 60.0, grid)
    z = [Q @ np.linalg.solve(a.T, rg.normal(size=(n, 200_000))) * on[:, None] for a, on in zip(L, use)]
    assert abs(0.5 * sum(np.sum(a ** 2, axis=0).mean() for a in z) / 60.0 - 1.0) < 0.05
    assert np.ptp(tilt) < 0.05 * tilt.max() and mass < -20.0
