import numpy as np
import pytest
import scipy.sparse as sp
from test_windows import _backed
from isocline import _windows as win, _backends as bk, state_geometry


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("within", [True, False])
def test_singleton_donor_has_no_hollow_pairs(tmp_path, layout, within):
    """Singleton reads are present but provide no pairs for a hollow chart."""
    if not hasattr(bk._load_cpp_lib(), "iso_window_moments"):
        pytest.skip("requires native sparse row windows")
    rng = np.random.default_rng(712)
    n, g, donors = 1236, 72, 6
    x = rng.poisson(.17, (n, g)).astype("f4")
    d = np.arange(n) % donors
    shift = np.arange(n) < n // 2 if within else d % 2 == 0
    x[shift, :6] += rng.poisson(2, (n // 2, 6))
    x[d == 2] = 0
    x[d == 2, 1] = 1
    a = sp.csr_matrix(x).asformat(layout)
    with _backed(tmp_path / "single.h5ad", a, "gzip") as raw:
        view = win.row_windows(raw, 33)
        assert isinstance(view, win.RowWindows)
        chart = state_geometry.pooled_hollow_chart
        X, info = chart(raw, d, donors, 33)
        Y, got = chart(view, d, donors, 33)
        assert info["rank"] == got["rank"]
        if within:
            assert info["rank"] > 0
        np.testing.assert_allclose(X, Y, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(info["eigen"], got["eigen"], rtol=1e-12, atol=1e-12)
