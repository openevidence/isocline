import numpy as np
import pandas as pd
import pytest

import isocline


def test_bulk_requires_unique_sample_ids_not_unique_patients():
    counts = pd.DataFrame(np.random.default_rng(7).poisson(25, (8, 40)))
    meta = pd.DataFrame({"group": ["a", "b"] * 4, "patient": np.repeat(np.arange(4), 2)})
    isocline.bulk(counts, meta, "~ group", "group", block="patient")
    counts.index = meta["patient"]
    with pytest.raises(ValueError, match=r"counts\.index contains duplicate sample IDs"):
        isocline.bulk(counts, meta.iloc[:4], "~ group", "group")
