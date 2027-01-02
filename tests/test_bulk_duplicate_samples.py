import numpy as np
import pandas as pd
import pytest

import isocline


def _bulk_inputs():
    ids = [f"s{i}" for i in range(8)]
    counts = pd.DataFrame(np.random.default_rng(7).poisson(25, (8, 40)), index=ids)
    meta = pd.DataFrame({"group": ["a", "b"] * 4, "patient": np.repeat(np.arange(4), 2)}, index=ids)
    return counts, meta


@pytest.mark.parametrize("rows", [[*range(8), 0], [*range(8)] * 3], ids=["one_row_twice", "every_row_three_times"])
def test_bulk_rejects_repeated_count_sample_ids(rows):
    counts, meta = _bulk_inputs()
    with pytest.raises(ValueError, match=r"counts\.index contains duplicate sample IDs: \['s0'"):
        isocline.bulk(counts.iloc[rows], meta, "~ group", "group")


def test_bulk_rejects_patient_ids_as_count_index():
    counts, meta = _bulk_inputs()
    by_patient = pd.DataFrame({"group": ["a", "b"] * 2}, index=range(4))
    counts.index = meta["patient"]
    with pytest.raises(ValueError, match=r"counts\.index contains duplicate sample IDs"):
        isocline.bulk(counts, by_patient, "~ group", "group")


def test_bulk_accepts_repeated_patients_with_unique_sample_ids():
    counts, meta = _bulk_inputs()
    res = isocline.bulk(counts, meta, "~ group", "group", block="patient")
    assert res.diagnostics["n_samples"] == 8
    # rows are matched by sample ID, so a different metadata order gives the same table
    shuffled = isocline.bulk(counts, meta.iloc[::-1], "~ group", "group", block="patient")
    pd.testing.assert_frame_equal(res.table, shuffled.table, check_exact=True)
