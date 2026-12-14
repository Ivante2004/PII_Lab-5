from pathlib import Path

import pandas as pd
import pytest

from src.prepare import DURATION, END, START, add_duration, prepare_data
from src.quality import violations


@pytest.fixture(scope="module")
def sample():
    return pd.read_parquet(Path(__file__).parent / "data/taxi_sample.parquet")


def test_raw_data_violates_contract(sample):
    raw = add_duration(sample)
    raw["long_trip"] = (raw[DURATION] >= raw[DURATION].quantile(0.9)).astype(int)
    assert {"passengers", "distance"} <= violations(raw)


def test_clean_data_passes_contract(sample):
    clean, threshold = prepare_data(sample)
    assert not violations(clean)
    assert len(sample) == 2000
    assert len(clean) == 1948
    assert threshold == pytest.approx(24.45)
    assert clean["long_trip"].sum() == 197
    assert (clean["long_trip"] == (clean[DURATION] >= threshold)).all()
    assert (clean[["fare_amount", "total_amount"]] > 0).all().all()


def test_contract_detects_corruption(sample):
    clean, _ = prepare_data(sample)
    clean.loc[0, START] = pd.NaT
    clean.loc[1, END] = pd.NaT
    clean.loc[2, "trip_distance"] = float("nan")
    clean.loc[3, DURATION] = 721
    clean.loc[4, "long_trip"] = 2
    assert {
        "start_present",
        "end_present",
        "distance_present",
        "duration",
        "label_range",
        "label_set",
    } <= violations(clean)


def test_schema_and_empty_batch(sample):
    clean, _ = prepare_data(sample)
    assert violations(clean.drop(columns=END)) == {f"missing:{END}"}
    assert violations(clean.iloc[:0]) == {"empty"}
