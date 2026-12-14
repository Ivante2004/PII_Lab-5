import numpy as np
import pandas as pd
import pytest

from src.prepare import DURATION, END, START, add_duration, prepare_data


def trips(minutes):
    start = pd.Timestamp("2019-01-01")
    return pd.DataFrame(
        {
            START: start,
            END: start + pd.to_timedelta(minutes, unit="min"),
            "passenger_count": 1,
            "trip_distance": 2.0,
            "fare_amount": 10.0,
            "total_amount": 12.0,
        }
    )


def test_duration_and_original_preserved():
    raw = trips([1.5])
    assert add_duration(raw)[DURATION].tolist() == [1.5]
    assert DURATION not in raw


def test_duplicate_and_quantile_equality():
    raw = trips([*range(1, 12), 11])
    clean, threshold = prepare_data(raw)
    assert threshold == 10
    assert clean["long_trip"].tolist() == [0] * 9 + [1, 1]


def test_quantile_before_distance_filter():
    raw = trips([10, 20])
    raw.loc[1, "trip_distance"] = 0
    clean, threshold = prepare_data(raw)
    assert threshold == 19
    assert clean[DURATION].tolist() == [10]


def test_limits():
    raw = trips([-1, 0, 1, 720, 721])
    raw.loc[3, "passenger_count"] = 6
    clean, _ = prepare_data(raw)
    assert clean[DURATION].tolist() == [1, 720]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("passenger_count", 0),
        ("passenger_count", 7),
        ("trip_distance", 0),
        ("trip_distance", np.inf),
        ("fare_amount", -1),
        ("fare_amount", np.nan),
        ("total_amount", 0),
        ("total_amount", -np.inf),
        (START, pd.NaT),
        (END, pd.NaT),
    ],
)
def test_bad_row_removed(field, value):
    raw = trips([10, 20])
    raw.loc[1, field] = value
    clean, _ = prepare_data(raw)
    assert clean[DURATION].tolist() == [10]


def test_missing_column():
    with pytest.raises(ValueError, match="fare_amount"):
        prepare_data(trips([10]).drop(columns="fare_amount"))


@pytest.mark.parametrize("duration", [True, False])
def test_no_valid_data(duration):
    raw = trips([0 if duration else 10])
    raw["trip_distance"] = 0
    with pytest.raises(ValueError, match="длительностей|поездок"):
        prepare_data(raw)
