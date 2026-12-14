"""Контракт ЛР №2. Возвращаем имена нарушенных правил для отчёта pytest."""

import great_expectations as gx
import pandas as pd
from great_expectations import expectations as ex

from src.prepare import DURATION, END, REQUIRED, START


def violations(df: pd.DataFrame) -> set[str]:
    missing = set([*REQUIRED, DURATION, "long_trip"]) - set(df.columns)
    if missing:
        return {f"missing:{column}" for column in missing}
    if df.empty:
        return {"empty"}

    context = gx.get_context(mode="ephemeral")
    source = context.data_sources.add_pandas(name="taxi")
    asset = source.add_dataframe_asset(name="trips")
    definition = asset.add_batch_definition_whole_dataframe("all_rows")
    batch = definition.get_batch(batch_parameters={"dataframe": df})
    rules = {
        "start_exists": ex.ExpectColumnToExist(column=START),
        "end_exists": ex.ExpectColumnToExist(column=END),
        "start_present": ex.ExpectColumnValuesToNotBeNull(column=START),
        "end_present": ex.ExpectColumnValuesToNotBeNull(column=END),
        "distance_present": ex.ExpectColumnValuesToNotBeNull(column="trip_distance"),
        "passengers": ex.ExpectColumnValuesToBeBetween(
            column="passenger_count", min_value=1, max_value=6
        ),
        "distance": ex.ExpectColumnValuesToBeBetween(
            column="trip_distance", min_value=0, strict_min=True
        ),
        "duration": ex.ExpectColumnValuesToBeBetween(
            column=DURATION, min_value=0, strict_min=True, max_value=720
        ),
        "label_range": ex.ExpectColumnValuesToBeBetween(
            column="long_trip", min_value=0, max_value=1
        ),
        "label_set": ex.ExpectColumnDistinctValuesToBeInSet(column="long_trip", value_set=[0, 1]),
    }
    failed = {name for name, rule in rules.items() if not batch.validate(rule).success}
    for column in ["passenger_count", DURATION, "long_trip", "fare_amount", "total_amount"]:
        if df[column].isna().any():
            failed.add(f"null:{column}")
    return failed
