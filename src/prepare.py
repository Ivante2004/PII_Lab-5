"""Предобработка по алгоритму ЛР №3."""

import numpy as np
import pandas as pd

START = "tpep_pickup_datetime"
END = "tpep_dropoff_datetime"
NUMERIC = ["passenger_count", "trip_distance", "fare_amount", "total_amount"]
REQUIRED = [START, END, *NUMERIC]
DURATION = "trip_duration_min"


def add_duration(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED) - set(raw.columns))
    if missing:
        raise ValueError(f"Отсутствуют столбцы {missing}")
    df = raw.copy()
    for col in (START, END):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df[DURATION] = (df[END] - df[START]).dt.total_seconds() / 60
    return df


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    df = add_duration(raw.drop_duplicates())
    df[NUMERIC] = df[NUMERIC].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=REQUIRED)
    df = df.loc[df[DURATION].between(0, 720, inclusive="right")]
    if df.empty:
        raise ValueError("Нет корректных длительностей")

    # В ЛР №3 порог определялся до фильтрации стоимости и расстояния.
    threshold = float(df[DURATION].quantile(0.90))
    clean = df.loc[
        df["passenger_count"].between(1, 6)
        & (df["trip_distance"] > 0)
        & (df["fare_amount"] > 0)
        & (df["total_amount"] > 0)
    ].copy()
    if clean.empty:
        raise ValueError("После очистки нет поездок")
    clean["long_trip"] = (clean[DURATION] >= threshold).astype("int8")
    return clean.reset_index(drop=True), threshold
