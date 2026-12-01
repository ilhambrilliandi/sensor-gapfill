"""Operating-hours filter: keep only rows inside each weekday's open window."""

from __future__ import annotations

import pandas as pd


def filter_to_op_hours(
    df: pd.DataFrame,
    op_hours: dict[int, tuple[int, int] | None],
    ts_col: str = "hour_local",
) -> pd.DataFrame:
    """Pandas equivalent of the SQL op-hours filter, for post-query trimming."""
    if df.empty or not op_hours:
        return df.iloc[0:0]
    ts = pd.to_datetime(df[ts_col])
    weekday = ts.dt.weekday  # 0=Mon
    minute = ts.dt.hour * 60 + ts.dt.minute
    mask = pd.Series(False, index=df.index)
    for d_num, hours in op_hours.items():
        if hours is None:
            continue
        start, end = hours
        mask = mask | ((weekday == int(d_num)) & (minute >= start) & (minute < end))
    return df[mask]
