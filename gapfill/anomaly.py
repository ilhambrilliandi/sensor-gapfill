"""Scrubbed-reading gap detection for indoor PM2.5.

The upstream hourly view already excludes physically implausible raw
readings (a sensor pegged at a constant, absurd value for a stretch) from
the pm25 aggregate, leaving `pm25` null for that hour while `record_count`
stays non-zero (the device kept pinging, its readings just failed
validation). That is a distinct signature from a genuine outage
(`record_count == 0`): the sensor malfunctioned, it didn't go offline.

Flagging a sustained run of this signature lets the imputation cascade in
`imputation.py` repair exactly those hours (it already treats any null as
a gap to fill), and lets the report call the correction out honestly
instead of the report silently absorbing the missing hours into a lower
coverage count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rle_runs(mask: pd.Series) -> list[tuple[int, int]]:
    """Return (start, end) inclusive-exclusive position pairs for True runs."""
    arr = mask.fillna(False).to_numpy().astype(bool)
    if not arr.any():
        return []
    padded = np.concatenate([[False], arr, [False]]).astype(np.int8)
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def detect_scrubbed_reading_gaps(
    indoor_hourly: pd.DataFrame,
    min_consecutive_hours: int = 3,
    metric: str = "pm25",
) -> list[dict]:
    """Flag per-room runs where `metric` is null but the sensor kept
    reporting (record_count > 0) for at least min_consecutive_hours.
    Returns a list of {room_id, metric, start, end, hours} dicts, one per
    run."""
    if (
        indoor_hourly is None
        or indoor_hourly.empty
        or metric not in indoor_hourly.columns
        or "record_count" not in indoor_hourly.columns
    ):
        return []

    events: list[dict] = []
    df = indoor_hourly.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])
    for room_id, g in df.groupby("room_id"):
        g = g.sort_values("hour_local").reset_index(drop=True)
        mask = g[metric].isna() & (g["record_count"] > 0)
        for s, e in _rle_runs(mask):
            if (e - s) < min_consecutive_hours:
                continue
            events.append({
                "room_id": room_id,
                "metric": metric,
                "start": g["hour_local"].iloc[s],
                "end": g["hour_local"].iloc[e - 1],
                "hours": int(e - s),
            })
    return events


def nullify_anomalies(indoor_hourly: pd.DataFrame, indoor_daily: pd.DataFrame, op_hours=None):
    """Alternative to filling: blank bad readings instead of filling them.

    Rules: identical value for >= 12 hours in a
    row (pm25 only when >= 5, low integers repeat naturally), pm25 hourly > 500,
    humidity outside 0-100, co2 >= 5000 (sensor cap). Affected room-days are then
    recomputed from the blanked hourly data. Returns (hourly, daily, events)."""
    if indoor_hourly is None or indoor_hourly.empty:
        return indoor_hourly, indoor_daily, []
    from .imputation import patch_daily_for_events
    df = indoor_hourly.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])
    df = df.sort_values(["room_id", "hour_local"]).reset_index(drop=True)
    events: list[dict] = []
    for rid, g in df.groupby("room_id"):
        for m in ("pm25", "co2", "humidity"):
            if m not in df.columns:
                continue
            v = g[m]
            bad = pd.Series(False, index=g.index)
            if m == "pm25":
                bad |= v > 500
            elif m == "humidity":
                bad |= (v < 0) | (v > 100)
            else:
                bad |= v >= 5000
            ok = v.notna() & (v >= 5 if m == "pm25" else True)
            r = v.round(2)
            run = ((r != r.shift()) | ~ok).cumsum()
            bad |= ok & (r.groupby(run).transform("size") >= 12)
            for s, e in _rle_runs(bad):
                idx = g.index[s:e]
                df.loc[idx, m] = np.nan
                events.append({"room_id": rid, "metric": m, "start": df.loc[idx[0], "hour_local"],
                               "end": df.loc[idx[-1], "hour_local"], "hours": int(e - s)})
    return df, patch_daily_for_events(df, indoor_daily, events, op_hours=op_hours), events
