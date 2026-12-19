"""Tests for the cleaning and gap-filling rules the README promises."""

import numpy as np
import pandas as pd
import pytest

from gapfill.anomaly import nullify_anomalies
from gapfill.imputation import daily_from_hourly, impute_indoor_hourly

START, END = "2026-03-02", "2026-03-08"
HOURS = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h")
ROOMS = pd.DataFrame({"room_id": ["A", "B", "C"], "parent_room_name": "Floor 1"})


def make_raw(offsets=(("A", 2), ("B", 0), ("C", -1))):
    """Three rooms on one floor: a shared daily pattern plus a fixed offset per room."""
    rng = np.random.default_rng(1)
    base = 18 + 10 * np.clip(np.sin((HOURS.hour.to_numpy() - 9) / 24 * 2 * np.pi), 0, None)
    rows = []
    for room, off in offsets:
        vals = base + off + rng.normal(0, 1.0, len(HOURS))
        rows.append(pd.DataFrame({"hour_local": HOURS, "room_id": room, "pm25": vals,
                                  "co2": np.nan, "temperature": np.nan, "humidity": np.nan,
                                  "record_count": 12}))
    return pd.concat(rows, ignore_index=True), base


def run(raw):
    daily = daily_from_hourly(raw, None)
    cleaned, _, events = nullify_anomalies(raw, daily)
    filled, meta = impute_indoor_hourly(cleaned, ROOMS, START, END)
    return cleaned, filled, meta, events


def hour_mask(raw, room, first, n):
    t0 = pd.Timestamp(START) + pd.Timedelta(hours=first)
    return (raw["room_id"] == room) & raw["hour_local"].between(t0, t0 + pd.Timedelta(hours=n - 1))


def test_stuck_run_of_12_hours_is_blanked():
    raw, _ = make_raw()
    raw.loc[hour_mask(raw, "A", 30, 14), "pm25"] = 37.0
    cleaned, _, _, events = run(raw)
    assert [(e["room_id"], e["hours"]) for e in events] == [("A", 14)]
    assert cleaned.loc[hour_mask(cleaned, "A", 30, 14), "pm25"].isna().all()


def test_pm25_above_500_is_blanked():
    raw, _ = make_raw()
    raw.loc[hour_mask(raw, "B", 40, 1), "pm25"] = 900.0
    cleaned, _, _, _ = run(raw)
    assert cleaned.loc[hour_mask(cleaned, "B", 40, 1), "pm25"].isna().all()


def test_short_gap_is_interpolated_between_its_neighbours():
    raw, _ = make_raw()
    raw.loc[hour_mask(raw, "A", 50, 2), "pm25"] = np.nan
    before = raw.loc[hour_mask(raw, "A", 49, 1), "pm25"].iloc[0]
    after = raw.loc[hour_mask(raw, "A", 52, 1), "pm25"].iloc[0]
    _, filled, meta, _ = run(raw)
    got = filled.loc[hour_mask(filled, "A", 50, 2), "pm25"]
    assert got.between(min(before, after), max(before, after)).all()
    assert meta["per_room"]["A"]["metrics"]["pm25"]["hours_interpolated"] == 2


def test_room_with_no_real_pm25_is_never_filled():
    raw, _ = make_raw()
    raw.loc[raw["room_id"] == "C", "pm25"] = np.nan
    _, filled, meta, _ = run(raw)
    assert filled.loc[filled["room_id"] == "C", "pm25"].isna().all()
    counts = meta["per_room"]["C"]["metrics"]["pm25"]
    assert counts["hours_real"] == 0 and counts["hours_neighbor_imputed"] == 0


def test_provenance_counts_add_up():
    raw, _ = make_raw()
    raw.loc[hour_mask(raw, "A", 20, 10), "pm25"] = np.nan   # long gap
    raw.loc[hour_mask(raw, "A", 90, 1), "pm25"] = np.nan    # short gap
    _, _, meta, _ = run(raw)
    c = meta["per_room"]["A"]["metrics"]["pm25"]
    assert c["hours_interpolated"] + c["hours_neighbor_imputed"] + c["hours_dropped"] == c["hours_missing_pre"]
    assert c["hours_real"] + c["hours_missing_pre"] == len(HOURS)


def test_long_gap_fill_follows_the_rooms_own_offset():
    """Room A reads 2 above the floor. The fill should land near A, not near the floor mean."""
    raw, base = make_raw()
    gap = hour_mask(raw, "A", 60, 12)
    truth = raw.loc[gap, "pm25"].to_numpy().copy()
    raw.loc[gap, "pm25"] = np.nan
    _, filled, _, _ = run(raw)
    got = filled.loc[hour_mask(filled, "A", 60, 12), "pm25"].to_numpy()
    assert abs(np.mean(got - truth)) < 1.0
