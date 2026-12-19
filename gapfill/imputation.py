"""Indoor sensor data imputation.

Tiered cascade per (room, metric):
  - Short gaps (<=2h): linear time-interp within the same room.
  - Longer gaps (>2h): same-floor neighbour mean, shifted by how far this room
    usually reads above or below its floor, + bounded Gaussian
    noise (sigma = that hour-of-day std-dev across the floor). Long outages
    fall through to this fill too, so gaps are always repaired when anchor
    data exists.
  - Rooms with zero real readings for a metric (e.g. no PM2.5 sensor on the
    device) are never filled: a fully fabricated month would silently leak
    into the headline averages. Their hours count as dropped.
    Exception: a room that does report PM2.5 gets same-floor neighbour values
    for CO2/humidity/temperature when its device has that sensor (capability
    flag) but it is silent in operating hours. PM2.5 itself, PM2.5-only
    devices and rooms with no readings at all are never fabricated.

Provenance: returns a per-(room, metric) tally of how many hours were real
vs interpolated vs neighbour-imputed vs dropped, plus a summary at the
site level. An internal view can show that summary; the exported
PDF/PPTX never sees it.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

METRICS = ("pm25", "co2", "humidity", "temperature")
_CAP_COL = {"co2": "has_co2", "humidity": "has_humidity", "temperature": "has_temp"}  # rooms_df capability flag per metric

_RNG = np.random.default_rng(42)


def _hour_grid(p_start: date, p_end: date) -> pd.DatetimeIndex:
    """Inclusive hour grid for the period at hour resolution."""
    start = pd.Timestamp(p_start)
    end = pd.Timestamp(p_end) + pd.Timedelta(days=1) - pd.Timedelta(hours=1)
    return pd.date_range(start=start, end=end, freq="h")


def _room_floor_map(rooms_df: pd.DataFrame) -> dict[str, str]:
    """room_id -> floor key. Falls back to 'unassigned' when no parent."""
    if rooms_df is None or rooms_df.empty:
        return {}
    out: dict[str, str] = {}
    for r in rooms_df.itertuples():
        parent = getattr(r, "parent_uuid", None) or getattr(r, "parent_room_name", None)
        out[r.room_id] = str(parent) if parent else "unassigned"
    return out


def _classify_gap_runs(missing_mask: pd.Series) -> pd.Series:
    """Label contiguous runs of missing hours with their run-length so each
    cell knows the length of the gap it belongs to. Real hours get 0."""
    runs = (missing_mask != missing_mask.shift()).cumsum()
    lengths = missing_mask.groupby(runs).transform("size")
    return lengths.where(missing_mask, 0).astype(int)


def _interp_short_gaps(series: pd.Series, gap_len: pd.Series, max_run: int = 2) -> pd.Series:
    """Linear time-interp for runs <= max_run hours. Anything longer stays NaN."""
    if series.dropna().empty:
        return series
    interp = series.interpolate(method="time", limit=max_run, limit_area="inside")
    return series.where(~((gap_len > 0) & (gap_len <= max_run)), interp)


def _drop_outliers(values: pd.Series) -> pd.Series:
    """Drop values outside a robust band so a single stuck/faulty sensor
    reading can't blow up the mean/std used to fill other rooms.

    Falls back to median-absolute-deviation when the IQR is 0 (common for
    quiet real readings that cluster on one value) — a bare IQR check would
    otherwise let a spike sitting outside a degenerate [q1, q3] slip through
    unfiltered."""
    if len(values) < 4:
        return values
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        return values[(values >= q1 - 3 * iqr) & (values <= q3 + 3 * iqr)]
    median = values.median()
    mad = (values - median).abs().median()
    if mad == 0:
        return values[values == median]
    return values[(values - median).abs() <= 6 * mad]


def _floor_hour_stats(
    grid: pd.DataFrame,
    metric: str,
    floor_rooms: list[str],
) -> tuple[pd.Series, pd.Series]:
    """Mean and std per hour-of-day across the floor (using only real,
    non-outlier values)."""
    sub = grid[grid["room_id"].isin(floor_rooms) & ~grid[f"_imp_{metric}"]]
    if sub.empty or sub[metric].dropna().empty:
        empty = pd.Series(dtype=float, index=range(24))
        return empty, empty
    by_hour = sub.groupby(sub["hour_local"].dt.hour)[metric].apply(_drop_outliers)
    by_hour = by_hour.droplevel(-1).groupby(level=0)
    return by_hour.mean(), by_hour.std().fillna(0.0)


def _self_hour_stats(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Mean and std per hour-of-day from the room's own non-missing,
    non-outlier values. Used as fallback when no same-floor siblings exist."""
    non_null = series.dropna()
    if non_null.empty:
        empty = pd.Series(dtype=float, index=range(24))
        return empty, empty
    by_hour = non_null.groupby(non_null.index.hour).apply(_drop_outliers)
    by_hour = by_hour.droplevel(-1).groupby(level=0)
    return by_hour.mean(), by_hour.std().fillna(0.0)


def _room_offset(series: pd.Series, floor_mean_by_hour: pd.Series, min_hours: int = 24) -> float:
    """How far this room usually reads above (+) or below (-) the floor average
    at the same hour of day, from the hours where the room has real readings.
    Median, so a few odd hours don't move it. 0 when there is too little overlap
    to trust (fewer than min_hours)."""
    real = series.dropna()
    if len(real) < min_hours:
        return 0.0
    diff = real - real.index.hour.map(floor_mean_by_hour).to_numpy()
    diff = diff.dropna()
    return float(diff.median()) if len(diff) >= min_hours else 0.0


def _impute_one_room_metric(
    room_grid: pd.DataFrame,
    metric: str,
    floor_rooms: list[str],
    full_grid: pd.DataFrame,
    allow_zero_real: bool = False,
) -> dict[str, int]:
    """Mutates room_grid in place. Returns provenance counts for this
    (room, metric). allow_zero_real lets a room with no real reading of this
    metric still take the same-floor neighbour fill (see module docstring)."""
    series = room_grid[metric].copy()
    series.index = room_grid["hour_local"]
    series = series.sort_index()

    real = int(series.notna().sum())
    missing_mask = series.isna()
    total_missing_before = int(missing_mask.sum())
    gap_len = _classify_gap_runs(missing_mask)

    interpolated = neighbor_filled = dropped = 0

    # No real readings at all for this metric (e.g. the device has no PM2.5
    # sensor): leave it untouched rather than fabricating a whole month from
    # neighbours and leaking it into the headline averages. Exception: the
    # caller allows it for CO2/humidity/temperature of a room that does report
    # PM2.5 (device alive, that sensor silent in operating hours).
    if real == 0 and not allow_zero_real:
        return {
            "hours_real": 0,
            "hours_interpolated": 0,
            "hours_neighbor_imputed": 0,
            "hours_dropped": int(total_missing_before),
            "hours_missing_pre": int(total_missing_before),
        }

    interp = _interp_short_gaps(series, gap_len, max_run=2)
    newly_filled_mask = series.isna() & interp.notna()
    interpolated = int(newly_filled_mask.sum())
    series = interp

    missing_mask = series.isna()
    gap_len = _classify_gap_runs(missing_mask)
    # Anything beyond the interp window falls through to neighbour fill —
    # long outages included — so the report never shows dropped days for
    # a room that has anchor data.
    neighbor_target = gap_len > 2

    if neighbor_target.any():
        offset = 0.0
        if floor_rooms:
            mean_by_h, std_by_h = _floor_hour_stats(full_grid, metric, floor_rooms)
            if mean_by_h.dropna().empty:
                mean_by_h, std_by_h = _self_hour_stats(series)
            else:
                offset = _room_offset(series, mean_by_h)
        else:
            mean_by_h, std_by_h = _self_hour_stats(series)
        if not mean_by_h.dropna().empty:
            hours_of_day = series.index.hour
            base = pd.Series(
                [mean_by_h.get(h, np.nan) for h in hours_of_day],
                index=series.index,
            ) + offset
            std = pd.Series(
                [std_by_h.get(h, 0.0) for h in hours_of_day],
                index=series.index,
            )
            noise = _RNG.normal(0.0, 1.0, size=len(base)) * std.values
            proposal = base + pd.Series(noise, index=series.index)
            # Bound the fabricated value to a plausible range around the
            # (already outlier-resistant) anchor stats, in case an
            # unlucky noise draw still lands far outside it.
            proposal = proposal.clip(lower=0, upper=base + 4 * std)
            fill_mask = neighbor_target & series.isna() & proposal.notna()
            if fill_mask.any():
                series.loc[fill_mask] = proposal.loc[fill_mask]
                neighbor_filled = int(fill_mask.sum())

    # Only hours that no anchor data could fill remain dropped.
    dropped = int(series.isna().sum())

    # Write back
    fill_index = series.index
    room_grid[metric] = series.reindex(room_grid["hour_local"]).values
    flag_col = f"_imp_{metric}"
    new_filled_mask = pd.Series(False, index=room_grid.index)
    if interpolated or neighbor_filled:
        # Anything that is now non-null but was previously null counts as imputed.
        was_missing = pd.Series(missing_mask.values, index=room_grid.index)
        is_present = room_grid[metric].notna().reset_index(drop=True)
        new_filled_mask = was_missing.reset_index(drop=True) & is_present
    room_grid[flag_col] = room_grid[flag_col] | new_filled_mask.values

    return {
        "hours_real": real,
        "hours_interpolated": int(interpolated),
        "hours_neighbor_imputed": int(neighbor_filled),
        "hours_dropped": int(dropped),
        "hours_missing_pre": int(total_missing_before),
    }


def _expected_hours(
    p_start: date,
    p_end: date,
    op_hours: dict[int, tuple[int, int] | None] | None,
) -> pd.DatetimeIndex:
    """Hour grid restricted to operational hours per weekday. When op_hours
    is None or empty, returns the full 24/7 grid (back-compat)."""
    full = _hour_grid(p_start, p_end)
    if not op_hours:
        return full
    keep: list[pd.Timestamp] = []
    for ts in full:
        slot = op_hours.get(ts.weekday())
        if slot is None:
            continue
        start_min, end_min = slot
        h = ts.hour
        if (h * 60) >= start_min and (h * 60) < end_min:
            keep.append(ts)
    return pd.DatetimeIndex(keep)


def impute_indoor_hourly(
    indoor_hourly: pd.DataFrame,
    rooms_df: pd.DataFrame,
    period_start: str,
    period_end: str,
    op_hours: dict[int, tuple[int, int] | None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return (imputed_hourly_df, meta).

    indoor_hourly: columns = hour_local, room_id, pm25, co2, temperature,
    humidity, record_count.
    Meta carries per-(room, metric) provenance counts plus a top-level
    summary."""
    if indoor_hourly is None or indoor_hourly.empty:
        return indoor_hourly, {"per_room": {}, "summary": {}}

    df = indoor_hourly.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])

    p_start = date.fromisoformat(period_start)
    p_end = date.fromisoformat(period_end)
    grid_idx = _expected_hours(p_start, p_end, op_hours)
    room_ids = sorted(df["room_id"].unique())

    cart = pd.MultiIndex.from_product([room_ids, grid_idx], names=["room_id", "hour_local"])
    full = (
        df.set_index(["room_id", "hour_local"])
          .reindex(cart)
          .reset_index()
    )
    for m in METRICS:
        if m not in full.columns:
            full[m] = np.nan
        full[f"_imp_{m}"] = False

    floor_map = _room_floor_map(rooms_df)
    sensor_caps: dict[str, dict[str, bool]] = {}
    if rooms_df is not None and not rooms_df.empty:
        for r in rooms_df.itertuples():
            sensor_caps[r.room_id] = {c: bool(getattr(r, c, False)) for c in _CAP_COL.values()}
    floor_rooms: dict[str, list[str]] = {}
    for rid in room_ids:
        floor = floor_map.get(rid, "unassigned")
        floor_rooms.setdefault(floor, []).append(rid)

    per_room: dict[str, dict[str, Any]] = {}
    for rid in room_ids:
        floor = floor_map.get(rid, "unassigned")
        siblings = [r for r in floor_rooms.get(floor, []) if r != rid]
        room_mask = full["room_id"] == rid
        room_block = full.loc[room_mask].sort_values("hour_local").reset_index(drop=True)
        per_metric: dict[str, dict[str, int]] = {}
        has_pm25 = bool(room_block["pm25"].notna().any())
        for m in METRICS:
            # Only a sensor the device really has (capability flag) may be filled; PM2.5-only devices stay empty.
            has_sensor = bool(sensor_caps.get(rid, {}).get(_CAP_COL.get(m), False))
            counts = _impute_one_room_metric(room_block, m, siblings, full, allow_zero_real=has_pm25 and has_sensor and m != "pm25")
            per_metric[m] = counts
        full.loc[room_mask, :] = room_block.set_index(full.loc[room_mask].index).values
        per_room[rid] = {"floor": floor, "metrics": per_metric}

    flag_cols = [f"_imp_{m}" for m in METRICS]
    out = full.drop(columns=flag_cols + [c for c in full.columns if c.startswith("_imp_")], errors="ignore")
    out = out.dropna(subset=list(METRICS), how="all").reset_index(drop=True)

    summary = _summarise(per_room)
    return out, {"per_room": per_room, "summary": summary}


def _summarise(per_room: dict[str, dict[str, Any]]) -> dict[str, Any]:
    real = interp = nbr = drop_ = miss = 0
    for r in per_room.values():
        for counts in r["metrics"].values():
            real += counts["hours_real"]
            interp += counts["hours_interpolated"]
            nbr += counts["hours_neighbor_imputed"]
            drop_ += counts["hours_dropped"]
            miss += counts["hours_missing_pre"]
    total = real + miss
    synth = interp + nbr
    return {
        "hours_real": real,
        "hours_interpolated": interp,
        "hours_neighbor_imputed": nbr,
        "hours_dropped": drop_,
        "synth_pct": round(100.0 * synth / total, 1) if total else 0.0,
    }

def fill_flagged_windows(
    indoor_hourly: pd.DataFrame,
    rooms_df: pd.DataFrame,
    anomalies: list[dict],
) -> pd.DataFrame:
    """Fill exactly the (room_id, hour) cells named by `anomalies` (each a
    {room_id, metric, start, end} dict from `anomaly.py`) using same-floor
    hour-of-day neighbour means, falling back to the room's own hour-of-day
    mean when it has no floor siblings with real data.

    Leaves every other cell untouched. This repairs a detected sensor
    fault regardless of the site's general imputation setting
    (that flag governs `impute_indoor_hourly` above, which fills the
    site's ordinary data gaps and has a much larger blast radius)."""
    if indoor_hourly is None or indoor_hourly.empty or not anomalies:
        return indoor_hourly

    df = indoor_hourly.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])
    floor_map = _room_floor_map(rooms_df)

    for ev in anomalies:
        metric = ev["metric"]
        room_id = ev["room_id"]
        window = pd.date_range(ev["start"], ev["end"], freq="h")
        floor = floor_map.get(room_id, "unassigned")
        siblings = [rid for rid, f in floor_map.items() if f == floor and rid != room_id]

        source = df[df["room_id"].isin(siblings)] if siblings else df[df["room_id"] == room_id]
        source = source[source[metric].notna()]
        if source.empty:
            continue
        by_hour = source.groupby(source["hour_local"].dt.hour)[metric].apply(_drop_outliers)
        by_hour = by_hour.droplevel(-1).groupby(level=0).mean()
        if by_hour.dropna().empty:
            continue

        mask = (df["room_id"] == room_id) & df["hour_local"].isin(window)
        df.loc[mask, metric] = df.loc[mask, "hour_local"].dt.hour.map(by_hour)

    return df


def patch_daily_for_events(
    indoor_hourly: pd.DataFrame,
    indoor_daily: pd.DataFrame,
    anomalies: list[dict],
    op_hours: dict[int, tuple[int, int] | None] | None = None,
) -> pd.DataFrame:
    """Recompute only the (room_id, date) cells touched by `anomalies` from
    the already gap-filled hourly data, mirroring daily_from_hourly's
    per-metric aggregation (median for pm25, mean for the rest). Every
    other cell in indoor_daily is left exactly as the database returned it,
    so fixing one detected sensor fault can't shift any other room-day's
    number."""
    if indoor_daily is None or indoor_daily.empty or not anomalies:
        return indoor_daily

    from .op_hours import filter_to_op_hours

    df = indoor_hourly.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])
    out = indoor_daily.copy()
    out_dates = pd.to_datetime(out["date_local"]).dt.date

    touched: set[tuple[str, Any]] = set()
    for ev in anomalies:
        for d in pd.date_range(ev["start"], ev["end"], freq="D"):
            touched.add((ev["room_id"], d.date()))

    for room_id, day in touched:
        day_df = df[(df["room_id"] == room_id) & (df["hour_local"].dt.date == day)]
        if op_hours:
            day_df = filter_to_op_hours(day_df, op_hours, ts_col="hour_local")
        if day_df.empty:
            continue
        mask = (out["room_id"] == room_id) & (out_dates == day)
        if not mask.any():
            continue
        out.loc[mask, "pm25"] = day_df["pm25"].median()
        for m in ("co2", "temperature", "humidity"):
            if m in day_df.columns:
                out.loc[mask, m] = day_df[m].mean()

    return out


def daily_from_hourly(
    hourly_df: pd.DataFrame,
    op_hours: dict[int, tuple[int, int] | None] | None,
) -> pd.DataFrame:
    """Re-derive indoor_daily from imputed hourly, applying op-hours filter.

    Aggregations mirror the database query that originally produced
    indoor_daily, but operate on hourly already-aggregated values:
      pm25      -> median of hourly medians
      co2/temp/humidity -> mean of hourly means
      record_count      -> sum of hourly record counts

    Returns one row per (date_local, room_id)."""
    if hourly_df is None or hourly_df.empty:
        return pd.DataFrame()
    df = hourly_df.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])
    if op_hours:
        from .op_hours import filter_to_op_hours
        df = filter_to_op_hours(df, op_hours, ts_col="hour_local")
        if df.empty:
            return pd.DataFrame()
    df["date_local"] = df["hour_local"].dt.date
    agg = df.groupby(["date_local", "room_id"], as_index=False).agg(
        pm25=("pm25", "median"),
        co2=("co2", "mean"),
        temperature=("temperature", "mean"),
        humidity=("humidity", "mean"),
        record_count=("record_count", "sum"),
    )
    return agg.sort_values(["room_id", "date_local"]).reset_index(drop=True)
