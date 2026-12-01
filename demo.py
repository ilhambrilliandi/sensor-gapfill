"""Demo: repair one week of synthetic indoor PM2.5 data and compare with the truth.

Three rooms share a floor. Room A gets every kind of damage a real sensor shows:
short dropouts, a long outage, a stuck reading and a run of readings the upstream
validator threw away. The pipeline finds the bad hours, fills them, and the chart
shows the result next to the true values we started from.

    uv run --with pandas --with matplotlib python demo.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gapfill.anomaly import detect_scrubbed_reading_gaps, nullify_anomalies
from gapfill.imputation import _classify_gap_runs, daily_from_hourly, impute_indoor_hourly

rng = np.random.default_rng(7)
START, END = "2026-03-02", "2026-03-08"
hours = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h")

# Shared floor pattern (busy daytime, quiet night) plus a per-room offset and noise.
floor = 18 + 10 * np.clip(np.sin((hours.hour.to_numpy() - 9) / 24 * 2 * np.pi), 0, None) + 3 * np.sin(np.arange(len(hours)) / 40)
truth = {r: floor + off + rng.normal(0, 1.5, len(hours)) for r, off in [("A", 2), ("B", 0), ("C", -1)]}

rows = []
for room, values in truth.items():
    for ts, v in zip(hours, values):
        rows.append({"hour_local": ts, "room_id": room, "pm25": round(v, 1), "co2": np.nan,
                     "temperature": np.nan, "humidity": np.nan, "record_count": 12})
raw = pd.DataFrame(rows)

# Damage room A.
a = raw["room_id"] == "A"
at = lambda d, h: a & (raw["hour_local"] == pd.Timestamp(d) + pd.Timedelta(hours=h))
span = lambda d, h0, n: a & raw["hour_local"].between(pd.Timestamp(d) + pd.Timedelta(hours=h0),
                                                     pd.Timestamp(d) + pd.Timedelta(hours=h0 + n - 1))
for d, h in [("2026-03-02", 10), ("2026-03-03", 14), ("2026-03-03", 15), ("2026-03-07", 9)]:
    raw.loc[at(d, h), "pm25"] = np.nan                                            # short dropouts
raw.loc[span("2026-03-04", 6, 10), ["pm25", "record_count"]] = [np.nan, 0]        # 10 h outage
raw.loc[span("2026-03-05", 8, 14), "pm25"] = 37.0                                 # stuck sensor, 14 h
raw.loc[span("2026-03-06", 12, 5), "pm25"] = np.nan                               # readings rejected upstream,
                                                                                  # device still pinging

daily = daily_from_hourly(raw, None)
cleaned, _, stuck = nullify_anomalies(raw, daily)
rejected = detect_scrubbed_reading_gaps(raw)
filled, meta = impute_indoor_hourly(cleaned, pd.DataFrame({"room_id": ["A", "B", "C"], "parent_room_name": "Floor 1"}),
                                    START, END)

# Report.
print("Stuck runs found:   ", [(e["room_id"], str(e["start"]), e["hours"]) for e in stuck])
print("Rejected runs found:", [(e["room_id"], str(e["start"]), e["hours"]) for e in rejected])
print("Room A, PM2.5 hours:", meta["per_room"]["A"]["metrics"]["pm25"])

ra = filled[filled["room_id"] == "A"].set_index("hour_local")["pm25"].reindex(hours)
before = cleaned[cleaned["room_id"] == "A"].set_index("hour_local")["pm25"].reindex(hours)
gap_len = _classify_gap_runs(before.isna())
true_a = pd.Series(truth["A"], index=hours)
for label, m in [("short gaps (interpolated)", (gap_len > 0) & (gap_len <= 2)), ("long gaps (neighbour fill)", gap_len > 2)]:
    print(f"Mean error vs truth, {label}: {(ra[m] - true_a[m]).abs().mean():.1f} ug/m3 over {int(m.sum())} h")

# Chart.
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(hours, true_a, color="#bbbbbb", lw=1, label="True value")
ax.plot(hours, raw[a].set_index("hour_local")["pm25"].reindex(hours), color="#d1495b", lw=1.2, label="Raw sensor (stuck run in red)")
ax.plot(hours, before, color="#222222", lw=1.4, label="After cleaning")
ax.plot(hours, ra.where(before.isna()), color="#2e86ab", lw=2, label="Filled")
ax.set_ylabel("PM2.5 (ug/m3)")
ax.set_title("Room A: detect bad hours, fill gaps, compare with truth")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("docs/demo.png", dpi=150)
print("Saved docs/demo.png")
