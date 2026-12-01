# sensor-gapfill

Find bad hours in indoor air-quality sensor data and fill them, with a record of which hours are real and which are filled.

![Room A before and after repair, next to the true values](docs/demo.png)

Indoor sensors drop out, go offline, get stuck on one value, or send readings that the upstream validator throws away. A monthly report built on that data either shows holes or quietly averages over them. This package does three things:

1. **Finds bad readings.** A value that stays identical for 12+ hours, PM2.5 above 500, humidity outside 0-100, or CO2 at the sensor cap is blanked (`nullify_anomalies`). Hours where the device kept sending but every reading was rejected are flagged separately from real outages (`detect_scrubbed_reading_gaps`).
2. **Fills gaps in tiers** (`impute_indoor_hourly`):
   - gaps of 1-2 hours: straight-line interpolation within the room;
   - longer gaps: the same hour of day averaged across other rooms on the same floor (outliers removed), plus a little bounded noise so the fill doesn't look flat;
   - a room with no real readings for a metric is never filled, so a broken sensor can't produce a whole invented month.
3. **Keeps provenance.** Every room and metric gets a count of real, interpolated, neighbour-filled and dropped hours, so a report can state how much of its data was filled.

## Run the demo

```
uv run --with pandas --with matplotlib python demo.py
```

It builds a synthetic week for three rooms on one floor, damages room A (short dropouts, a 10-hour outage, a 14-hour stuck reading, 5 hours of rejected readings), repairs it and compares with the true values:

| Gap type | Hours | Mean error vs truth |
|---|---|---|
| 1-2 h (interpolated) | 4 | 1.0 µg/m³ |
| longer (floor-neighbour fill) | 29 | 4.4 µg/m³ |

The neighbour fill runs low in this demo because room A reads about 2 µg/m³ above its neighbours. Adding a per-room offset would close most of that gap.

## Context

I wrote this for a monthly indoor air-quality report pipeline (Python, pandas, ClickHouse, React, PPTX export), designed and built end to end with Claude Code (Claude Opus). This repo holds only the cleaning and gap-filling part, run on synthetic data.
