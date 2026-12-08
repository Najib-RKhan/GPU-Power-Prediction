import pandas as pd
import json
import numpy as np

run_dir = r"c:\GPU Power Prediction\data\runs\20260508_025746" + "\\"

samples = pd.read_parquet(run_dir + "samples.parquet")
events  = pd.read_parquet(run_dir + "events.parquet")
meta    = json.load(open(run_dir + "metadata.json"))

print("=== shape ===")
print(samples.shape)

print("\n=== dtypes ===")
print(samples.dtypes)

print("\n=== null counts ===")
print(samples.isnull().sum())

print("\n=== power_w describe ===")
print(samples["power_w"].describe())

print("\n=== clock_sm describe ===")
print(samples["clock_sm"].describe())

print("\n=== events ===")
print(events.to_string())

print("\n=== metadata ===")
print(json.dumps(meta, indent=2))

# --- Power spike check ---
print("\n=== power_w spike check ===")
ts = samples["ts_ns"].values
pw = samples["power_w"].values

starts = events[events["event_type"] == "phase_start"]["ts_ns"].values
ends   = events[events["event_type"] == "phase_end"]["ts_ns"].values

for i, (s, e) in enumerate(zip(starts, ends)):
    mask_active = (ts >= s) & (ts <= e)
    mask_idle   = (ts < starts[0]) if i == 0 else (ts > ends[i - 1]) & (ts < s)
    active_mean = pw[mask_active].mean() if mask_active.any() else float("nan")
    idle_mean   = pw[mask_idle].mean()   if mask_idle.any()   else float("nan")
    params      = events[events["ts_ns"] == s].iloc[0]["params_json"][:40]
    print(f"  phase {i} ({params}): active={active_mean:.1f}W  idle={idle_mean:.1f}W  spike={active_mean - idle_mean:+.1f}W")

# --- clock_sm variation ---
print("\n=== clock_sm variation ===")
print(f"  unique values : {samples['clock_sm'].nunique()}")
print(f"  std           : {samples['clock_sm'].std():.1f} MHz")

# --- Event timestamps within sample range ---
print("\n=== event ts range check ===")
ts_min, ts_max = int(samples["ts_ns"].min()), int(samples["ts_ns"].max())
print(f"  samples range : {ts_min} .. {ts_max}")
for _, row in events.iterrows():
    within = ts_min <= int(row["ts_ns"]) <= ts_max
    status = "OK  " if within else "FAIL"
    print(f"  [{status}] {row['event_type']:12s}  ts={row['ts_ns']}")
