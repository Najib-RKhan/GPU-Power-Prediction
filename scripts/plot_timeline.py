import matplotlib.pyplot as plt
import pandas as pd

run_dir = r"c:\GPU Power Prediction\data\runs\20260508_025746" + "\\"

samples = pd.read_parquet(run_dir + "samples.parquet")
events  = pd.read_parquet(run_dir + "events.parquet")

# normalize timestamps to seconds from start
t0 = samples["ts_ns"].iloc[0]
samples["t"] = (samples["ts_ns"] - t0) / 1e9
events["t"]  = (events["ts_ns"]  - t0) / 1e9

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

axes[0].plot(samples["t"], samples["power_w"])
axes[0].set_ylabel("Power (W)")

axes[1].plot(samples["t"], samples["util_gpu"], label="GPU util")
axes[1].plot(samples["t"], samples["util_mem"], label="Mem util")
axes[1].legend()
axes[1].set_ylabel("Utilization (%)")

axes[2].plot(samples["t"], samples["clock_sm"], label="SM clock")
axes[2].plot(samples["t"], samples["clock_mem"], label="Mem clock")
axes[2].legend()
axes[2].set_ylabel("Clock (MHz)")

# draw workload phase markers
for _, ev in events.iterrows():
    color = "green" if ev["event_type"] == "phase_start" else "red"
    for ax in axes:
        ax.axvline(ev["t"], color=color, alpha=0.4, linestyle="--")

axes[2].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(r"c:\GPU Power Prediction\scripts\timeline_check.png", dpi=150)
plt.show()
