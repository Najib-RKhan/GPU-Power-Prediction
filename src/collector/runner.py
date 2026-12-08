"""Run-collection orchestrator. Drives workloads, samples GPU, writes parquet + metadata."""

import collections
import datetime
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

# Make both `python src/collector/runner.py` and `python -m collector.runner` work from the project root.
if __name__ == "__main__":
    _src = Path(__file__).resolve().parent.parent
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from collector.events import EventLog
from collector.sampler import SamplerThread
from workloads.base import Workload
from workloads.matmul import MatmulWorkload


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return None


def _gpu_metadata() -> dict:
    from pynvml import (
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetName,
        nvmlInit,
        nvmlShutdown,
        nvmlSystemGetDriverVersion,
    )

    nvmlInit()
    try:
        handle = nvmlDeviceGetHandleByIndex(0)
        name = nvmlDeviceGetName(handle)
        driver = nvmlSystemGetDriverVersion()
        if isinstance(name, bytes):
            name = name.decode()
        if isinstance(driver, bytes):
            driver = driver.decode()
        return {"gpu_name": name, "driver_version": driver}
    finally:
        nvmlShutdown()


def _write_metadata(output_dir: Path) -> None:
    gpu = _gpu_metadata()
    metadata = {
        "gpu_name": gpu["gpu_name"],
        "driver_version": gpu["driver_version"],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "hostname": socket.gethostname(),
        "iso_timestamp": datetime.datetime.now().astimezone().isoformat(),
        "git_sha": _git_sha(),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


_SAMPLES_SCHEMA: list[tuple[str, str]] = [
    ("ts_ns",         "int64"),
    ("power_w",       "float32"),
    ("util_gpu",      "uint8"),
    ("util_mem",      "uint8"),
    ("clock_sm",      "uint16"),
    ("clock_mem",     "uint16"),
    ("temp",          "uint8"),
    ("power_limit_w", "float32"),
    ("fan_pct",       "uint8"),
    ("pstate",        "uint8"),
    ("pcie_tx_kbps",  "uint32"),
    ("pcie_rx_kbps",  "uint32"),
]


def _cast_samples(df: pd.DataFrame) -> pd.DataFrame:
    for col, dtype in _SAMPLES_SCHEMA:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if dtype.startswith("float"):
            df[col] = numeric.astype(dtype)
        else:
            df[col] = numeric.fillna(0).astype(dtype)
    return df[[col for col, _ in _SAMPLES_SCHEMA]]


def _events_to_dataframe(events: list[dict]) -> pd.DataFrame:
    rows = []
    for e in events:
        params = e.get("params")
        rows.append({
            "ts_ns":       e["ts_ns"],
            "event_type":  e["event_type"],
            "workload":    e.get("workload", ""),
            "params_json": json.dumps(params) if params is not None else "{}",
        })
    df = pd.DataFrame(rows)
    df["ts_ns"]       = df["ts_ns"].astype("int64")
    df["event_type"]  = df["event_type"].astype("string")
    df["workload"]    = df["workload"].astype("string")
    df["params_json"] = df["params_json"].astype("string")
    return df


def run_collection(
    workloads: list[tuple[Workload, float, float]],
    output_dir: Path,
    sample_deque: collections.deque,
    device: torch.device,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    event_log = EventLog()
    sampler = SamplerThread()
    sampler.start()
    try:
        for workload, duration_s, idle_after_s in workloads:
            workload.setup(device)
            workload.run(duration_s, event_log)
            workload.teardown()
            time.sleep(idle_after_s)
    finally:
        sampler.stop()
        sampler.join()

    sample_deque.extend(sampler.samples())

    samples_df = _cast_samples(pd.DataFrame(list(sample_deque)))
    samples_df.to_parquet(output_dir / "samples.parquet", engine="pyarrow")

    events_df = _events_to_dataframe(event_log.to_records())
    events_df.to_parquet(output_dir / "events.parquet", engine="pyarrow")

    _write_metadata(output_dir)


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)

    from workloads.memcopy import MemcopyWorkload
    from workloads.transformer import TransformerWorkload

    device = torch.device("cuda:0")

    # ~16-minute sweep: 13 workloads × 60 s + idle gaps.
    # Grouped by regime so phase boundaries are unambiguous in the parquet.
    workloads: list[tuple[Workload, float, float]] = [
        # Matmul — compute-bound (4 combos)
        (MatmulWorkload(N=2048, dtype=torch.float32), 60.0, 15.0),
        (MatmulWorkload(N=4096, dtype=torch.float32), 60.0, 15.0),
        (MatmulWorkload(N=4096, dtype=torch.float16), 60.0, 15.0),
        (MatmulWorkload(N=8192, dtype=torch.float16), 60.0, 15.0),
        # Memcopy — memory-bound (5 combos: sequential vs strided, fp32/fp16)
        (MemcopyWorkload(size_mb=256, stride=1, dtype=torch.float32), 60.0, 15.0),
        (MemcopyWorkload(size_mb=512, stride=1, dtype=torch.float32), 60.0, 15.0),
        (MemcopyWorkload(size_mb=256, stride=4, dtype=torch.float32), 60.0, 15.0),
        (MemcopyWorkload(size_mb=256, stride=1, dtype=torch.float16), 60.0, 15.0),
        (MemcopyWorkload(size_mb=512, stride=4, dtype=torch.float16), 60.0, 15.0),
        # Transformer — mixed regime (4 combos: batch × seq_len)
        (TransformerWorkload(batch_size=1, seq_len=128, dtype=torch.float16), 60.0, 15.0),
        (TransformerWorkload(batch_size=4, seq_len=128, dtype=torch.float16), 60.0, 15.0),
        (TransformerWorkload(batch_size=8, seq_len=128, dtype=torch.float16), 60.0, 15.0),
        (TransformerWorkload(batch_size=8, seq_len=256, dtype=torch.float16), 60.0,  5.0),
    ]

    project_root = Path(__file__).resolve().parents[2]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_root / "data" / "runs" / timestamp

    sample_deque: collections.deque = collections.deque(maxlen=1_000_000)
    run_collection(workloads, output_dir, sample_deque, device)

    if sys.platform == "win32":
        ctypes.windll.winmm.timeEndPeriod(1)

    samples = list(sample_deque)
    powers = [s["power_w"] for s in samples if s["power_w"] is not None]
    mean_power = sum(powers) / len(powers) if powers else float("nan")

    print(f"workloads     : {len(workloads)}")
    print(f"samples       : {len(samples)}")
    print(f"mean power_w  : {mean_power:.2f}")
    print(f"output dir    : {output_dir}")
