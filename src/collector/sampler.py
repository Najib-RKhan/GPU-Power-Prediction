"""GPU telemetry sampler using pynvml. Runs as a daemon thread."""

import collections
import threading
import time

from pynvml import (
    nvmlDeviceGetClockInfo,
    nvmlDeviceGetFanSpeed,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetPcieThroughput,
    nvmlDeviceGetPerformanceState,
    nvmlDeviceGetPowerManagementLimit,
    nvmlDeviceGetPowerManagementLimitConstraints,
    nvmlDeviceGetPowerUsage,
    nvmlDeviceGetTemperature,
    nvmlDeviceGetUtilizationRates,
    nvmlInit,
    nvmlShutdown,
    NVML_CLOCK_MEM,
    NVML_CLOCK_SM,
    NVML_TEMPERATURE_GPU,
    NVML_PCIE_UTIL_TX_BYTES,
    NVML_PCIE_UTIL_RX_BYTES,
)

_PERIOD_NS = 20_000_000  # 20 ms → 50 Hz


def _power_limit_w(handle) -> float | None:
    # nvmlDeviceGetPowerManagementLimit is unsupported on some laptop GPUs;
    # fall back to the upper bound from constraints (== effective TDP cap).
    try:
        return nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
    except Exception:
        pass
    try:
        return nvmlDeviceGetPowerManagementLimitConstraints(handle)[1] / 1000.0
    except Exception:
        return None


def _get(fn, *args, divisor=None):
    try:
        v = fn(*args)
        return v / divisor if divisor is not None else v
    except Exception:
        return None


def _sample(handle) -> dict:
    util = None
    try:
        util = nvmlDeviceGetUtilizationRates(handle)
    except Exception:
        pass

    pstate = _get(nvmlDeviceGetPerformanceState, handle)

    return {
        "ts_ns": time.monotonic_ns(),
        "power_w": _get(nvmlDeviceGetPowerUsage, handle, divisor=1000.0),
        "util_gpu": util.gpu if util is not None else None,
        "util_mem": util.memory if util is not None else None,
        "clock_sm": _get(nvmlDeviceGetClockInfo, handle, NVML_CLOCK_SM),
        "clock_mem": _get(nvmlDeviceGetClockInfo, handle, NVML_CLOCK_MEM),
        "temp": _get(nvmlDeviceGetTemperature, handle, NVML_TEMPERATURE_GPU),
        "power_limit_w": _power_limit_w(handle),
        "fan_pct": _get(nvmlDeviceGetFanSpeed, handle),
        "pstate": int(pstate) if pstate is not None else None,
        "pcie_tx_kbps": _get(nvmlDeviceGetPcieThroughput, handle, NVML_PCIE_UTIL_TX_BYTES),
        "pcie_rx_kbps": _get(nvmlDeviceGetPcieThroughput, handle, NVML_PCIE_UTIL_RX_BYTES),
    }


def _run(stop_event: threading.Event, buf: collections.deque) -> None:
    nvmlInit()
    try:
        handle = nvmlDeviceGetHandleByIndex(0)
        next_t = time.monotonic_ns()
        while not stop_event.is_set():
            buf.append(_sample(handle))
            next_t += _PERIOD_NS
            now = time.monotonic_ns()
            if next_t <= now:
                # Fell behind — reset instead of spinning to catch up
                next_t = now + _PERIOD_NS
            else:
                sleep_s = (next_t - now) / 1e9
                time.sleep(sleep_s)
    finally:
        nvmlShutdown()


class SamplerThread:
    def __init__(self, maxlen: int = 100_000):
        self.buf: collections.deque = collections.deque(maxlen=maxlen)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=_run,
            args=(self._stop, self.buf),
            daemon=True,
            name="gpu-sampler",
        )

    def start(self) -> "SamplerThread":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float = 2.0) -> None:
        self._thread.join(timeout=timeout)

    def samples(self) -> list[dict]:
        return list(self.buf)


def _diagnostics(data: list[dict], elapsed_s: float) -> None:
    n = len(data)
    hz = n / elapsed_s if elapsed_s > 0 else 0
    hz_ok = hz >= 15
    print(f"[{'OK' if hz_ok else 'FAIL'}] sample rate : {hz:.1f} Hz  ({n} samples / {elapsed_s:.2f}s)")

    # Monotonic timestamps
    ts = [s["ts_ns"] for s in data]
    mono_ok = all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))
    print(f"[{'OK' if mono_ok else 'FAIL'}] ts_ns monotonic")

    # Per-field presence
    FIELDS = [
        "power_w", "util_gpu", "util_mem", "clock_sm", "clock_mem",
        "temp", "power_limit_w", "fan_pct", "pstate",
        "pcie_tx_kbps", "pcie_rx_kbps",
    ]
    for field in FIELDS:
        vals = [s[field] for s in data if s[field] is not None]
        pct = 100 * len(vals) / n if n else 0
        if vals:
            lo, hi = min(vals), max(vals)
            print(f"[OK  ] {field:<14} {pct:5.1f}% present  range=[{lo}, {hi}]")
        else:
            print(f"[WARN] {field:<14}   0.0% present (unsupported on this GPU)")


if __name__ == "__main__":
    import sys

    # Raise Windows timer resolution to 1 ms so sleep(0.02) actually sleeps ~20 ms
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)

    sampler = SamplerThread()
    t0 = time.monotonic()
    sampler.start()
    time.sleep(5)
    sampler.stop()
    sampler.join()
    elapsed = time.monotonic() - t0

    if sys.platform == "win32":
        ctypes.windll.winmm.timeEndPeriod(1)

    data = sampler.samples()
    _diagnostics(data, elapsed)
