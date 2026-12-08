"""Matmul workload — repeats torch.matmul for a fixed wall-clock duration."""

import time

import torch

from collector.events import EventLog


class MatmulWorkload:
    def __init__(self, N: int, dtype: torch.dtype) -> None:
        self.name = "matmul"
        self.params = {"N": N, "dtype": str(dtype)}
        self._N = N
        self._dtype = dtype
        self._A: torch.Tensor | None = None
        self._B: torch.Tensor | None = None

    def setup(self, device: torch.device) -> None:
        self._A = torch.randn(self._N, self._N, dtype=self._dtype, device=device)
        self._B = torch.randn(self._N, self._N, dtype=self._dtype, device=device)

    def run(self, duration_s: float, event_log: EventLog) -> None:
        torch.cuda.synchronize()
        event_log.emit("phase_start", workload=self.name, params=self.params)

        t_start_ns = time.monotonic_ns()
        end_ns = t_start_ns + int(duration_s * 1e9)
        while time.monotonic_ns() < end_ns:
            torch.matmul(self._A, self._B)

        torch.cuda.synchronize()
        event_log.emit(
            "phase_end",
            workload=self.name,
            duration_ns=time.monotonic_ns() - t_start_ns,
        )

    def teardown(self) -> None:
        del self._A
        del self._B
        self._A = None
        self._B = None
        torch.cuda.empty_cache()
