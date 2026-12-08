"""Workload protocol."""

from typing import Protocol

import torch

from collector.events import EventLog


class Workload(Protocol):
    name: str
    params: dict

    def setup(self, device: torch.device) -> None: ...

    def run(self, duration_s: float, event_log: EventLog) -> None: ...

    def teardown(self) -> None: ...
