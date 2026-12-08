"""Thread-safe event log."""

import collections
import threading
import time


class EventLog:
    def __init__(self) -> None:
        self._events: collections.deque = collections.deque()
        self._lock = threading.Lock()

    def emit(self, event_type: str, **kwargs) -> None:
        event = {"ts_ns": time.monotonic_ns(), "event_type": event_type, **kwargs}
        with self._lock:
            self._events.append(event)

    def to_records(self) -> list[dict]:
        with self._lock:
            return [dict(e) for e in self._events]
