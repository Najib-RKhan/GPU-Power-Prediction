"""Memory copy workload — stresses GPU memory bandwidth with minimal compute."""

import time

import torch

from collector.events import EventLog

_DTYPE_STR = {
    torch.float32: "fp32",
    torch.float16: "fp16",
}


class MemcopyWorkload:
    def __init__(self, size_mb: int, stride: int, dtype: torch.dtype) -> None:
        dtype_str = _DTYPE_STR.get(dtype, str(dtype))
        self.name = f"memcopy_{size_mb}mb_stride{stride}_{dtype_str}"
        self.params = {"size_mb": size_mb, "stride": stride, "dtype": dtype_str}
        self._size_mb = size_mb
        self._stride = stride
        self._dtype = dtype
        self._src: torch.Tensor | None = None
        self._dst: torch.Tensor | None = None
        self.n_elements: int = 0

    def setup(self, device: torch.device) -> None:
        itemsize = torch.finfo(self._dtype).bits // 8
        self.n_elements = (self._size_mb * 1024 * 1024) // itemsize
        self._src = torch.empty(self.n_elements, dtype=self._dtype, device=device)
        if self._stride > 1:
            # dst receives strided slice — size is ceil(n_elements / stride)
            dst_elements = (self.n_elements + self._stride - 1) // self._stride
            self._dst = torch.empty(dst_elements, dtype=self._dtype, device=device)
        else:
            self._dst = torch.empty(self.n_elements, dtype=self._dtype, device=device)

    def run(self, duration_s: float, event_log: EventLog) -> None:
        torch.cuda.synchronize()
        event_log.emit("phase_start", workload=self.name, params=self.params)

        src_bytes = self._src.numel() * self._src.element_size()
        t_start_ns = time.monotonic_ns()
        end_ns = t_start_ns + int(duration_s * 1e9)
        n_iters = 0

        if self._stride == 1:
            while time.monotonic_ns() < end_ns:
                self._dst.copy_(self._src)
                n_iters += 1
        else:
            while time.monotonic_ns() < end_ns:
                self._dst.copy_(self._src[:: self._stride])
                n_iters += 1

        torch.cuda.synchronize()
        event_log.emit(
            "phase_end",
            workload=self.name,
            duration_ns=time.monotonic_ns() - t_start_ns,
            n_iters=n_iters,
            bytes_transferred=n_iters * src_bytes,
        )

    def teardown(self) -> None:
        del self._src
        del self._dst
        self._src = None
        self._dst = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from collector.events import EventLog

    for stride in [1, 4]:
        workload = MemcopyWorkload(size_mb=256, stride=stride, dtype=torch.float32)
        workload.setup(device)
        log = EventLog()
        workload.run(duration_s=5.0, event_log=log)
        workload.teardown()
        print(f"stride={stride}", log.to_records())
