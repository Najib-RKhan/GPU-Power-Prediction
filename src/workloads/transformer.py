"""Transformer inference workload — repeats forward passes for a fixed wall-clock duration."""

import time

import torch
from transformers import AutoModelForCausalLM

from collector.events import EventLog

_DTYPE_STR = {
    torch.float32: "fp32",
    torch.float16: "fp16",
}


class TransformerWorkload:
    def __init__(
        self,
        batch_size: int,
        seq_len: int,
        dtype: torch.dtype,
        model_name: str = "gpt2",
    ) -> None:
        dtype_str = _DTYPE_STR.get(dtype, str(dtype))
        model_slug = model_name.replace("/", "_")
        self.name = f"transformer_{model_slug}_b{batch_size}_s{seq_len}_{dtype_str}"
        self.params = {
            "model_name": model_name,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "dtype": dtype_str,
        }
        self._model_name = model_name
        self._batch_size = batch_size
        self._seq_len = seq_len
        self._dtype = dtype
        self._model: AutoModelForCausalLM | None = None
        self._input_ids: torch.Tensor | None = None
        self._no_grad: torch.no_grad | None = None

    def setup(self, device: torch.device) -> None:
        self._no_grad = torch.no_grad()
        self._no_grad.__enter__()

        self._model = AutoModelForCausalLM.from_pretrained(self._model_name)
        self._model = self._model.to(device)
        if self._dtype == torch.float16:
            self._model = self._model.half()
        self._model.eval()

        vocab_size = self._model.config.vocab_size
        self._input_ids = torch.randint(
            0, vocab_size, (self._batch_size, self._seq_len), device=device
        )

    def run(self, duration_s: float, event_log: EventLog) -> None:
        torch.cuda.synchronize()
        event_log.emit("phase_start", workload=self.name, params=self.params)

        t_start_ns = time.monotonic_ns()
        end_ns = t_start_ns + int(duration_s * 1e9)
        n_iters = 0
        while time.monotonic_ns() < end_ns:
            self._model(self._input_ids)
            n_iters += 1

        torch.cuda.synchronize()
        event_log.emit(
            "phase_end",
            workload=self.name,
            duration_ns=time.monotonic_ns() - t_start_ns,
            n_iters=n_iters,
        )

    def teardown(self) -> None:
        del self._model
        del self._input_ids
        self._model = None
        self._input_ids = None
        torch.cuda.empty_cache()
        if self._no_grad is not None:
            self._no_grad.__exit__(None, None, None)
            self._no_grad = None


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workload = TransformerWorkload(batch_size=4, seq_len=128, dtype=torch.float16)
    workload.setup(device)

    from collector.events import EventLog

    log = EventLog()
    workload.run(duration_s=5.0, event_log=log)
    workload.teardown()

    print(log.to_records())
