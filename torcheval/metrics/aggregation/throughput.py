

import logging
from typing import Iterable, Optional, TypeVar

import torch

from torcheval.metrics.metric import Metric

TThroughput = TypeVar("TThroughput")

_logger: logging.Logger = logging.getLogger(__name__)


class Throughput(Metric[torch.Tensor]):

    def __init__(
        self: TThroughput,
        *,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        self._add_state(
            "num_total", torch.tensor(0.0, device=self.device, dtype=torch.float64)
        )
        self._add_state(
            "elapsed_time_sec",
            torch.tensor(0.0, device=self.device, dtype=torch.float64),
        )

    @torch.inference_mode()
    def update(
        self: TThroughput,
        num_processed: int,
        elapsed_time_sec: float,
    ) -> TThroughput:
        pass

    @torch.inference_mode()
    def compute(self: TThroughput) -> torch.Tensor:
        if not self.elapsed_time_sec:
            _logger.warning("No calls to update() have been made - returning 0.0")
            return torch.tensor(0.0, device=self.device, dtype=torch.float64)

        return self.num_total / self.elapsed_time_sec

    @torch.inference_mode()
    def merge_state(self: TThroughput, metrics: Iterable[TThroughput]) -> TThroughput:
        for metric in metrics:
            self.num_total += metric.num_total.to(self.device)
            self.elapsed_time_sec = torch.max(
                self.elapsed_time_sec, metric.elapsed_time_sec.to(self.device)
            )
        return self
