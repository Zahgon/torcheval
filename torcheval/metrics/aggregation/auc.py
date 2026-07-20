

from typing import Iterable, Optional, TypeVar

import torch

from torcheval.metrics.functional.aggregation.auc import (
    _auc_compute,
    _auc_update_input_check,
)
from torcheval.metrics.metric import Metric


TAUC = TypeVar("TAUC")


class AUC(Metric[torch.Tensor]):

    def __init__(
        self: TAUC,
        *,
        reorder: bool = True,
        n_tasks: int = 1,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        self._add_state("x", [])
        self._add_state("y", [])
        self.n_tasks = n_tasks
        self.reorder = reorder

    @torch.inference_mode()
    def update(self: TAUC, x: torch.Tensor, y: torch.Tensor) -> TAUC:
        pass

    @torch.inference_mode()
    def compute(self: TAUC) -> torch.Tensor:
        """Computes AUC based on inputs passed in to ``update`` previously."""

        if not self.x or not self.y:
            return torch.tensor([])

        return _auc_compute(
            torch.cat(self.x, dim=1), torch.cat(self.y, dim=1), reorder=self.reorder
        )

    @torch.inference_mode()
    def merge_state(self: TAUC, metrics: Iterable[TAUC]) -> TAUC:
        self._prepare_for_merge_state()
        for metric in metrics:
            if metric.x:
                metric_x = torch.cat(metric.x, dim=1).to(self.device)
                metric_y = torch.cat(metric.y, dim=1).to(self.device)
                self.x.append(metric_x)
                self.y.append(metric_y)
        return self

    @torch.inference_mode()
    def _prepare_for_merge_state(self: TAUC) -> None:
        if self.x and self.y:
            self.x = [torch.cat(self.x, dim=1)]
            self.y = [torch.cat(self.y, dim=1)]
