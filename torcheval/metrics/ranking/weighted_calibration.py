

from typing import Iterable, Optional, TypeVar, Union

import torch
from torcheval.metrics.functional.ranking.weighted_calibration import (
    _weighted_calibration_update,
)
from torcheval.metrics.metric import Metric

TWeightedCalibration = TypeVar("TWeightedCalibration")


class WeightedCalibration(Metric[torch.Tensor]):

    def __init__(
        self: TWeightedCalibration,
        *,
        num_tasks: int = 1,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        if num_tasks < 1:
            raise ValueError(
                "`num_tasks` value should be greater than and equal to 1, but received {num_tasks}. "
            )
        self.num_tasks = num_tasks
        self._add_state(
            "weighted_input_sum",
            torch.zeros(self.num_tasks, dtype=torch.float64, device=self.device),
        )
        self._add_state(
            "weighted_target_sum",
            torch.zeros(self.num_tasks, dtype=torch.float64, device=self.device),
        )

    @torch.inference_mode()
    def update(
        self: TWeightedCalibration,
        input: torch.Tensor,
        target: torch.Tensor,
        weight: Union[float, int, torch.Tensor] = 1.0,
    ) -> TWeightedCalibration:
        pass

    @torch.inference_mode()
    def compute(self: TWeightedCalibration) -> torch.Tensor:
        """
        Return the weighted calibration.  If no ``update()`` calls are made before
        ``compute()`` is called, return an empty tensor.

        Returns:
            Tensor: The return value of weighted calibration for each task (num_tasks,).
        """
        if torch.any(self.weighted_target_sum == 0.0):
            return torch.empty(0)

        weighted_calibration = self.weighted_input_sum / self.weighted_target_sum
        return weighted_calibration

    @torch.inference_mode()
    def merge_state(
        self: TWeightedCalibration, metrics: Iterable[TWeightedCalibration]
    ) -> TWeightedCalibration:
        """
        Merge the metric state with its counterparts from other metric instances.

        Args:
            metrics (Iterable[Metric]): metric instances whose states are to be merged.
        """
        for metric in metrics:
            self.weighted_input_sum += metric.weighted_input_sum.to(self.device)
            self.weighted_target_sum += metric.weighted_target_sum.to(self.device)
        return self
