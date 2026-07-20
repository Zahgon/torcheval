

from typing import Iterable, Optional, Tuple, TypeVar, Union

import torch

from torcheval.metrics.functional.regression.mean_squared_error import (
    _mean_squared_error_compute,
    _mean_squared_error_param_check,
    _mean_squared_error_update,
)
from torcheval.metrics.metric import Metric

TWindowedMeanSquaredError = TypeVar("TWindowedMeanSquaredError")


class WindowedMeanSquaredError(
    Metric[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]
):

    def __init__(
        self: TWindowedMeanSquaredError,
        *,
        num_tasks: int = 1,
        max_num_updates: int = 100,
        enable_lifetime: bool = True,
        multioutput: str = "uniform_average",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        _mean_squared_error_param_check(multioutput)
        if num_tasks < 1:
            raise ValueError(
                "`num_tasks` value should be greater than and equal to 1, but received {num_tasks}. "
            )
        if max_num_updates < 1:
            raise ValueError(
                "`max_num_updates` value should be greater than and equal to 1, but received {max_num_updates}. "
            )
        self.num_tasks = num_tasks
        self.max_num_updates = max_num_updates
        self.enable_lifetime = enable_lifetime
        self.multioutput = multioutput
        self.next_inserted = 0
        self.total_updates = 0

        if self.enable_lifetime:
            self._add_state(
                "sum_squared_error",
                torch.tensor(0.0, device=self.device),
            )
            self._add_state("sum_weight", torch.tensor(0.0, device=self.device))
        self._add_state(
            "windowed_sum_squared_error",
            torch.zeros(
                self.num_tasks,
                self.max_num_updates,
                device=self.device,
            ),
        )
        self._add_state(
            "windowed_sum_weight",
            torch.zeros(
                self.num_tasks,
                self.max_num_updates,
                device=self.device,
            ),
        )

    @torch.inference_mode()
    def update(
        self: TWindowedMeanSquaredError,
        input: torch.Tensor,
        target: torch.Tensor,
        *,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> TWindowedMeanSquaredError:
        pass

    @torch.inference_mode()
    def compute(
        self: TWindowedMeanSquaredError,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Return the Mean Squared Error.

        Empty tensor is returned if no calls to ``update()`` are made before ``compute()`` is called.
        """
        if self.total_updates == 0:
            if self.enable_lifetime:
                return torch.empty(0), torch.empty(0)
            else:
                return torch.empty(0)

        windowed_sum_squared_error = self.windowed_sum_squared_error.sum(dim=1)
        windowed_sum_weight = self.windowed_sum_weight.sum(dim=1)
        windowed_mse = _mean_squared_error_compute(
            windowed_sum_squared_error,
            self.multioutput,
            windowed_sum_weight,
        )

        if self.enable_lifetime:
            lifetime_mse = _mean_squared_error_compute(
                self.sum_squared_error,
                self.multioutput,
                self.sum_weight,
            )
            return (
                lifetime_mse.squeeze(),
                windowed_mse.squeeze(),
            )
        else:
            return windowed_mse.squeeze()

    @torch.inference_mode()
    def merge_state(
        self: TWindowedMeanSquaredError, metrics: Iterable[TWindowedMeanSquaredError]
    ) -> TWindowedMeanSquaredError:
        merge_max_num_updates = self.max_num_updates
        for metric in metrics:
            merge_max_num_updates += metric.max_num_updates
        cur_sum_squared_error = self.windowed_sum_squared_error
        cur_sum_weight = self.windowed_sum_weight
        self.windowed_sum_squared_error = torch.zeros(
            self.num_tasks,
            merge_max_num_updates,
            dtype=torch.float32,
            device=self.device,
        )
        self.windowed_sum_weight = torch.zeros(
            self.num_tasks,
            merge_max_num_updates,
            dtype=torch.float32,
            device=self.device,
        )

        cur_size = min(self.total_updates, self.max_num_updates)
        self.windowed_sum_squared_error[:, :cur_size] = cur_sum_squared_error[
            :, :cur_size
        ]
        self.windowed_sum_weight[:, :cur_size] = cur_sum_weight[:, :cur_size]
        idx = cur_size

        for metric in metrics:
            if self.enable_lifetime:
                if (
                    self.sum_squared_error.ndim == 0
                    and metric.sum_squared_error.ndim == 1
                ):
                    self.sum_squared_error = metric.sum_squared_error.to(self.device)
                else:
                    self.sum_squared_error += metric.sum_squared_error.to(self.device)
                self.sum_weight += metric.sum_weight.to(self.device)
            cur_size = min(metric.total_updates, metric.max_num_updates)
            self.windowed_sum_squared_error[
                :, idx : idx + cur_size
            ] = metric.windowed_sum_squared_error[:, :cur_size]
            self.windowed_sum_weight[
                :, idx : idx + cur_size
            ] = metric.windowed_sum_weight[:, :cur_size]
            idx += cur_size
            self.total_updates += metric.total_updates

        self.next_inserted = idx
        self.next_inserted %= self.max_num_updates
        return self

    def _window_mean_squared_error_update_input_check(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        sample_weight: Optional[torch.Tensor],
        num_tasks: int = 1,
    ) -> None:
        pass
