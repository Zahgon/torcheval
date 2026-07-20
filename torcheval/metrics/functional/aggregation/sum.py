
from typing import Union

import torch


@torch.inference_mode()
def sum(
    input: torch.Tensor,
    weight: Union[float, torch.Tensor] = 1.0,
) -> torch.Tensor:
    pass


def _sum_update(
    input: torch.Tensor, weight: Union[float, int, torch.Tensor]
) -> torch.Tensor:
    if (
        isinstance(weight, float)
        or isinstance(weight, int)
        or (isinstance(weight, torch.Tensor) and input.size() == weight.size())
    ):
        return (input * weight).sum()
    else:
        raise ValueError(
            "Weight must be either a float value or an int value or a tensor that matches the input tensor size. "
            f"Got {weight} instead."
        )
