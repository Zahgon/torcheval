

from typing import Iterable, Optional, Sequence, TypeVar, Union

import torch
from torcheval.metrics.functional.text.bleu import (
    _bleu_score_compute,
    _bleu_score_update,
)

from torcheval.metrics.metric import Metric

TBLEUScore = TypeVar("TBLEUScore")


class BLEUScore(Metric[torch.Tensor]):

    def __init__(
        self: TBLEUScore,
        *,
        n_gram: int,
        weights: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)

        if n_gram not in [1, 2, 3, 4]:
            raise ValueError(f"n_gram should be 1, 2, 3, or 4, got {n_gram}.")
        if weights is not None and n_gram != len(weights):
            raise ValueError(
                f"the length of weights should equal n_gram, got len(weights)={len(weights)}, n_gram={n_gram}"
            )

        self.weights = weights
        self.n_gram = n_gram
        self._add_state(
            "input_len", torch.tensor(0.0, dtype=torch.float64, device=device)
        )
        self._add_state(
            "target_len", torch.tensor(0.0, dtype=torch.float64, device=device)
        )
        self._add_state(
            "matches_by_order",
            torch.zeros(n_gram, dtype=torch.float64, device=device),
        )
        self._add_state(
            "possible_matches_by_order",
            torch.zeros(n_gram, dtype=torch.float64, device=device),
        )

    @torch.inference_mode()
    def update(
        self: TBLEUScore,
        input: Union[str, Sequence[str]],
        target: Sequence[Union[str, Sequence[str]]],
    ) -> TBLEUScore:
        pass

    @torch.inference_mode()
    def compute(self: TBLEUScore) -> torch.Tensor:
        """
        Returns the running BLEUScore. If no ``update()`` calls are made before
        ``compute()`` is called, return tensor(0.0).
        """
        if torch.sum(self.matches_by_order) == 0:
            return torch.tensor(0.0, dtype=torch.float64, device=self.device)
        return _bleu_score_compute(
            self.input_len,
            self.target_len,
            self.matches_by_order,
            self.possible_matches_by_order,
            self.n_gram,
            self.weights,
        )

    @torch.inference_mode()
    def merge_state(self: TBLEUScore, metrics: Iterable[TBLEUScore]) -> TBLEUScore:
        """
        Merge the metric state with its counterparts from other metric instances.

        Args:
            metrics (Iterable[Metric]): metric instances whose states are to be merged.
        """
        for metric in metrics:
            self.input_len += metric.input_len.to(self.device)
            self.target_len += metric.target_len.to(self.device)
            self.matches_by_order += metric.matches_by_order.to(self.device)
            self.possible_matches_by_order += metric.possible_matches_by_order.to(
                self.device
            )
        return self
