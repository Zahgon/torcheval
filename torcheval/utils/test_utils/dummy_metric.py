

from collections import defaultdict, deque
from typing import Iterable, Optional, TypeVar

import torch

from torcheval.metrics import Metric

TDummySumMetric = TypeVar("TDummySumMetric")


class DummySumMetric(Metric[torch.Tensor]):
    def __init__(
        self: TDummySumMetric, *, device: Optional[torch.device] = None
    ) -> None:
        super().__init__(device=device)
        self._add_state("sum", torch.tensor(0.0, device=self.device))

    @torch.inference_mode()
    def update(self: TDummySumMetric, x: torch.Tensor) -> TDummySumMetric:
        pass

    @torch.inference_mode()
    def compute(self: TDummySumMetric) -> torch.Tensor:
        return self.sum

    @torch.inference_mode()
    def merge_state(
        self: TDummySumMetric, metrics: Iterable[TDummySumMetric]
    ) -> TDummySumMetric:
        for metric in metrics:
            self.sum += metric.sum.to(self.device)
        return self


TDummySumListStateMetric = TypeVar("TDummySumListStateMetric")


class DummySumListStateMetric(Metric[torch.Tensor]):
    def __init__(
        self: TDummySumListStateMetric, *, device: Optional[torch.device] = None
    ) -> None:
        super().__init__(device=device)
        self._add_state("x", [])

    @torch.inference_mode()
    def update(
        self: TDummySumListStateMetric, x: torch.Tensor
    ) -> TDummySumListStateMetric:
        pass

    @torch.inference_mode()
    def compute(self: TDummySumListStateMetric) -> torch.Tensor:
        return sum(tensor.sum() for tensor in self.x)

    @torch.inference_mode()
    def merge_state(
        self: TDummySumListStateMetric, metrics: Iterable[TDummySumListStateMetric]
    ) -> TDummySumListStateMetric:
        for metric in metrics:
            self.x.extend(element.to(self.device) for element in metric.x)
        return self


TDummySumDictStateMetric = TypeVar("TDummySumDictStateMetric")


class DummySumDictStateMetric(Metric[torch.Tensor]):
    def __init__(
        self: TDummySumDictStateMetric, *, device: Optional[torch.device] = None
    ) -> None:
        super().__init__(device=device)
        self._add_state("x", defaultdict(lambda: torch.tensor(0.0, device=self.device)))

    @torch.inference_mode()
    def update(
        self: TDummySumDictStateMetric,
        k: str,
        v: torch.Tensor,
    ) -> TDummySumDictStateMetric:
        pass

    @torch.inference_mode()
    def compute(self: TDummySumDictStateMetric) -> torch.Tensor:
        return self.x

    @torch.inference_mode()
    def merge_state(
        self: TDummySumDictStateMetric, metrics: Iterable[TDummySumDictStateMetric]
    ) -> TDummySumDictStateMetric:
        for metric in metrics:
            for k in metric.keys():
                self.x[k] += metric.x[k].to(self.device)

        return self


TDummySumDequeStateMetric = TypeVar("TDummySumDequeStateMetric")


class DummySumDequeStateMetric(Metric[torch.Tensor]):
    def __init__(
        self: TDummySumDequeStateMetric, *, device: Optional[torch.device] = None
    ) -> None:
        super().__init__(device=device)
        self._add_state("x", deque(maxlen=10))

    @torch.inference_mode()
    def update(
        self: TDummySumDequeStateMetric, x: torch.Tensor
    ) -> TDummySumDequeStateMetric:
        pass

    @torch.inference_mode()
    def compute(self: TDummySumDequeStateMetric) -> torch.Tensor:
        return sum(tensor.sum() for tensor in self.x)

    @torch.inference_mode()
    def merge_state(
        self: TDummySumDequeStateMetric, metrics: Iterable[TDummySumDequeStateMetric]
    ) -> TDummySumDequeStateMetric:
        for metric in metrics:
            self.x.extend(element.to(self.device) for element in metric.x)
        return self
