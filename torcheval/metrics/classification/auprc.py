

from typing import Iterable, Optional, TypeVar

import torch

from torcheval.metrics.functional.classification.auprc import (
    _binary_auprc_compute,
    _binary_auprc_update_input_check,
    _multiclass_auprc_compute,
    _multiclass_auprc_param_check,
    _multiclass_auprc_update_input_check,
    _multilabel_auprc_compute,
    _multilabel_auprc_param_check,
    _multilabel_auprc_update_input_check,
)
from torcheval.metrics.metric import Metric


TBinaryAUPRC = TypeVar("TBinaryAUPRC", bound=Metric[torch.Tensor])
TMulticlassAUPRC = TypeVar("TMulticlassAUPRC", bound=Metric[torch.Tensor])
TMultilabelAUPRC = TypeVar("TMultilabelAUPRC", bound=Metric[torch.Tensor])


class BinaryAUPRC(Metric[torch.Tensor]):

    def __init__(
        self: TBinaryAUPRC,
        *,
        num_tasks: int = 1,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        if num_tasks < 1:
            raise ValueError(
                "`num_tasks` must be an integer greater than or equal to 1"
            )
        self.num_tasks = num_tasks

        self._add_state("inputs", [])
        self._add_state("targets", [])

    @torch.inference_mode()
    def update(
        self: TBinaryAUPRC,
        input: torch.Tensor,
        target: torch.Tensor,
    ) -> TBinaryAUPRC:
        pass

    @torch.inference_mode()
    def compute(
        self: TBinaryAUPRC,
    ) -> torch.Tensor:
        return _binary_auprc_compute(
            torch.cat(self.inputs, -1),
            torch.cat(self.targets, -1),
            self.num_tasks,
        )

    @torch.inference_mode()
    def merge_state(
        self: TBinaryAUPRC, metrics: Iterable[TBinaryAUPRC]
    ) -> TBinaryAUPRC:
        for metric in metrics:
            if metric.inputs:
                metric_inputs = torch.cat(metric.inputs, -1).to(self.device)
                metric_targets = torch.cat(metric.targets, -1).to(self.device)
                self.inputs.append(metric_inputs)
                self.targets.append(metric_targets)
        return self

    @torch.inference_mode()
    def _prepare_for_merge_state(self: TBinaryAUPRC) -> None:
        if self.inputs and self.targets:
            self.inputs = [torch.cat(self.inputs, -1)]
            self.targets = [torch.cat(self.targets, -1)]


class MulticlassAUPRC(Metric[torch.Tensor]):

    def __init__(
        self: TMulticlassAUPRC,
        *,
        num_classes: int,
        average: Optional[str] = "macro",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        _multiclass_auprc_param_check(num_classes, average)
        self.num_classes = num_classes
        self.average = average
        self._add_state("inputs", [])
        self._add_state("targets", [])

    @torch.inference_mode()
    def update(
        self: TMulticlassAUPRC,
        input: torch.Tensor,
        target: torch.Tensor,
    ) -> TMulticlassAUPRC:
        pass

    @torch.inference_mode()
    def compute(
        self: TMulticlassAUPRC,
    ) -> torch.Tensor:
        return _multiclass_auprc_compute(
            torch.cat(self.inputs),
            torch.cat(self.targets),
            self.average,
        )

    @torch.inference_mode()
    def merge_state(
        self: TMulticlassAUPRC, metrics: Iterable[TMulticlassAUPRC]
    ) -> TMulticlassAUPRC:
        for metric in metrics:
            if metric.inputs:
                metric_inputs = torch.cat(metric.inputs).to(self.device)
                metric_targets = torch.cat(metric.targets).to(self.device)
                self.inputs.append(metric_inputs)
                self.targets.append(metric_targets)
        return self

    @torch.inference_mode()
    def _prepare_for_merge_state(self: TMulticlassAUPRC) -> None:
        if self.inputs and self.targets:
            self.inputs = [torch.cat(self.inputs)]
            self.targets = [torch.cat(self.targets)]


class MultilabelAUPRC(Metric[torch.Tensor]):

    def __init__(
        self: TMultilabelAUPRC,
        *,
        num_labels: int,
        average: Optional[str] = "macro",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        _multilabel_auprc_param_check(num_labels, average)
        self.num_labels = num_labels
        self.average = average
        self._add_state("inputs", [])
        self._add_state("targets", [])

    @torch.inference_mode()
    def update(
        self: TMultilabelAUPRC,
        input: torch.Tensor,
        target: torch.Tensor,
    ) -> TMultilabelAUPRC:
        pass

    @torch.inference_mode()
    def compute(
        self: TMultilabelAUPRC,
    ) -> torch.Tensor:
        return _multilabel_auprc_compute(
            torch.cat(self.inputs),
            torch.cat(self.targets),
            self.num_labels,
            self.average,
        )

    @torch.inference_mode()
    def merge_state(
        self: TMultilabelAUPRC, metrics: Iterable[TMultilabelAUPRC]
    ) -> TMultilabelAUPRC:
        for metric in metrics:
            if metric.inputs:
                metric_inputs = torch.cat(metric.inputs).to(self.device)
                metric_targets = torch.cat(metric.targets).to(self.device)
                self.inputs.append(metric_inputs)
                self.targets.append(metric_targets)
        return self

    @torch.inference_mode()
    def _prepare_for_merge_state(self: TMultilabelAUPRC) -> None:
        if self.inputs and self.targets:
            self.inputs = [torch.cat(self.inputs)]
            self.targets = [torch.cat(self.targets)]
