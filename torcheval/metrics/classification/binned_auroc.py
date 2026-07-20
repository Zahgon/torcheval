

from typing import Iterable, List, Optional, Tuple, TypeVar, Union

import torch

from torcheval.metrics.functional.classification.binned_auroc import (
    _binary_binned_auroc_compute,
    _binary_binned_auroc_param_check,
    _binary_binned_auroc_update_input_check,
    _multiclass_binned_auroc_compute,
    _multiclass_binned_auroc_param_check,
    _multiclass_binned_auroc_update_input_check,
    DEFAULT_NUM_THRESHOLD,
)
from torcheval.metrics.functional.classification.binned_precision_recall_curve import (
    _create_threshold_tensor,
)
from torcheval.metrics.metric import Metric

TBinaryBinnedAUROC = TypeVar("TBinaryBinnedAUROC")
TMulticlasslBinnedAUROC = TypeVar("TMulticlasslBinnedAUROC")


class BinaryBinnedAUROC(Metric[Tuple[torch.Tensor, torch.Tensor]]):

    def __init__(
        self: TBinaryBinnedAUROC,
        *,
        num_tasks: int = 1,
        threshold: Union[int, List[float], torch.Tensor] = DEFAULT_NUM_THRESHOLD,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        threshold = _create_threshold_tensor(
            threshold,
            self.device,
        )
        _binary_binned_auroc_param_check(num_tasks, threshold)
        self.num_tasks = num_tasks
        self.threshold = threshold
        self._add_state("inputs", [])
        self._add_state("targets", [])

    @torch.inference_mode()
    def update(
        self: TBinaryBinnedAUROC,
        input: torch.Tensor,
        target: torch.Tensor,
    ) -> TBinaryBinnedAUROC:
        pass

    @torch.inference_mode()
    def compute(
        self: TBinaryBinnedAUROC,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return Binned_AUROC.  If no ``update()`` calls are made before
        ``compute()`` is called, return an empty tensor.

        Returns:
            Tuple:
                - Binned_AUROC (Tensor): The return value of Binned_AUROC for each task (num_tasks,).
                - threshold (Tensor): Tensor of threshold. Its shape is (n_thresholds, ).
        """
        return _binary_binned_auroc_compute(
            torch.cat(self.inputs, -1), torch.cat(self.targets, -1), self.threshold
        )

    @torch.inference_mode()
    def merge_state(
        self: TBinaryBinnedAUROC, metrics: Iterable[TBinaryBinnedAUROC]
    ) -> TBinaryBinnedAUROC:
        for metric in metrics:
            if metric.inputs:
                metric_inputs = torch.cat(metric.inputs, -1).to(self.device)
                metric_targets = torch.cat(metric.targets, -1).to(self.device)
                self.inputs.append(metric_inputs)
                self.targets.append(metric_targets)
        return self

    @torch.inference_mode()
    def _prepare_for_merge_state(self: TBinaryBinnedAUROC) -> None:
        if self.inputs and self.targets:
            self.inputs = [torch.cat(self.inputs, -1)]
            self.targets = [torch.cat(self.targets, -1)]


class MulticlassBinnedAUROC(Metric[Tuple[torch.Tensor, torch.Tensor]]):

    def __init__(
        self: TMulticlasslBinnedAUROC,
        *,
        num_classes: int,
        threshold: Union[int, List[float], torch.Tensor] = 200,
        average: Optional[str] = "macro",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(device=device)
        threshold = _create_threshold_tensor(
            threshold,
            self.device,
        )
        _multiclass_binned_auroc_param_check(num_classes, threshold, average)
        self.num_classes = num_classes
        self.threshold = threshold
        self.average = average
        self._add_state("inputs", [])
        self._add_state("targets", [])

    @torch.inference_mode()
    def update(
        self: TMulticlasslBinnedAUROC,
        input: torch.Tensor,
        target: torch.Tensor,
    ) -> TMulticlasslBinnedAUROC:
        pass

    @torch.inference_mode()
    def compute(
        self: TMulticlasslBinnedAUROC,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _multiclass_binned_auroc_compute(
            torch.cat(self.inputs),
            torch.cat(self.targets),
            self.num_classes,
            self.threshold,
            self.average,
        )

    @torch.inference_mode()
    def merge_state(
        self: TMulticlasslBinnedAUROC, metrics: Iterable[TMulticlasslBinnedAUROC]
    ) -> TMulticlasslBinnedAUROC:
        for metric in metrics:
            if metric.inputs:
                metric_inputs = torch.cat(metric.inputs).to(self.device)
                metric_targets = torch.cat(metric.targets).to(self.device)
                self.inputs.append(metric_inputs)
                self.targets.append(metric_targets)
        return self

    @torch.inference_mode()
    def _prepare_for_merge_state(self: TMulticlasslBinnedAUROC) -> None:
        if self.inputs and self.targets:
            self.inputs = [torch.cat(self.inputs)]
            self.targets = [torch.cat(self.targets)]
