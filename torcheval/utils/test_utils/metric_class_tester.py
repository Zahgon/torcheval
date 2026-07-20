
import os
import pickle
import unittest
import uuid
from copy import deepcopy
from dataclasses import dataclass
from socket import socket
from typing import Any, Dict, List, Optional, Sequence, Set

import torch
import torch.distributed.launcher as pet

from torcheval.metrics import Metric
from torcheval.metrics.toolkit import clone_metric, sync_and_compute
from torchtnt.utils import copy_data_to_device, init_from_env
from typing_extensions import Literal

BATCH_SIZE = 16
NUM_TOTAL_UPDATES = 8
NUM_PROCESSES = 4


@dataclass
class _MetricClassTestCaseSpecs:
    metric: Metric
    state_names: Set[str]
    update_kwargs: Dict[str, Any]
    compute_result: Any
    merge_and_compute_result: Any
    num_total_updates: int = NUM_TOTAL_UPDATES
    num_processes: int = NUM_PROCESSES
    atol: float = 1e-8
    rtol: float = 1e-5
    device: Literal["cuda", "cpu"] = "cpu"


class MetricClassTester(unittest.TestCase):
    def setUp(self) -> None:
        pass

    def run_class_implementation_tests(
        self,
        metric: Metric,
        state_names: Set[str],
        update_kwargs: Dict[str, Any],
        compute_result: Any,
        merge_and_compute_result: Any = None,
        num_total_updates: int = NUM_TOTAL_UPDATES,
        num_processes: int = NUM_PROCESSES,
        test_merge_with_one_update: bool = True,
        atol: float = 1e-8,
        rtol: float = 1e-5,
        test_devices: Optional[List[str]] = None,
    ) -> None:
        pass

    def _test_metric_pickable_hashable(self, metric: Metric) -> None:
        pass

    def _test_state_dict_load_state_dict(self, metric: Metric) -> None:
        pass

    def _test_init(self) -> None:
        pass

    def _test_update_and_compute(self) -> None:
        pass

    def _test_merge_state(self, test_merge_with_one_update: bool) -> None:
        pass

    def _get_free_port(self) -> None:
        pass

    def _test_sync_and_compute(self) -> None:
        pass

    @staticmethod
    def _test_per_process_sync_and_compute(
        test_spec: _MetricClassTestCaseSpecs,
    ) -> None:
        pass

    def assert_state_unchanged(
        self, state_names: Set[str], metric1: Metric, metric2: Metric
    ) -> None:
        pass


def assert_result_close(
    result: Any,
    expected_result: Any,
    atol: float = 1e-8,
    rtol: float = 1e-5,
) -> None:
    pass
