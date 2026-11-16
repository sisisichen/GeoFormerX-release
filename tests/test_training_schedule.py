from __future__ import annotations

import pytest

from geoformerx_recipe import base_stage_args
from utils.train_runtime import compute_update_lrs


def test_public_training_uses_update_schedule_and_separate_data_rng() -> None:
    args = base_stage_args("dataset", "sam", "out", seed=2027)

    assert args[args.index("--lr_schedule_unit") + 1] == "update"
    assert args[args.index("--data_seed") + 1] == "2027"
    assert args[args.index("--paper_runtime") + 1] == "1"


def test_paper_schedule_uses_per_group_floors_and_committed_update_boundaries() -> None:
    def learning_rates(completed_updates: int) -> list[float]:
        return compute_update_lrs(
            [3e-4, 7.5e-5], completed_updates, 37_500, "flatcosine",
            warmup_updates=750, hold_updates=24_000, min_lr=1e-5,
        )

    assert learning_rates(0) == pytest.approx([1e-5, 2.5e-6])
    assert learning_rates(374) == pytest.approx([1.5e-4, 3.75e-5])
    assert learning_rates(749) == pytest.approx([3e-4, 7.5e-5])
    assert learning_rates(750) == pytest.approx([3e-4, 7.5e-5])
    assert learning_rates(24_749) == learning_rates(24_750)
    assert learning_rates(24_751)[0] < learning_rates(24_750)[0]
    assert learning_rates(31_124) == pytest.approx([1.55017865e-4, 3.87544663e-5])
    assert learning_rates(37_499) == pytest.approx([1e-5, 2.5e-6])
    assert learning_rates(37_500) == learning_rates(37_499)
