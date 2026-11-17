import shlex
import sys
from pathlib import Path

import pytest
import torch

import train
from data.dataset import PavementMultiClassTileDB
from geoformerx_recipe import apply_training_objective, base_stage_args
from model.geoformerx import Fusion2D3D


def test_matched_fusion_switches_bypass_gates_and_intensity_only_does_not_read_range():
    torch.manual_seed(8)
    fusion = Fusion2D3D(mode="hybrid").eval()
    intensity = torch.linspace(0.0, 1.0, 16).reshape(1, 1, 4, 4)
    q = torch.linspace(1.0, 0.0, 16).reshape_as(intensity)
    rgb = intensity.repeat(1, 3, 1, 1)
    image = torch.cat((intensity, q), dim=1)
    encoder_only, alpha_v0 = fusion(torch.cat((intensity, torch.full_like(q, float("nan"))), dim=1), "V0")
    torch.testing.assert_close(encoder_only, rgb)
    assert not torch.any(alpha_v0)
    for variant in ("V1", "V3"):
        actual, alpha = fusion(image, variant)
        torch.testing.assert_close(actual, rgb + fusion.depth_proj(q))
        assert torch.all(alpha == 1)
    actual_v2, scale_v2 = fusion(image, "V2")
    actual_v4, scale_v4 = fusion(image)
    torch.testing.assert_close(actual_v2, actual_v4)
    torch.testing.assert_close(scale_v2, scale_v4)
    assert torch.all((scale_v4 > 0) & (scale_v4 < 1))


def test_ce_dice_command_preserves_sampling_weights_and_removes_auxiliaries():
    full = base_stage_args("data", "checkpoints", "runs")
    primary = apply_training_objective(full, "ce_dice")
    diffs = {key: new for key, old, new in zip(full, full[1:], primary[1:]) if old != new}
    assert diffs == {
        "--crack_ft_lambda": "0",
        "--crack_bnd_lambda": "0",
        "--crack_cldice_lambda": "0",
        "--line_group_ce_lambda": "0",
        "--surface_group_ce_lambda": "0",
        "--aux_ft_map": "",
        "--aux_bnd_map": "",
        "--aux_cldice_map": "",
    }


@pytest.mark.parametrize(("ablation", "adapter", "coefficient"), [
    ("moe_adapter", "M0", "0.01"),
    ("full", "S0", "0.0"),
])
def test_dry_run_activates_routing_regularizers_only_for_m0(
    ablation, adapter, coefficient, monkeypatch, capsys,
):
    monkeypatch.setattr(sys, "argv", ["train.py", "--ablation", ablation, "--dry_run"])
    train.main()
    lines = capsys.readouterr().out.splitlines()
    command = shlex.split(next(line for line in lines if "_train_stage.py" in line))
    for flag, value in {
        "--adapter_variant": adapter,
        "--moe_lb_coef": coefficient,
        "--moe_ent_coef": coefficient,
    }.items():
        assert command.count(flag) == 1
        assert command[command.index(flag) + 1] == value
    if adapter == "M0":
        assert command[command.index("--moe_warmup_epochs") + 1] == "5"
    else:
        assert "--moe_warmup_epochs" not in command


def test_source_val_dataset_excludes_other_images_and_validates_membership():
    root = Path(__file__).resolve().parents[1] / "examples" / "pavement_rgbd_small"
    dataset = PavementMultiClassTileDB(str(root), split="val", train=False, image_ids=["DL20002"])
    assert len(dataset) == 1  # The bundled fixture fits within a single tile.
    assert {sample[0] for sample in dataset.samples} == {"DL20002.png"}
    with pytest.raises(ValueError, match="missing"):
        PavementMultiClassTileDB(str(root), split="val", train=False, image_ids=["not_present"])
