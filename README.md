# GeoFormerX

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![Model Card](https://img.shields.io/badge/model-card-informational)](MODEL_CARD.md) [![Citation](https://img.shields.io/badge/citation-CFF-lightgrey)](CITATION.cff)

Official PyTorch implementation of **GeoFormerX: Parameter-Efficient Multimodal SAM Adaptation for Multiclass Pavement Mapping** (November 17, 2026 revision).

GeoFormerX maps paired grayscale intensity (`I`) and range-coded (`Q`) pavement images into eight classes. The range-coded raster contains digital numbers; the model does not estimate physical depths, dimensions, or volumes.

[Visual Overview](#visual-overview) · [Results](#results) · [Expert Comparison](#expert-comparison) · [Installation](#installation) · [Paper Tables](docs/PAPER_RESULTS_2026_11.md)

## Highlights

- **Parameter-efficient adaptation:** GeoFormerX trains 5.39M of its 92.07M parameters while retaining the frozen SAM ViT-B backbone.
- **Paired input and complete-image output:** gated fusion and a local refiner use paired inputs; overlapping tile predictions form one eight-class map.
- **Class-wise evaluation:** the paper reports results for seven methods on the same 1,000 test images, with paired class-wise confidence intervals.

## Visual Overview

**Fig. 1. GeoFormerX processing pipeline.** Panels (a)–(d) show the paired intensity and range rasters, their tiles, and the full-tile prompt. Panel (e) shows G8 fusion, S0 adaptation, D0 decoding, and paired-input refinement. Panel (f) shows horizontal-flip averaging, fixed class offsets, and Hann-weighted reconstruction.

<div align="center">
  <a href="assets/figures/fig1_overall_architecture.png"><img src="assets/figures/fig1_overall_architecture.png" alt="Figure 1. The GeoFormerX pipeline, from paired raster tiles through G8, S0, D0, and full-image reconstruction." width="100%"></a>
</div>

**Fig. 2. Core modules.** G8 combines a tile coefficient with a spatial mask to control how much of `Q` enters the model. The schematic draws the global branch; the model also uses spatial modulation. S0 inserts a `768 → 42 → 42 → 768` residual path in each of the 12 ViT-B MLP blocks.

<div align="center">
  <a href="assets/figures/fig2_g8_s0_modules.png"><img src="assets/figures/fig2_g8_s0_modules.png" alt="Figure 2. The G8 global contribution branch and the S0 static residual adapter." width="90%"></a>
</div>

## Data and Evaluation Design

**Fig. 3. PaIR-Pave10K partition and evaluation workflow.** Panel (a) shows the 7,000 training, 1,000 source-validation, 1,000 reserved, and 1,000 test images. Panel (b) shows which subsets are used for model training, checkpoint selection, and final evaluation.

<div align="center">
  <a href="assets/figures/fig3_data_partition.png"><img src="assets/figures/fig3_data_partition.png" alt="Figure 3. The 7,000 training, 1,000 source-validation, 1,000 reserved, and 1,000 test images and their roles." width="100%"></a>
</div>

## Architecture Comparisons

**Fig. 4. Three-seed source-validation comparisons.** Panels (a)–(c) vary the G8/G4 descriptor, the D0/D1 decoder, and the S0/M0 adapter, respectively. Lines connect the same training seed. Scores are pooled foreground macro Dice over 1,000 complete source-validation images.

<div align="center">
  <a href="assets/figures/fig4_architecture_screening.png"><img src="assets/figures/fig4_architecture_screening.png" alt="Figure 4. Three paired seed comparisons for the gate descriptor, decoder, and adapter." width="100%"></a>
</div>

## Results

All seven methods use fixed seed-2028 checkpoints on the same 1,000 PaIR-Pave10K test images. Foreground macro Dice averages seven Dice scores computed from pooled pixel counts.

| Method | Input | FG macro Dice | Boundary-F1 | Seam Dice |
| --- | --- | ---: | ---: | ---: |
| GeoFormerX | I + Q | 0.7605 | 0.7154 | 0.7659 |
| Intensity-only FrozenSAM | I | 0.6920 | 0.6273 | 0.6927 |
| SegFormer-B2 | I | 0.7104 | 0.6403 | 0.7354 |
| CMX | I + Q | 0.7763 | 0.7181 | 0.7743 |
| DFormer-B | I + Q | 0.7319 | 0.6581 | 0.7391 |
| CWSAM | I | 0.7028 | 0.6319 | 0.7232 |
| Matched SAM–LoRA | I + Q | 0.7583 | 0.7209 | 0.7609 |

GeoFormerX achieved **0.7633 ± 0.0053** foreground macro Dice across seeds 2026–2028 (mean ± sample SD). The improvement over intensity-only FrozenSAM and SegFormer-B2 was concentrated in Crack: GeoFormerX-minus-baseline Dice was **+0.4286 [0.4082, 0.4483]** and **+0.2806 [0.2636, 0.2977]**, respectively (pointwise 95% paired bootstrap CIs). The macro Dice interval for the comparison with CMX spans zero. Pothole Dice was 0.4686 [0.1294, 0.8061], with only 19 positive images.

In the matched three-seed input study, simple fusion with zero direct `Q` in the refiner (`V1`) had the highest mean foreground macro Dice (0.7651). The full model (`V4`) had the highest mean Crack Dice (0.5375). The CE–Dice objective had higher mean macro Dice than the full objective (0.7682 vs. 0.7633); the full objective had higher mean Boundary-F1 (0.7220 vs. 0.7151).

**Fig. 5. Qualitative comparison on test image DL2D00006080.** Panels (a)–(c) show the intensity raster, range-coded raster, and dataset labels. Panels (d)–(i) show GeoFormerX, intensity-only FrozenSAM, CMX, DFormer-B, CWSAM, and matched SAM–LoRA. All masks use the same image coordinates and class palette.

<div align="center">
  <a href="assets/figures/fig5_test_qualitative.png"><img src="assets/figures/fig5_test_qualitative.png" alt="Figure 5. Paired input, reference labels, and six model predictions for the same test image." width="100%"></a>
</div>

## Expert Comparison

**Fig. 6. Expert and model delineations.** The rows show intensity, the original dataset label, three expert annotations, and GeoFormerX for three selected examples. Across the 13-image expert comparison, the paper reports model–expert foreground macro Dice between 0.5157 and 0.5465.

<div align="center">
  <a href="assets/figures/fig6_expert_comparison.png"><img src="assets/figures/fig6_expert_comparison.png" alt="Figure 6. Three pavement images with dataset labels, three expert annotations, and GeoFormerX predictions." width="86%"></a>
</div>

## Efficiency

Deployment profiling reported **59.7 ± 3.5 ms/image** for GeoFormerX across five warmed FP32 passes on one RTX 4090 D, with 522.6 MiB peak allocated CUDA memory. The complete inference state occupied 351.4 MiB; the additional task state occupied 20.7 MiB when loaded with the shared SAM checkpoint. See [the paper tables](docs/PAPER_RESULTS_2026_11.md) for class scores, confidence intervals, ablations, expert agreement, and model resource measurements.

## Release Contents

| Location | Contents |
| --- | --- |
| [`assets/`](assets/README.md) | Paper Figures 1–6 and their source index |
| [`configs/`](configs/) | Canonical GeoFormerX settings |
| [`docs/`](docs/) | Paper tables, data layout, and training and evaluation protocols |
| [`examples/`](examples/) | Synthetic data for the smoke test |
| [`scripts/`](scripts/) | Demo, SAM checkpoint helper, and paired statistics |
| [`train.py`](train.py) · [`evaluate.py`](evaluate.py) | Training and evaluation entry points |

## Installation

```bash
git clone https://github.com/sisisichen/GeoFormer.git
cd GeoFormer
python -m venv .venv
```

Activate the environment (`.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash). For training and evaluation, install PyTorch and torchvision for your CPU or CUDA platform, then run `python -m pip install -r requirements.txt`.

## Quick Smoke Test

```bash
python -m pip install numpy pillow
python scripts/demo.py
```

The smoke test uses synthetic images and writes its outputs to `runs/demo/`.

## Data and training

PaIR-Pave10K has 7,000 training, 1,000 source-validation, 1,000 reserved adaptation, and 1,000 test images. Architecture and checkpoint selection use only training and source validation. See the [input layout and label palette](docs/DATA_FORMAT.md). Access to the benchmark data is subject to its data-use conditions; contact the paper's corresponding author for access. This repository does not contain the benchmark dataset, trained task checkpoints, or archived per-image counts.

```bash
python scripts/download_sam_checkpoint.py --model_type vit_b --out_dir checkpoints/sam
python train.py --data_path data/pavement_rgbd --checkpoint checkpoints/sam --work_dir runs/geoformerx_seed2028 --seed 2028
```

Use `--source_val_ids path/to/source_val.txt` if `val/image` contains both validation subsets; otherwise prepare `val/image` with only `source_val`. The wrapper writes `model_final.pth` and `training_manifest.json` under the run directory. Run `python train.py --dry_run` to inspect the resolved command. For the paper's auxiliary-input study use `--pathway V0` through `--pathway V4` with the full objective. For the separate loss comparison use `--objective ce_dice` with `V4`. Use a separate directory per variant and seed. The [training protocol](docs/TRAINING_PROTOCOL.md) specifies the loss, sampling, schedule, and checkpoint selection.

## Evaluation and paired statistics

```bash
python evaluate.py --data_path data/pavement_rgbd --checkpoint checkpoints/sam --ckpt runs/geoformerx_seed2028/model_final.pth --split test --out_dir runs/geoformerx_seed2028/eval_test
```

Use the audited test membership and, when available, pass its ordered list with `--split-file path/to/test.txt`. The paper evaluator uses three `256 × 256` tiles at stride 128, a fixed full-tile box, horizontal-flip logit averaging, and fixed offsets of 0.02 (Crack), 0.01 (Road Marking), and 0.02 (Expansion Joint). It then applies Hann-weighted logit reconstruction and argmax. Use `--pathway` to match an ablation checkpoint. See the [evaluation protocol](docs/EVALUATION_PROTOCOL.md) for settings and outputs.

Evaluation writes semantic maps, per-image confusion counts for paired analysis, and downstream research fields (class pixel count, presence, and relative pixel coverage) in `condition_records.json` and `condition_records.csv`. Relative coverage is a dimensionless image measure.

```bash
python scripts/paper_statistics.py --bundle /path/to/paired_counts.npz --out-dir runs/paper_stats
```

The statistics script also accepts separate per-model count files. It draws 10,000 paired complete-image bootstrap samples and recalculates Dice from pooled counts. Class intervals are pointwise. The six benchmark tests use 10,000 paired within-image permutations and a joint Holm adjustment. The matched auxiliary-input study uses a separate three-contrast family.

This release implements the GeoFormerX path and paired analysis. Baseline scores come from each comparator's archived predictions under the protocol specified in the [revised paper tables](docs/PAPER_RESULTS_2026_11.md). Results measure agreement within the fixed survey dataset; independent cross-device or cross-region generalization has not been established.

## Citation and historical supplement

See [CITATION.cff](CITATION.cff) for the manuscript citation and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the vendored SAM code. The [August supplemental material](docs/supplemental) and its [archived release](https://github.com/sisisichen/GeoFormer/releases/tag/jcice-supplement-v1.0) describe the earlier revision.
