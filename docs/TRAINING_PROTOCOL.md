# GeoFormerX Canonical Training Protocol

This document records the `GeoFormerX-G8-D0-S0` recipe and the matched
ablation controls for the 2026-11-17 manuscript. The public entry point uses
[`geoformerx_recipe.py`](../geoformerx_recipe.py), with the same values recorded
in [`configs/GeoFormerX_G8_D0_S0.yaml`](../configs/GeoFormerX_G8_D0_S0.yaml).

## Data-use boundary

<div align="center">
<table align="center">
  <thead>
    <tr><th align="center">Subset</th><th align="center">Images</th><th align="center">Permitted use</th></tr>
  </thead>
  <tbody>
    <tr><td align="center"><code>train</code></td><td align="center">7,000</td><td align="center">Architecture screening and model fitting</td></tr>
    <tr><td align="center"><code>source_val</code></td><td align="center">1,000</td><td align="center">Architecture and checkpoint selection</td></tr>
    <tr><td align="center"><code>adaptation_pool</code></td><td align="center">1,000</td><td align="center">Reserved; not used in the reported study</td></tr>
    <tr><td align="center"><code>test</code></td><td align="center">1,000</td><td align="center">Final fixed-checkpoint comparison only</td></tr>
  </tbody>
</table>
</div>

The original 2,000-image validation split was divided into the two fixed
subsets using seed 2026. Use the audited membership list rather than
generating a new split. If the physical `val/image` folder contains both sets,
pass `--source_val_ids path/to/source_val.txt` to select the source-validation
files in the listed order. An earlier manuscript reported results on an
official test split; this is a fixed-checkpoint comparison.

## Canonical optimization settings

<div align="center">
<table align="center">
  <thead>
    <tr><th align="center">Item</th><th align="center">Canonical setting</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">Optimizer</td><td align="center">AdamW; weight decay 0.01</td></tr>
    <tr><td align="center">Learning rates</td><td align="center">New modules 3e-4; SAM mask decoder 7.5e-5</td></tr>
    <tr><td align="center">Schedule</td><td align="center">750 warm-up updates, 24,000 hold updates, then cosine decay; 50 epochs with 750 updates each</td></tr>
    <tr><td align="center">Minimum learning rates</td><td align="center">New modules 1e-5; decoder 2.5e-6</td></tr>
    <tr><td align="center">Batch</td><td align="center">28 tiles/step; accumulation 1</td></tr>
    <tr><td align="center">Precision</td><td align="center">FP32; no AMP</td></tr>
    <tr><td align="center">Gradient control</td><td align="center">Global norm clipping at 1.0</td></tr>
    <tr><td align="center">EMA</td><td align="center">Decay 0.995 from epoch 0</td></tr>
    <tr><td align="center">Selection</td><td align="center">Highest pooled foreground macro Dice over 3,000 fixed source-validation tiles, single orientation, no class offsets; earliest exact tie</td></tr>
  </tbody>
</table>
</div>

Training draws 21,000 tiles per epoch with replacement. It uses rare-presence and small-crack
boosts, and a class-aware centered-crop probability of 0.65. No stochastic
flip, rotation, or color-jitter augmentation is applied. Tile-coordinate jitter
is a crop-location control and is not an image reflection or photometric
augmentation.

## Active loss definition

The model predicts seven foreground logits. A deterministic zero-valued
background channel is prepended before the eight-class loss is evaluated.

<div align="center">
<table align="center">
  <thead>
    <tr><th align="center">Term</th><th align="center">Canonical definition</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">Eight-class CE</td><td align="center">Weight 1.0; batch-wise inverse-frequency weights clamped to 0.2-10.0; background scale 0.55; OHEM fraction 0.0625</td></tr>
    <tr><td align="center">Foreground soft Dice</td><td align="center">Weight 1.0; present-only; class weights 1:1.8, 2:1.5, 3:1.0, 4:1.1, 5:1.2, 6:1.3, 7:0.8</td></tr>
    <tr><td align="center">Crack-sensitive</td><td align="center">Focal-Tversky 0.12; boundary Dice 0.06; clDice 0.012</td></tr>
    <tr><td align="center">Other rare classes</td><td align="center">Focal-Tversky: Pothole 0.06, Patch 0.03, Road Marking 0.03, Expansion Joint 0.04; boundary Dice 0.02 each; clDice 0.008 each for Road Marking and Expansion Joint</td></tr>
    <tr><td align="center">Line-group CE</td><td align="center">Three-class CE among Crack (1), Road Marking (5), and Expansion Joint (6), restricted to pixels with one of those labels; weight 0.10</td></tr>
    <tr><td align="center">Surface-group CE</td><td align="center">Two-class CE between Pothole (2) and Patch (4), restricted to pixels with one of those labels; weight 0.05</td></tr>
  </tbody>
</table>
</div>

For a group with ordered class IDs \(C=(c_0,\ldots,c_{m-1})\), the implementation
selects the matching channels directly from the eight-class semantic logits and
remaps ground-truth class \(c_j\) to local target \(j\). It computes ordinary
unweighted cross-entropy only on subset-valid pixels:

\[
\mathcal{L}_{\mathrm{group}} =
\frac{1}{|\Omega_C|}\sum_{x\in\Omega_C}
-\log\frac{\exp z_{c_{j(x)}}(x)}{\sum_{c\in C}\exp z_c(x)}.
\]

Background, out-of-subset classes, and `ignore_index=255` do not contribute.
There is no independent group head, probability aggregation, OHEM, dynamic
class weighting, or background scaling in either group term. If a batch has no
subset-valid pixel, the implementation returns a differentiable zero.

The exact code is in
[`grouped_subset_ce_loss`](../utils/multiclass_loss.py) and the two terms are
added directly to the total loss with `--line_group_ce_lambda 0.10` and
`--surface_group_ce_lambda 0.05`.

Cross-entropy, foreground Dice, and both group terms use valid labels. The
focal-Tversky, boundary, and clDice auxiliary terms operate on full
probability maps with pixels labeled 255 set to zero in binary class targets.

## Matched ablations

| `train.py --pathway` | SAM encoder input | Direct refiner Q |
| --- | --- | --- |
| `V0` | Replicated intensity only | Zero |
| `V1` | Intensity + learned projection of Q | Zero |
| `V2` | G8 gated fusion | Zero |
| `V3` | Intensity + learned projection of Q | Paired Q |
| `V4` (default) | G8 gated fusion | Paired Q |

All five retain the same constructor, parameter shapes, D0 decoder, S0
adapters, and refiner. V1 and V2 still carry Q information through their
logits. Use `--pathway V0` for Table 4's intensity-only control; the historical
`--ablation no_range` also disables the refiner and is a different experiment.

For Table 6 use `--objective ce_dice` with the default V4. It retains the
weighted CE with OHEM and the original foreground soft Dice, while disabling
focal-Tversky, boundary Dice, clDice, and both group CE terms. Use the same
initialization seed and training data for the full-objective comparison.

### G8–D0–M0 training (Figure 4)

Use `--ablation moe_adapter` for the G8–D0–M0 run. It sets
`--moe_ent_coef 0.01` and `--moe_lb_coef 0.01` with a five-epoch ramp.

```bash
python train.py --data_path data/pavement_rgbd --checkpoint checkpoints/sam --source_val_ids path/to/source_val.txt --ablation moe_adapter --seed 2028 --work_dir runs/geoformerx_m0_seed2028
```

Use the same audited source-validation list and a separate run directory for
each seed (2026, 2027, and 2028). Add `--dry_run` to inspect the resolved
training command. Figure 4 reports complete-image source-validation scores
after selecting the EMA checkpoint on the 3,000 fixed source-validation tiles.

## Formal seeds

<div align="center">
<table align="center">
  <thead>
    <tr><th align="center">Seed</th><th align="center">Best epoch</th><th align="center">Source-val FG mDice</th><th align="center">Test FG mDice</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">2026</td><td align="center">48</td><td align="center">0.7565</td><td align="center">0.7693</td></tr>
    <tr><td align="center">2027</td><td align="center">25</td><td align="center">0.7547</td><td align="center">0.7599</td></tr>
    <tr><td align="center">2028</td><td align="center">26</td><td align="center">0.7562</td><td align="center">0.7605</td></tr>
    <tr><td align="center">Mean +/- SD</td><td align="center">-</td><td align="center">0.7558 +/- 0.0010</td><td align="center">0.7633 +/- 0.0053</td></tr>
  </tbody>
</table>
</div>

Seed 2028 is the prespecified primary paper model; no seed was selected from
test performance. The public entry point does not replay the historical
optimizer/RNG continuation state or distribute the audited split files, so
these archived numbers are references rather than promises of bitwise
identical retraining.
