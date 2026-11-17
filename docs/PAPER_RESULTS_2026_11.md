# GeoFormerX November 2026 paper results

These results accompany *GeoFormerX: Parameter-Efficient Multimodal SAM
Adaptation for Multiclass Pavement Mapping* (November 17, 2026 revision). The
primary GeoFormerX-G8-D0-S0 checkpoint (seed 2028) achieved **0.7605 foreground
macro Dice** on the fixed 1,000-image PaIR-Pave10K test set. The three training
seeds 2026, 2027, and 2028 scored 0.7693, 0.7599, and 0.7605, respectively
(mean ± sample SD: 0.7633 ± 0.0053).

PaIR-Pave10K comprises 7,000 training images, 1,000 source-validation images,
1,000 reserved images, and 1,000 test images. Architecture and checkpoint
selection use training and source validation. The reserved subset is unused.
The comparisons measure pixel agreement within these fixed survey-data
partitions. `I` is grayscale intensity and `Q` is an elevation-derived,
range-coded raster. Outputs describe image-space classes and extents; they do
not establish physical dimensions, severity, external-domain performance, or
field throughput.

## Seven-model test benchmark (Tables 7 and 10)

The same 1,000 complete test images were used for all seven fixed seed-2028
checkpoints. Foreground macro Dice is the mean of the seven foreground Dice
scores calculated from pooled confusion counts. Boundary-F1 uses a two-pixel
matching tolerance; seam Dice uses 17-pixel bands around internal overlap
boundaries. Parameter counts are unique registered parameters, excluding
buffers, EMA copies, and optimizer states. GeoFormerX has 92,073,368 total and
5,394,508 trainable parameters; the table rounds counts to millions.

| Method | Input | Total / trainable parameters (M) | FG macro Dice | Boundary-F1 | Seam Dice |
| --- | --- | ---: | ---: | ---: | ---: |
| GeoFormerX | I + Q | 92.07 / 5.39 (5.86%) | 0.7605 | 0.7154 | 0.7659 |
| Intensity-only FrozenSAM | I | 92.07 / 5.39 (5.86%) | 0.6920 | 0.6273 | 0.6927 |
| SegFormer-B2 | I | 27.35 / 27.35 (100%) | 0.7104 | 0.6403 | 0.7354 |
| CMX | I + Q | 66.57 / 66.57 (100%) | 0.7763 | 0.7181 | 0.7743 |
| DFormer-B | I + Q | 29.51 / 29.51 (100%) | 0.7319 | 0.6581 | 0.7391 |
| CWSAM | I | 105.26 / 15.59 (14.81%) | 0.7028 | 0.6319 | 0.7232 |
| SAM–LoRA (matched) | I + Q | 92.08 / 5.40 (5.86%) | 0.7583 | 0.7209 | 0.7609 |

| Method | Crack | Pothole | Sealed Crack | Patch | Road Marking | Expansion Joint | Manhole Cover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GeoFormerX | 0.5315 | 0.4686 | 0.8544 | 0.6533 | 0.9343 | 0.9330 | 0.9487 |
| Intensity-only FrozenSAM | 0.1028 | 0.4474 | 0.8416 | 0.6261 | 0.9356 | 0.9325 | 0.9581 |
| SegFormer-B2 | 0.2509 | 0.3672 | 0.8539 | 0.6595 | 0.9387 | 0.9391 | 0.9632 |
| CMX | 0.5263 | 0.4604 | 0.8532 | 0.7399 | 0.9369 | 0.9538 | 0.9633 |
| DFormer-B | 0.1300 | 0.5584 | 0.8536 | 0.7251 | 0.9447 | 0.9463 | 0.9650 |
| CWSAM | 0.1153 | 0.4724 | 0.8606 | 0.6369 | 0.9410 | 0.9384 | 0.9549 |
| SAM–LoRA (matched) | 0.5356 | 0.4579 | 0.8555 | 0.6397 | 0.9359 | 0.9261 | 0.9575 |

This is a complete-pipeline comparison: all runs use 50 epochs, 750 optimizer
updates per epoch, and effective batch size 28, with the model-specific
sampling, losses, optimization, and validation specified in the paper.
GeoFormerX, DFormer-B, CWSAM, and SAM–LoRA select EMA checkpoints using 3,000
fixed validation tiles with direct single-orientation logits. FrozenSAM,
SegFormer-B2, and CMX use 1,000 reconstructed validation images with flip
averaging and fixed class offsets. Exact selection ties keep the earliest
epoch. The chosen epochs in table order were 26, 46, 31, 12, 21, 20, and 33.
All seven use three overlapping test tiles, flip averaging, the fixed class
offsets, and Hann blending. FrozenSAM, SegFormer-B2, and CMX use an FP64
accumulator, a floor of 10⁻³ on the two-dimensional window, and a denominator
floor of 10⁻¹². The other four use FP32 accumulation, a floor of 10⁻³ on each
one-dimensional Hann weight, and a denominator floor of 10⁻⁶.

Intensity-only FrozenSAM retains trainable S0 adapters, D0, and the residual
refiner on the frozen ViT-B backbone with no auxiliary information. Matched
SAM–LoRA retains the GeoFormerX training and inference pipeline, replacing S0
with rank-22 updates to the query and value projections in all 12 attention
blocks (scaling α = 22, zero dropout). S0 contains 805,536 adaptation
parameters; the LoRA factors contain 811,008. CWSAM is adapted to the pavement
task and internally processes resized 1,024 × 1,024 tiles. These published
aggregates do not require the repository to redistribute the baselines' model
weights or their underlying per-image test outputs.

## Paired uncertainty

For each of 10,000 bootstrap replicates, sample 1,000 complete images with
replacement using the same indices for every method (PCG64 seed `20280601`).
Sum the confusion counts within each replicate before computing class Dice
and foreground macro Dice. Intervals are the 2.5th and 97.5th percentiles of
the paired bootstrap statistic. Class intervals are pointwise and unadjusted
for multiplicity. The results quantify test-image sampling variation
conditional on the fixed checkpoints. Variation across training seeds is
reported separately as sample standard deviation.

The six primary foreground macro Dice p-values come from 10,000 two-sided
paired permutations with independent within-image model-label swaps (seed
`20280602`). They use the add-one rule and a single Holm adjustment across the
six macro Dice comparisons. All differences below are GeoFormerX minus the
listed baseline and are calculated before rounding scores.

| Baseline | Δ FG macro Dice | 95% paired bootstrap CI | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| Intensity-only FrozenSAM | +0.0685 | [0.0396, 0.0992] | 0.0006 |
| SegFormer-B2 | +0.0502 | [0.0196, 0.0816] | 0.0028 |
| CMX | −0.0157 | [−0.0510, 0.0079] | 0.5753 |
| DFormer-B | +0.0287 | [−0.0096, 0.0645] | 0.3879 |
| CWSAM | +0.0577 | [0.0266, 0.0960] | 0.0006 |
| SAM–LoRA (matched) | +0.0022 | [−0.0279, 0.0218] | 0.8870 |

### Paired class-wise contrasts (Table 11)

| Class | GeoFormerX − FrozenSAM Δ Dice [pointwise 95% CI] | GeoFormerX − SegFormer-B2 Δ Dice [pointwise 95% CI] |
| --- | ---: | ---: |
| Crack | +0.4286 [0.4082, 0.4483] | +0.2806 [0.2636, 0.2977] |
| Pothole | +0.0212 [−0.1490, 0.2120] | +0.1014 [−0.0874, 0.3141] |
| Sealed Crack | +0.0128 [0.0068, 0.0192] | +0.0005 [−0.0063, 0.0077] |
| Patch | +0.0272 [−0.0785, 0.1246] | −0.0061 [−0.1084, 0.0820] |
| Road Marking | −0.0013 [−0.0054, 0.0033] | −0.0044 [−0.0110, 0.0018] |
| Expansion Joint | +0.0005 [−0.0051, 0.0069] | −0.0061 [−0.0174, 0.0047] |
| Manhole Cover | −0.0095 [−0.0257, −0.0001] | −0.0145 [−0.0383, −0.0009] |

Crack accounted for 89.4% and 79.9% of the respective net seven-class macro
Dice gains over FrozenSAM and SegFormer-B2. The mean differences across the
other six classes were 0.0085 [−0.0249, 0.0441] and 0.0118 [−0.0237, 0.0482].
The GeoFormerX-minus-matched-LoRA Crack difference was −0.0041
[−0.0063, −0.0019].

There were 19 Pothole-positive test images and 30,196 annotated Pothole pixels.
All 1,000 images remain in the resampling pool so false positives on negative
images count. The seed-2028 GeoFormerX Pothole Dice was 0.4686 (95% CI
[0.1294, 0.8061]); precision was 0.8387 and recall was 0.3251. All six paired
Pothole intervals included zero.

The paper's isolated accuracy check restored the seed-2028 model using the SAM
checkpoint and task-specific EMA state. With Python 3.12.3, PyTorch 2.8.0,
CUDA 12.8, matrix TF32 disabled and cuDNN TF32 enabled, it reproduced all valid
pixel predictions and per-image confusion counts on the fixed test set.

## Controlled auxiliary-input ablation (Table 4)

All five variants use the S0 adapter, D0 decoder, and the same 50-epoch,
37,500-update budget. Within each seed, the variants match initialization,
sample order, optimization, full objective, EMA, source-validation checkpoint
selection, and test reconstruction. `I₃` is replicated grayscale intensity;
`P(Q)` is the learned auxiliary projection. G8 applies the product of the
global coefficient `α` and the spatial mask `S`. With the direct refiner
channel zeroed, V1 and V2 still receive indirect Q information through the
decoder logits. Figures below are mean ± sample SD across seeds 2026–2028.

| Variant | Encoder input | Direct Q to refiner | FG macro Dice | Crack Dice |
| --- | --- | --- | ---: | ---: |
| V0 | `I₃` | zero | 0.6957 ± 0.0154 | 0.1159 ± 0.0306 |
| V1 | `I₃ + P(Q)` | zero | **0.7651 ± 0.0037** | 0.5028 ± 0.0024 |
| V2 | `I₃ + (αS) ⊙ P(Q)` | zero | 0.7626 ± 0.0081 | 0.5319 ± 0.0057 |
| V3 | `I₃ + P(Q)` | paired | 0.7615 ± 0.0038 | 0.5241 ± 0.0026 |
| V4 (GeoFormerX) | `I₃ + (αS) ⊙ P(Q)` | paired | 0.7633 ± 0.0053 | **0.5375 ± 0.0063** |

### Conditional component effects (Table 5)

| Seed-2028 contrast | Δ FG macro Dice [95% CI] | Δ Crack Dice [95% CI] |
| --- | ---: | ---: |
| Gating: V4 − V3 | −0.00144 [−0.02763, 0.02323] | +0.00724 [0.00433, 0.01007] |
| Refiner Q: V4 − V2 | +0.00718 [−0.01962, 0.03311] | +0.00400 [0.00126, 0.00665] |
| Gating: V2 − V1 | −0.00859 [−0.03531, 0.01280] | +0.02697 [0.02372, 0.03031] |
| Refiner Q: V3 − V1 | +0.00003 [−0.01566, 0.01372] | +0.02373 [0.01972, 0.02787] |
| Interaction: (V4 − V3) − (V2 − V1) | +0.00715 [−0.02867, 0.03843] | −0.01973 [−0.02316, −0.01640] |

The displayed intervals are pointwise paired bootstrap intervals. The
permutation p-values for V4−V3, V4−V2, and V4−V0 form a separate family of
three primary macro comparisons. V4−V3 and V4−V2 each had Holm-adjusted
`p = 1.0000`; V4−V0 had an estimate of +0.07785 [0.05818, 0.10634] and
Holm-adjusted `p = 0.0003`. Across the three seeds, gating improved Crack Dice
under both refiner conditions, with mean paired gains of 0.0290 ± 0.0034
(V2−V1) and 0.0134 ± 0.0081 (V4−V3).

An input-correspondence check reused the same 20 complete-image Q permutations
for V3 and V4; no image received its original auxiliary raster. Every tile and
both active Q pathways used the same donor raster. Mean foreground macro Dice
fell from 0.7620 to 0.5274 for V3 and from 0.7605 to 0.4760 for V4. Crack Dice
fell from 0.5242 to 0.0150 and from 0.5315 to 0.0134, respectively.

## Training-objective ablation (Table 6)

The primary CE–Dice objective retains the class and background weights,
hard-example mining, sampling, and focused crops. It removes focal-Tversky,
boundary Dice, clDice, and group-restricted cross entropy. Both objectives use
G8-D0-S0 and the same 50-epoch, 37,500-update protocol. Results are mean ±
sample SD across seeds 2026–2028 on the 1,000 test images.

| Objective | FG macro Dice | Crack Dice | Pothole Dice | FG Boundary-F1 |
| --- | ---: | ---: | ---: | ---: |
| Primary CE–Dice | **0.7682 ± 0.0072** | 0.5333 ± 0.0049 | **0.4897 ± 0.0155** | 0.7151 ± 0.0031 |
| Full (reference) | 0.7633 ± 0.0053 | **0.5375 ± 0.0063** | 0.4613 ± 0.0093 | **0.7220 ± 0.0118** |

Primary CE–Dice improved foreground macro and Pothole Dice in all three
seeds. The full objective improved foreground Boundary-F1 in all three and
Crack Dice in two. Full-minus-CE–Dice paired differences were −0.0049 ± 0.0019
(macro), +0.0042 ± 0.0055 (Crack), −0.0284 ± 0.0096 (Pothole), and
+0.0069 ± 0.0088 (Boundary-F1).

## Architecture comparisons on source validation (Figure 4)

G8 uses eight global descriptor entries (four distinct statistics); G4 uses
the four unique values. Both apply the spatial gate. D0 learns seven
foreground channels with a fixed zero background, whereas D1 learns all eight.
S0 is the static residual adapter; M0 uses four expert paths with top-two
routing. The comparisons use seeds 2026–2028, 3,000 fixed validation tiles to
choose checkpoints, then 1,000 complete source-validation images to compare
them. M0's entropy and load-balance terms each use weight 0.01 with a
five-epoch ramp.

| Configuration | Source-validation FG macro Dice (mean ± sample SD) |
| --- | ---: |
| G8-D0-M0 | 0.7435 ± 0.0081 |
| G4-D0-M0 | 0.7443 ± 0.0081 |
| G8-D1-M0 | 0.7428 ± 0.0153 |
| G8-D0-S0 | 0.7497 ± 0.0023 |

Paired within-seed macro differences were −0.0008 ± 0.0149 for G8−G4,
+0.0007 ± 0.0164 for D0−D1, and +0.0062 ± 0.0089 for S0−M0. All three
contrasts changed sign across seeds. G8 and D0 each improved Crack Dice in all
three corresponding comparisons (mean paired gains 0.0056 ± 0.0043 and
0.0060 ± 0.0087). The previously selected G8-D0-S0 model was retained for test
comparisons.

## Measured resources

### Deployment profiling (Table 8)

Deployment profiling used one NVIDIA GeForce RTX 4090 D, five independent
passes with rotated model order, and FP32 with both TF32 settings disabled.
Each process recorded a cold first image separately, warmed up with 20 images,
then timed the same 1,000 complete test images. Times include input loading,
preprocessing, transfers, network calls, flip averaging, reconstruction, and
argmax, with CUDA synchronization at both ends. Reference-mask loading,
metrics, and saving were outside the timed interval. Each call processed the
three tiles for one orientation as a batch except CWSAM, which used one
internally resized tile per call. Latency is the mean ± sample SD of the five
pass means. Memory is the maximum allocated CUDA peak across the five passes.
MiB denotes 2²⁰ bytes. Both LoRA deployments use the same trained model. The
warmed DFormer-B run yielded macro Dice 0.00079 above the archived accuracy
value; its inference draws random nonnegative matrix factorization bases.

| Deployment configuration | Latency (ms/image) | Peak allocated CUDA memory (MiB) | Full inference file (MiB) |
| --- | ---: | ---: | ---: |
| GeoFormerX | 59.7 ± 3.5 | 522.6 | 351.4 |
| Intensity-only FrozenSAM | 61.8 ± 4.5 | 522.2 | 351.4 |
| SegFormer-B2 | 57.5 ± 4.6 | 513.8 | 104.5 |
| CMX | 77.3 ± 4.7 | 546.9 | 254.2 |
| DFormer-B | 100.6 ± 3.5 | 238.9 | 113.0 |
| CWSAM | 487.4 ± 0.6 | 3,116.8 | 401.7 |
| SAM–LoRA, unmerged | 58.9 ± 2.2 | 524.9 | 351.4 |
| SAM–LoRA, merged | 52.4 ± 3.3 | 520.9 | 348.3 |

Full inference files include selected parameters and buffers, with floating
state in FP32. The GeoFormerX task file was 20.7 MiB and is loaded with the
357.7-MiB original SAM checkpoint, which can be shared across tasks.

### Training resource profiles (Table 9)

Training profiles used three independent windows of 100 updates following 20
warm-up updates, with checkpoint, optimizer, scheduler, EMA, and random state
restored and a physical/effective batch size of 28. Profiles retain native
runtime settings: 40 CPU threads for GeoFormerX, four for the other measured
implementations, matrix TF32 disabled throughout, and cuDNN TF32 enabled for
GeoFormerX, FrozenSAM, and CMX. Times are mean ± sample SD across window means;
peak allocated memory is the maximum across windows.

| Native training implementation | Update time (ms/update) | Peak allocated CUDA memory (MiB) |
| --- | ---: | ---: |
| GeoFormerX | 558.9 ± 16.4 | 11,132.1 |
| Intensity-only FrozenSAM | 561.4 ± 3.0 | 10,108.7 |
| CMX | 691.8 ± 3.6 | 14,517.1 |
| SAM–LoRA, unmerged | 505.6 ± 2.2 | 11,378.4 |

## Independent expert agreement (Table 12)

The manuscript reports that three pavement experts independently annotated
the same 13 test images without access to the model predictions, dataset
labels, or one another's masks. The sample was selected with class-coverage
constraints and fixed random priorities, independent of model performance.
Metrics use pooled counts on aligned masks. The pair-specific foreground
average includes classes present in either mask set across the 13 images;
one-sided presence scores zero and joint absence is excluded. The fixed
common set consists of all foreground classes except Patch. `K` is the size
of the pair-specific class set and BF1 means two-pixel Boundary-F1.

| Pair | K | Pair-specific Dice | IoU | BF1 | Common-six Dice | IoU | BF1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GeoFormerX–E1 | 7 | 0.5166 | 0.4226 | 0.5024 | 0.6026 | 0.4931 | 0.5862 |
| GeoFormerX–E2 | 7 | 0.5465 | 0.4797 | 0.5603 | 0.6376 | 0.5596 | 0.6537 |
| GeoFormerX–E3 | 7 | 0.5157 | 0.4531 | 0.5030 | 0.6017 | 0.5286 | 0.5869 |
| E1–E2 | 7 | 0.5052 | 0.4053 | 0.5286 | 0.5893 | 0.4729 | 0.6167 |
| E1–E3 | 6 | 0.5300 | 0.4134 | 0.4958 | 0.5300 | 0.4134 | 0.4958 |
| E2–E3 | 7 | 0.5837 | 0.5145 | 0.5989 | 0.6810 | 0.6003 | 0.6987 |

This small, class-coverage sample highlights what to check in post-acquisition
desktop review: Crack traces, Sealed Crack boundaries, and Patch/Expansion
Joint class assignments. It does not estimate agreement for the entire test
set. Requests for PaIR-Pave10K access should go through the corresponding
author under the applicable data-use conditions.
