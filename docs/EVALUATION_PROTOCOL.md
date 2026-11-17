# GeoFormerX evaluation and paired statistics

This document defines `GeoFormerX_final_paper_evaluation_v2`, the public
GeoFormerX accuracy path for the 2026-11-17 manuscript. See the [paper
results](PAPER_RESULTS_2026_11.md) for comparator protocols and reported
measurements.

## Complete-image prediction

1. Read the paired 8-bit grayscale intensity and range-coded rasters. The
   loader can resize a range raster with nearest-neighbor resampling if its
   dimensions differ from intensity. The audited rasters were aligned and
   the same size. Normalize the two input channels by 255.
2. Extract three `256 × 256` tiles at stride 128 from each `512 × 256` image.
   Use the deterministic box `[0, 0, 256, 256]` for each tile. Evaluate the
   same tile locations in the original and horizontally flipped orientations.
3. Flip the reflected logits back and average both sets 1:1. Prepend the D0
   zero-valued background channel and add the fixed semantic offsets:
   Crack `+0.02`, Road Marking `+0.01`, Expansion Joint `+0.02`; all others
   are zero. The offsets are used only for complete-image inference.
4. Floor the one-dimensional Hann vector at `1e-3`, then form the window
   by taking the outer product. Accumulate FP32 weighted logits and weights
   at the original tile coordinates. Divide by the accumulated weights
   floored at `1e-6` and crop to the original image geometry.
5. Take the class argmax after reconstruction. There is no foreground
   threshold in this protocol.

Use `paper` (the default) for the revised settings. The GeoFormerX archived
prediction replay used FP32, with matrix TF32 disabled and cuDNN TF32 enabled.
Deployment profiling used a separate precision setting, described below.

```bash
python evaluate.py --data_path data/pavement_rgbd --checkpoint checkpoints/sam --ckpt runs/geoformerx_seed2028/model_final.pth --split test --split-file path/to/test.txt --out_dir runs/geoformerx_seed2028/eval_test
```

The optional split file lists the audited image IDs or filenames in order,
one per line, drawn from the chosen physical split directory. Pass
`--pathway V0` through `--pathway V4` to match the model used for training.
For the V3/V4 correspondence experiment, `--range-donor-map FILE` accepts a
CSV with `recipient_id,donor_id`. The file must map every selected image to
a different image from the same set, with each donor used once. Use the
same fixed map for both pathways and a new output directory per permutation.
The original permutations are not distributed here.

Use `--dry_run` to inspect the resolved flags and manifest. Canonical values
include `--tta_hflip 1`, `--blend hann`, `--stitch_mode logits`, and
`--collect_debug 0`. Choose `--protocol legacy` to request the old defaults
without the paper class offsets. Legacy or ablated inference is identified
in `resolved_evaluation_protocol.json`. The manifest records the resolved
command, protocol, software and source identities, and relevant input hashes.

## Scores and outputs

Foreground macro Dice averages the seven foreground Dice scores after
pooling whole-image confusion matrices. Confusion rows are reference labels,
columns are predictions, and reference pixels labeled 255 are excluded.
Boundary-F1 pools directional boundary matches with a two-pixel matching
radius. Seam Dice pools confusion counts inside 17-pixel bands centered at
internal tile overlap boundaries.

Evaluation writes label maps in `pred_label/`, aggregate scores in
`paper_metrics.json` and `per_class_dice.csv`, and per-image additive counts
in `per_image_confusion.npz`. The latter contains `image_ids`,
`confusion`, `seam_confusion`, `boundary` (matched prediction, matched
reference, false positive, and false negative counts in that order), and
`ignore_pixels`. These counts are inputs to the paired analysis. Evaluation
also writes class pixel count, presence, and relative
valid-pixel coverage in `condition_records.json` and `condition_records.csv`.
Coverage is a dimensionless image fraction.

## Paired bootstrap and permutation tests

Use the same audited image IDs for every method. Each bootstrap draw samples
1,000 **complete images** with replacement, with the same indices for all
methods. Each replicate recomputes foreground macro Dice and class Dice from
pooled counts. The paper uses 10,000 replicates (NumPy PCG64 seed `20280601`)
with percentile 95% intervals, including an interval for the primary model's
Pothole Dice. Class-wise intervals are pointwise and unadjusted.

For macro Dice, each null replicate independently exchanges the two models
within each image. The test is two-sided, with 10,000 replicates (seed
`20280602`) and add-one p-values. Holm adjustment applies to the six
GeoFormerX-minus-baseline comparisons together. For V0–V4, Holm correction
instead applies to the separate V4−V3, V4−V2, and V4−V0 family. These results
quantify test-image sampling uncertainty for fixed checkpoints.

```bash
python scripts/paper_statistics.py --bundle /path/to/paired_counts.npz --out-dir runs/paper_stats
python scripts/paper_statistics.py --family pathway --bundle /path/to/pathway_counts.npz --out-dir runs/pathway_stats
```

A bundle contains `model_keys`, `image_ids`, and integer `confusion` with
shape `[models, images, 8, 8]`. Individual evaluator files (shape `[images,
8, 8]`) can be supplied with one `--model KEY=PATH` argument for each method.
The benchmark keys are `geo2028`, `frozen2028`, `seg2028`, `cmx2028`,
`dformer_b`, `cwsam`, and `sam_lora`; the pathway keys are `V0`–`V4`.
Use `--image-list FILE` to align separate count inputs to the authoritative
image order. Output tables include pooled class scores, paired macro and
class intervals, and the reproducibility hashes in `statistics_protocol.json`.

## Deployment profiling reference

The paper's 59.7 ± 3.5 ms/image GeoFormerX result is the mean ± sample SD of
five warmed RTX 4090 D pass means. Each process recorded a cold first image
separately, ran 20 warm-up images, and then timed 1,000 complete images in
FP32 with matrix and cuDNN TF32 disabled. GeoFormerX batched all three tiles
per orientation; time included reading inputs, preprocessing, transfers,
network calls, logit fusion, reconstruction, argmax, and synchronization on
both timing boundaries. Reference loading, scoring, and output saving were
out of scope. The accuracy command above does not perform this separate
profiling experiment.
