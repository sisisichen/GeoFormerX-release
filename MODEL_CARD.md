# GeoFormerX Model Card

## Model summary

GeoFormerX-G8-D0-S0 is a parameter-efficient multimodal SAM ViT-B adaptation
for multiclass pavement mapping from paired grayscale-intensity and range-coded
rasters. It produces eight-class semantic maps. The evaluator can also export
class-indexed image coverage for downstream research.

The original SAM image and prompt encoders remain frozen. Trainable components
are the G8 range-contribution module, one S0 static residual adapter in each of
the 12 ViT-B blocks, the seven-logit SAM mask decoder, and a residual logit
refiner. The model has 92,073,368 parameters, of which 5,394,508 are trainable
(5.8589%).

## Intended use

- Research on automated pavement-condition and surface-object segmentation.
- Reproduction of the PaIR-Pave10K source-validation and final fixed-checkpoint
  test protocol.
- Controlled study of parameter-efficient foundation-model adaptation for
  paired intensity-range imagery.
- Generation of class-resolved maps for research and human-reviewed inspection
  workflows.

## Out-of-scope use

- Safety-critical maintenance decisions without qualified human review.
- Physical depth, height, area, or volume measurement from the range-coded input.
- Claims of cross-device, cross-region, or field generalization without new
  external validation.
- Use of manual, detector-generated, or ground-truth-derived prompts as though
  they were the reported automatic inference protocol.
- Treating the bundled synthetic example data as model-quality evidence.

## Inputs

- One grayscale-intensity raster `I` at `512 x 256` pixels. Files stored as three
  channels must satisfy `R = G = B`; the channel is replicated only at the SAM
  interface.
- One paired 8-bit range-coded raster `Q` at the same resolution. The input is
  coded data rather than calibrated metric depth.
- For supervised training, one RGB palette mask with eight legal class colors
  and the audited ignore color `#008C5A`.

See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

## Outputs

GeoFormerX predicts seven foreground logit channels:

1. Crack
2. Pothole
3. Sealed Crack
4. Patch
5. Road Marking
6. Expansion Joint
7. Manhole Cover

A fixed zero-valued background logit is prepended before loss computation,
overlap-aware reconstruction, and the final eight-class argmax. Evaluation also
writes `condition_records.json` and `condition_records.csv`. Each record contains
the image and model identifiers plus foreground-class pixel counts, presence,
and dimensionless relative coverage over valid pixels. `ignore_index=255`
pixels are excluded.

## Architecture and inference

- SAM ViT-B with original image-encoder and prompt-encoder parameters frozen.
- G8 descriptor: six replicated-intensity statistics and two range statistics,
  with global and spatial contribution control.
- S0 adapter in blocks 0-11: `768 -> 42 -> 42 -> 768` with GELU activations.
- No router, top-k operation, routing embedding, or expert branch in the final
  architecture.
- Deterministic full-tile prompt `[0, 0, 256, 256]`.
- Training and evaluation read exactly one verified intensity channel and one
  range-coded channel. A mismatched range raster is resized with nearest-neighbor
  resampling, the two channels are concatenated and scaled by `1/255`, and the
  intensity channel is replicated to three channels only inside the model at
  the SAM interface.
- Three overlapping `256 x 256` tiles per `512 x 256` image, stride 128.
- Horizontal-flip test-time augmentation: original and reflected predictions
  are restored to the same orientation and their logits are averaged 1:1.
- Fixed offsets of 0.02, 0.01, and 0.02 are added to the Crack, Road Marking,
  and Expansion Joint logits, respectively.
- The resulting eight-class tile logits are multiplied by a two-dimensional
  Hann window, accumulated at complete-image coordinates, and divided by the
  accumulated weights before the final argmax.

## Training data and protocol

PaIR-Pave10K contains 10,000 paired samples. The reported protocol uses 7,000
`train`, 1,000 `source_val`, 1,000 reserved `adaptation_pool`, and 1,000 fixed
`test` images. Architecture and checkpoint selection used only `train` and
`source_val`; `adaptation_pool` was not accessed.

An earlier manuscript had reported results on an official test split. The
public protocol documents the fixed-checkpoint evaluation procedure used after
the revised architecture and checkpoint-selection decisions were complete.

The private dataset and trained checkpoints are not distributed in this
repository. The bundled miniature dataset is synthetic and intended only for
software smoke testing.

The active training objective uses eight-class dynamically weighted CE with
OHEM, present-only foreground soft Dice, crack-sensitive and rare-class terms,
line-group CE over Crack/Road Marking/Expansion Joint at weight 0.10, and
surface-group CE over Pothole/Patch at weight 0.05. Exact definitions are in
[docs/TRAINING_PROTOCOL.md](docs/TRAINING_PROTOCOL.md).

## Evaluation summary

For the seven-method comparison on 1,000 fixed test images, GeoFormerX
seed 2028 obtained foreground macro Dice 0.7605, Boundary-F1 0.7154, and
seam-region Dice 0.7659. Across three training seeds, test foreground macro Dice
was 0.7633 ± 0.0053. Paired class analysis found that Crack accounted for most
of the net macro Dice gain over intensity-only FrozenSAM and SegFormer-B2.
CMX had a higher macro Dice point estimate (0.7763); its paired interval
against GeoFormerX includes zero. GeoFormerX Pothole Dice was 0.4686 with a
wide pointwise 95% interval [0.1294, 0.8061] and only 19 positive test images.

On an RTX 4090 D, GeoFormerX took 59.7 ± 3.5 ms per image across five warmed
FP32 deployment passes, with 522.6 MiB peak allocated CUDA memory. Its full
inference file was 351.4 MiB; the additional task file was 20.7 MiB with the
shared SAM checkpoint available. See the [paper tables](docs/PAPER_RESULTS_2026_11.md)
for benchmark, ablation, expert agreement, and resource details.

## Limitations

- The range-coded raster lacks a recovered physical unit, scale factor,
  invalid-value convention, and verified metrological registration.
- Results are within-dataset only; no independent device, region, road section,
  or acquisition campaign is evaluated.
- Permuting whole range images substantially reduced accuracy in V3 and V4.
  This experiment does not quantify sensitivity to small registration errors.
- Baseline optimization variability was not estimated beyond one prespecified
  run per comparator.
- Pothole is extremely rare in PaIR-Pave10K, so rare-class estimates require
  careful interpretation.
- Tiling may affect thin structures and seam regions even though overlap-aware
  reconstruction is used.
- Annotation software, annotator qualifications, adjudication rules, and
  inter-annotator agreement are unavailable.

The exact inference equations, canonical command, and reproducibility manifest
are documented in [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

## License

The release code is distributed under the MIT License, except for vendored or
derived components listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
