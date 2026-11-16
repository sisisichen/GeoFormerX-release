#!/usr/bin/env python3
"""Replay the revised paper's paired Dice analyses from complete-image counts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile

import numpy as np


BENCHMARK_KEYS = ("geo2028", "frozen2028", "seg2028", "cmx2028", "dformer_b", "cwsam", "sam_lora")
PATHWAY_KEYS = ("V0", "V1", "V2", "V3", "V4")
CLASSES = ("Background", "Crack", "Pothole", "Sealed Crack", "Patch", "Road Marking",
           "Expansion Joint", "Manhole Cover")
METRICS = ("Foreground macro Dice",) + CLASSES[1:]
BOOTSTRAP_SEED = 20280601
PERMUTATION_SEED = 20280602
REPLICATES = 10_000
BOOTSTRAP_CHUNK = 100
PERMUTATION_CHUNK = 250


def ordered_keys(family):
    return BENCHMARK_KEYS if family == "benchmark" else PATHWAY_KEYS


def string_vector(values, name):
    if (values.ndim != 1 or values.size == 0 or values.dtype.kind != "U"
            or any(not item.strip() or "\n" in item or "\r" in item for item in values)):
        raise ValueError(f"{name} must be a nonempty, one-dimensional Unicode array")
    strings = tuple(values.tolist())
    if len(set(strings)) != len(strings):
        raise ValueError(f"{name} contains duplicate values")
    return strings


def read_order(path):
    # Evaluation manifests may contain bare IDs or relative Windows/POSIX image paths.
    ids = [PureWindowsPath(line.strip()).stem for line in
           path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return string_vector(np.asarray(ids), str(path))


def read_inputs(family, bundle, models, image_list=None):
    keys = ordered_keys(family)
    entries = {}
    if bundle is not None:
        with np.load(bundle, allow_pickle=False) as source:
            labels = string_vector(source["model_keys"], f"{bundle}: model_keys")
            ids = string_vector(source["image_ids"], f"{bundle}: image_ids")
            matrix = source["confusion"]
        if matrix.shape != (len(labels), len(ids), 8, 8):
            raise ValueError(f"{bundle}: expected confusion with shape [{len(labels)}, {len(ids)}, 8, 8]")
        entries = {key: (ids, values) for key, values in zip(labels, matrix)}
    else:
        for spec in models or ():
            key, sep, value = spec.partition("=")
            if not sep or not key or not value or key in entries:
                raise ValueError(f"Expected a unique KEY=PATH for --model, got {spec!r}")
            with np.load(value, allow_pickle=False) as source:
                ids = string_vector(source["image_ids"], f"{value}: image_ids")
                entries[key] = (ids, source["confusion"])

    if set(entries) != set(keys):
        raise ValueError(f"{family} needs exactly these model keys: {', '.join(keys)}; "
                         f"missing: {sorted(set(keys) - set(entries))}; extra: {sorted(set(entries) - set(keys))}")
    order = read_order(image_list) if image_list is not None else entries[keys[0]][0]
    expected_ids = set(order)
    outputs = {}
    reference_support = None
    for key in keys:
        ids, cm = entries[key]
        if cm.shape != (len(ids), 8, 8) or cm.dtype.kind not in "iu" or (cm < 0).any():
            raise ValueError(f"{key}: confusion must be a nonnegative integer array with shape [{len(ids)}, 8, 8]")
        if (cm > np.iinfo(np.int32).max).any():
            raise ValueError(f"{key}: a confusion entry is too large to represent an image pixel count")
        if set(ids) != expected_ids:
            raise ValueError(f"{key}: image ID membership does not match the paired analysis")
        if ids != order:
            if image_list is None:
                raise ValueError(f"{key}: image ID order differs; supply --image-list to align all inputs")
            positions = {image_id: i for i, image_id in enumerate(ids)}
            cm = cm[[positions[image_id] for image_id in order]]
        cm = cm.astype(np.int64, copy=False)
        support = cm.sum(axis=-1)
        if reference_support is not None and not np.array_equal(support, reference_support):
            raise ValueError(f"{key}: per-image ground-truth class support differs from other methods")
        reference_support = support
        outputs[key] = cm
    return order, outputs


def projected_counts(cm):
    """Keep the per-image integer quantities sufficient for foreground Dice."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)[..., 1:]
    denominator = (cm.sum(axis=-2) + cm.sum(axis=-1))[..., 1:]
    return np.concatenate((tp, denominator), axis=-1)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator > 0)


def dice_values(counts):
    """Derive the pooled Dice macro and seven class scores from pooled counts."""
    tp, denominator = np.split(counts, 2, axis=-1)
    dice = divide(2 * tp, denominator)
    macro = divide(np.nansum(dice, axis=-1, keepdims=True),
                   np.isfinite(dice).sum(axis=-1, keepdims=True))
    return np.concatenate((macro, dice), axis=-1)


def bootstrap(projected, replicates):
    n = next(iter(projected.values())).shape[0]
    table = np.concatenate(tuple(projected.values()), axis=-1)
    out = np.empty((replicates, len(projected), len(METRICS)))
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draw_hash = hashlib.sha256()
    for start in range(0, replicates, BOOTSTRAP_CHUNK):
        size = min(BOOTSTRAP_CHUNK, replicates - start)
        indices = rng.integers(0, n, size=(size, n), dtype=np.int64)
        draw_hash.update(indices.astype("<i8", copy=False).tobytes())
        # A row's multiplicities are equivalent to indexing and summing each
        # method with the same complete-image indices, but need less memory.
        bins = indices + n * np.arange(size, dtype=np.int64)[:, None]
        weights = np.bincount(bins.ravel(), minlength=n * size).reshape(size, n)
        pooled = (weights @ table).reshape(size, len(projected), -1)
        out[start:start + size] = dice_values(pooled)
    return dict(zip(projected, np.moveaxis(out, 1, 0))), draw_hash.hexdigest()


def holm(p_values):
    p_values = np.asarray(p_values)
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1)))
    return adjusted


def permutation(projected, overall, pairs, replicates):
    rng = np.random.Generator(np.random.PCG64(PERMUTATION_SEED))
    n = next(iter(projected.values())).shape[0]
    totals = {key: values.sum(axis=0) for key, values in projected.items()}
    movement_counts = [projected[left] - projected[right] for left, right in pairs]
    observed = [overall[left][0] - overall[right][0] for left, right in pairs]
    extreme = np.zeros(len(pairs), dtype=np.int64)
    defined = np.zeros_like(extreme)
    draw_hash = hashlib.sha256()
    for start in range(0, replicates, PERMUTATION_CHUNK):
        size = min(PERMUTATION_CHUNK, replicates - start)
        swaps = rng.integers(0, 2, size=(size, n), dtype=np.int8)
        draw_hash.update(swaps.tobytes())
        for i, (left, right) in enumerate(pairs):
            movement = swaps @ movement_counts[i]
            left_macro = dice_values(totals[left] - movement)[:, 0]
            right_macro = dice_values(totals[right] + movement)[:, 0]
            delta = left_macro - right_macro
            defined[i] += np.count_nonzero(np.isfinite(delta))
            extreme[i] += np.count_nonzero(np.abs(delta) >= abs(observed[i]))
    raw = [float((count + 1) / (replicates + 1)) if np.isfinite(estimate) and valid == replicates else None
           for count, estimate, valid in zip(extreme, observed, defined)]
    # There is no Holm estimate for an incomplete prespecified family.
    adjusted = holm(raw).tolist() if None not in raw else [None] * len(pairs)
    rows = [{"permutation_replicates": replicates, "defined_permutations": int(valid),
             "permutation_abs_ge_observed": int(count), "raw_permutation_p": p, "holm_adjusted_p": q}
            for valid, count, p, q in zip(defined, extreme, raw, adjusted)]
    return dict(zip(pairs, rows)), draw_hash.hexdigest()


def contrast_families(family):
    if family == "benchmark":
        primary = [("geo2028", key) for key in BENCHMARK_KEYS[1:]]
        comparisons = [(f"{left}-{right}", ((left, 1), (right, -1))) for left, right in primary]
    else:
        primary = [("V4", "V3"), ("V4", "V2"), ("V4", "V0")]
        pairs = primary[:2] + [("V2", "V1"), ("V3", "V1"), primary[2]]
        comparisons = [(f"{left}-{right}", ((left, 1), (right, -1))) for left, right in pairs]
        comparisons.append(("(V4-V3)-(V2-V1)", (("V4", 1), ("V3", -1), ("V2", -1), ("V1", 1))))
    return primary, comparisons


def contrast_values(scores, terms):
    return sum(weight * scores[key] for key, weight in terms)


def interval(value, draws):
    observed = np.isfinite(value)
    valid = int(np.count_nonzero(np.isfinite(draws)))
    if observed and valid == len(draws):
        lo, hi = np.quantile(draws, (0.025, 0.975), method="linear")
        low, high, status = float(lo), float(hi), "computed"
    else:
        low, high = None, None
        status = "undefined_resamples" if observed else "undefined_observed"
    return {"estimate": float(value) if observed else None,
            "ci_lower": low, "ci_upper": high, "bootstrap_replicates": len(draws),
            "defined_replicates": valid, "undefined_replicates": len(draws) - valid, "ci_status": status}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(family, image_ids, matrices, out_dir, replicates=REPLICATES):
    projected = {key: projected_counts(matrices[key]) for key in ordered_keys(family)}
    overall = {key: dice_values(values.sum(axis=0)) for key, values in projected.items()}
    primary, comparisons = contrast_families(family)
    samples, boot_hash = bootstrap(projected, replicates)
    tests, perm_hash = permutation(projected, overall, primary, replicates)
    support = matrices[next(iter(projected))].sum(axis=-1)

    scores = []
    for key, values in overall.items():
        counts = matrices[key].sum(axis=0)
        for metric_index, metric in enumerate(METRICS):
            if metric_index == 0:
                tp = fp = fn = fp_negative = positive_images = precision = recall = None
            else:
                tp = int(counts[metric_index, metric_index])
                fp = int(counts[:, metric_index].sum()) - tp
                fn = int(counts[metric_index, :].sum()) - tp
                positive = support[:, metric_index] > 0
                positive_images = int(np.count_nonzero(positive))
                fp_negative = int(matrices[key][~positive, :, metric_index].sum())
                precision = tp / (tp + fp) if tp + fp else None
                recall = tp / (tp + fn) if tp + fn else None
            scores.append({"model_key": key, "metric": metric, "class_id": metric_index or None,
                           "TP": tp, "FP": fp, "FN": fn, "positive_test_images": positive_images,
                           "FP_on_no_GT_images": fp_negative, "precision": precision, "recall": recall,
                           **interval(values[metric_index], samples[key][:, metric_index])})

    macro, classes, gains = [], [], []
    blank_test = dict.fromkeys(next(iter(tests.values())))
    for name, terms in comparisons:
        point = contrast_values(overall, terms)
        draws = contrast_values(samples, terms)
        pair = tuple(key for key, _ in terms)
        test = tests.get(pair, blank_test)
        macro.append({"contrast": name, **interval(point[0], draws[:, 0]), **test})
        for cid, metric in enumerate(CLASSES[1:], start=1):
            classes.append({"contrast": name, "class_id": cid, "class_name": metric,
                            "positive_test_images": int(np.count_nonzero(support[:, cid])),
                            **interval(point[cid], draws[:, cid])})
        if family == "benchmark":
            total_delta = point[1:].sum()
            # A small improvement or net loss does not have an interpretable share.
            share = 100 * point[1] / total_delta if np.isfinite(total_delta) and point[0] >= 0.01 else None
            gains.append({"contrast": name, "crack_dice_difference": point[1] if np.isfinite(point[1]) else None,
                          "sum_seven_class_dice_differences": total_delta if np.isfinite(total_delta) else None,
                          "crack_share_net_gain_percent": share, "metric": "other six classes' mean Dice difference",
                          **interval(point[2:].mean(), draws[:, 2:].mean(axis=-1))})

    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("pooled_dice.csv", scores), ("paired_macro_dice.csv", macro),
                           ("class_paired_ci.csv", classes)):
        write_csv(out_dir / filename, rows)
    if gains:
        write_csv(out_dir / "crack_gain_decomposition.csv", gains)
    audit = {
        "schema": "GeoFormerX.paired_dice_statistics.v1", "family": family,
        "model_keys": list(projected), "num_images": len(image_ids),
        "ordered_image_ids_sha256": hashlib.sha256(("\n".join(image_ids) + "\n").encode("utf-8")).hexdigest(),
        "ordered_confusion_sha256_little_endian_int64": {
            key: hashlib.sha256(cm.astype("<i8", copy=False).tobytes()).hexdigest()
            for key, cm in matrices.items()
        },
        "numpy_version": np.__version__, "engine": "PCG64", "replicates": replicates,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draw_chunk_size": BOOTSTRAP_CHUNK,
                      "draw_indices_sha256_little_endian_int64": boot_hash,
                      "interval": "pointwise 95% linear percentile; undefined draws leave bounds blank"},
        "permutation": {"seed": PERMUTATION_SEED, "draw_chunk_size": PERMUTATION_CHUNK,
                        "draw_swaps_sha256_int8": perm_hash, "holm_family": [list(pair) for pair in primary],
                        "method": "within-image model swaps, two-sided absolute difference, add-one p"},
    }
    (out_dir / "statistics_protocol.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("benchmark", "pathway"), default="benchmark",
                        help="seven-model benchmark or the five-variant V0–V4 study")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bundle", type=Path, help="NPZ with model_keys, image_ids and [M,N,8,8] confusion")
    group.add_argument("--model", action="append", metavar="KEY=PATH",
                       help="repeat for each model; NPZ with image_ids and [N,8,8] confusion")
    parser.add_argument("--image-list", type=Path, help="explicit complete-image ID order for all methods")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=REPLICATES,
                        help="use 10,000 to reproduce the paper; lower values are for smoke tests")
    args = parser.parse_args(argv)
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    try:
        image_ids, matrices = read_inputs(args.family, args.bundle, args.model, args.image_list)
        analyze(args.family, image_ids, matrices, args.out_dir, args.replicates)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.family} paired Dice analysis for {len(image_ids)} images to {args.out_dir}")


if __name__ == "__main__":
    main()
