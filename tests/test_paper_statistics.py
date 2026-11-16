from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import paper_statistics as stats


def matrices():
    # Same GT under both methods: three pixels in image A and 99 in image B.
    # GeoFormerX detects a crack and a pothole only in A. Other methods detect
    # crack only in B. An unweighted mean of image scores would give a tie.
    geo = np.zeros((2, 8, 8), dtype=np.int64)
    base = np.zeros_like(geo)
    geo[0, 1, 1], geo[0, 2, 2], geo[0, 0, 0], geo[1, 1, 0] = 1, 1, 1, 99
    base[0, 1, 0], base[0, 2, 0], base[0, 0, 0], base[1, 1, 1] = 1, 1, 1, 99
    return geo, base


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PaperStatisticsTests(unittest.TestCase):
    def test_cli_replays_pooled_dice_and_full_image_pairs(self):
        geo, base = matrices()
        keys = stats.BENCHMARK_KEYS
        with tempfile.TemporaryDirectory() as work:
            output = Path(work)
            bundle = output / "counts.npz"
            np.savez(bundle, model_keys=np.asarray(keys), image_ids=np.array(["A", "B"]),
                     confusion=np.stack([geo] + [base] * 6))
            stats.main(["--bundle", str(bundle), "--out-dir", work, "--replicates", "64"])
            results = read_csv(output / "paired_macro_dice.csv")
            self.assertEqual(len(results), 6)
            self.assertEqual(results[0]["contrast"], "geo2028-frozen2028")
            self.assertAlmostEqual(float(results[0]["estimate"]), (2 / 101 + 1) / 2 - (198 / 199) / 2)
            # With two images the null distribution has just two kinds of
            # absolute differences. Swapping neither or both attains the
            # observed difference; swapping one creates a larger difference.
            self.assertEqual(int(results[0]["permutation_abs_ge_observed"]), 64)
            self.assertEqual(float(results[0]["raw_permutation_p"]), 1.0)
            self.assertEqual(float(results[0]["holm_adjusted_p"]), 1.0)
            class_rows = read_csv(output / "class_paired_ci.csv")
            crack, pothole, sealed_crack = class_rows[:3]
            self.assertAlmostEqual(float(crack["estimate"]), 2 / 101 - 198 / 199)
            self.assertEqual((float(crack["ci_lower"]), float(crack["ci_upper"])), (-1, 1))
            self.assertEqual(pothole["ci_status"], "undefined_resamples")
            self.assertEqual(pothole["ci_lower"], "")
            self.assertGreater(int(pothole["undefined_replicates"]), 0)
            self.assertEqual(sealed_crack["ci_status"], "undefined_observed")
            self.assertEqual(sealed_crack["estimate"], "")

    def test_image_order_is_explicit_and_ground_truth_must_match(self):
        geo, base = matrices()
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            model_specs = []
            for index, key in enumerate(stats.PATHWAY_KEYS):
                path = work / f"{key}.npz"
                image_ids = np.array(["A", "B"]) if index == 0 else np.array(["B", "A"])
                np.savez(path, image_ids=image_ids, confusion=geo if index == 0 else base[::-1])
                model_specs.append(f"{key}={path}")
            with self.assertRaisesRegex(ValueError, "image ID order differs"):
                stats.read_inputs("pathway", None, model_specs)
            manifest = work / "order.txt"
            manifest.write_text("some/path/A.png\nother\\path\\B.bmp\n", encoding="utf-8")
            order, aligned = stats.read_inputs("pathway", None, model_specs, manifest)
            self.assertEqual(order, ("A", "B"))
            np.testing.assert_array_equal(aligned["V4"], base)
            stats.analyze("pathway", order, aligned, work, 67)
            macro = {row["contrast"]: row for row in read_csv(work / "paired_macro_dice.csv")}
            self.assertEqual(set(macro), {"V4-V3", "V4-V2", "V2-V1", "V3-V1", "V4-V0", "(V4-V3)-(V2-V1)"})
            self.assertEqual(float(macro["(V4-V3)-(V2-V1)"]["estimate"]), 0.0)
            self.assertEqual(macro["(V4-V3)-(V2-V1)"]["raw_permutation_p"], "")
            self.assertEqual(macro["V4-V0"]["permutation_replicates"], "67")
            report = json.loads((work / "statistics_protocol.json").read_text(encoding="utf-8"))
            self.assertEqual(report["permutation"]["holm_family"], [["V4", "V3"], ["V4", "V2"], ["V4", "V0"]])
            wrong_truth = base.copy()
            wrong_truth[0, 1, 0] += 1
            np.savez(work / "V4.npz", image_ids=np.array(["A", "B"]), confusion=wrong_truth)
            with self.assertRaisesRegex(ValueError, "ground-truth class support differs"):
                stats.read_inputs("pathway", None, model_specs, manifest)

    def test_add_one_two_sided_test_and_holm(self):
        geo = np.zeros((4, 8, 8), dtype=np.int64)
        base = np.zeros_like(geo)
        geo[:, 1, 1] = 1
        base[:, 1, 0] = 1
        counts = {k: stats.projected_counts(cm) for k, cm in (("a", geo), ("b", base))}
        point = {k: stats.dice_values(cm.sum(axis=0)) for k, cm in counts.items()}
        reps = 64
        tests, _ = stats.permutation(counts, point, [("a", "b")], reps)
        flags = np.random.Generator(np.random.PCG64(20280602)).integers(0, 2, size=(reps, 4), dtype=np.int8)
        extremes = int(np.count_nonzero((flags.sum(axis=1) == 0) | (flags.sum(axis=1) == 4)))
        row = tests["a", "b"]
        self.assertEqual(row["permutation_abs_ge_observed"], extremes)
        self.assertEqual(row["raw_permutation_p"], (1 + extremes) / (1 + reps))
        np.testing.assert_allclose(stats.holm([0.05, 0.02, 0.01, 0.035]), [0.07, 0.06, 0.04, 0.07])


if __name__ == "__main__":
    unittest.main()
