"""Lightweight tests; no MAT data or torch needed."""
import csv
import importlib.util
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from optimize_experiment import (
    FOLDS, NOISE_TYPES, add_noise, augment, make_eval, parse_args,
    summarize, validate_fold, verify_split, selection_conditions, measurement,
)


class OptimizedExperimentTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(9).normal(size=(8, 2048)).astype(np.float32)

    def test_noise_power_and_reproducibility(self):
        for kind in NOISE_TYPES:
            for snr in (0, 5, 10, 20):
                x = add_noise(self.raw, snr, np.random.default_rng(41), kind)
                x2 = add_noise(self.raw, snr, np.random.default_rng(41), kind)
                np.testing.assert_array_equal(x, x2)
                power = np.mean(self.raw.astype(float)**2, axis=1)
                added = np.mean((x.astype(float) - self.raw)**2, axis=1)
                np.testing.assert_allclose(10*np.log10(power/added), snr, atol=1e-4)

    def test_augmentation_does_not_mutate(self):
        for policy in ("none", "white", "mixed"):
            before = self.raw.copy()
            out = augment(self.raw, np.random.default_rng(42), policy)
            np.testing.assert_array_equal(self.raw, before)
            np.testing.assert_equal(out.shape, before.shape)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_array_equal(out, augment(self.raw, np.random.default_rng(42), policy))
            if policy != "none":
                self.assertFalse(np.array_equal(out, before))

    def test_folds(self):
        for fold in FOLDS:
            validate_fold(fold)
        self.assertEqual({f[2] for f in FOLDS}, set(range(4)))
        with self.assertRaises(ValueError):
            validate_fold(((0, 1), 1, 3))

    def test_duplicate_files_rejected(self):
        y = np.arange(4)
        first = (self.raw[:4], y, [("a", i) for i in range(4)])
        second = (self.raw[4:], y, [("b", i) for i in range(4)])
        verify_split((first, second))
        with self.assertRaisesRegex(ValueError, "Source record"):
            verify_split((first, (self.raw[4:], y, [("a", i) for i in range(4)])))
        with self.assertRaisesRegex(ValueError, "Duplicate raw window"):
            verify_split((first, (self.raw[:4], y, [("c", i) for i in range(4)])))

    def test_eval_count_and_seed(self):
        rows = list(make_eval(self.raw, NOISE_TYPES, [101, 102, 103]))
        self.assertEqual(len(rows), 1+3*4*3)
        self.assertEqual(rows[0][:3], ("clean", None, None))
        self.assertIs(rows[0][3], self.raw)

    def test_summary_seed_vs_noise(self):
        rows = [dict(fold=0, method="CNN", noise="white", snr_db=0,
                     train_seed=seed, accuracy=acc, macro_f1=acc)
                for seed, accs in [(42, [.8, 1.0]), (52, [.6, .8])] for acc in accs]
        result = summarize(rows)[0]
        self.assertEqual(result["models"], 2)
        self.assertAlmostEqual(result["accuracy_mean"], .8)
        self.assertAlmostEqual(result["accuracy_train_seed_sd"], np.std([.9, .7], ddof=1))
        self.assertIsNone(summarize(rows[:2])[0]["accuracy_train_seed_sd"])

    def test_selection_is_independent_of_augmentation(self):
        for selection, count in (("clean", 0), ("robust", 18)):
            expected = selection_conditions(selection)
            self.assertEqual(len(expected), count)
            for aug in ("none", "white", "mixed"):
                a = parse_args(["--out", "sample", "--augmentation", aug, "--selection", selection])
                self.assertEqual(selection_conditions(a.selection), expected)

    def test_invalid_signal_and_predictions(self):
        with self.assertRaisesRegex(ValueError, "zero-power"):
            add_noise(np.zeros((1, 2048)), 0, np.random.default_rng(1))
        y = np.arange(4)
        with self.assertRaisesRegex(ValueError, "Constant window"):
            verify_split(((np.ones((4, 2048)), y, [("a", i) for i in range(4)]),))
        with self.assertRaises(ValueError):
            measurement(y, y[:, None])

    def test_cli(self):
        a = parse_args(["--out", "sample"])
        self.assertEqual(len(a.seeds), 5)
        self.assertEqual(a.weight_decay, 0)
        self.assertEqual(parse_args(["--out", "sample", "--optimizer", "adamw"]).weight_decay, 1e-4)
        self.assertEqual(parse_args(["--out", "sample", "--weight-decay", ".01"]).weight_decay, .01)
        with self.assertRaises(SystemExit):
            parse_args(["--out", "sample", "--seeds", "42", "42"])


class RunnerIntegrationTests(unittest.TestCase):
    def test_all_folds_train_before_test_and_csv_counts(self):
        # Exercise actual orchestration, SVM fit/save/load, noise and metrics.
        # Replace CNN training/reloading and raw CWRU reader only.
        import optimize_experiment as runner
        events = []
        real_calls = []
        rng = np.random.default_rng(123)
        fake = types.ModuleType("bearing_experiment")

        def real(root, loads, normal_fs, fault_fs, manifest, split):
            load = loads[0]
            real_calls.append(load)
            y = np.repeat(np.arange(4), 2)
            x = rng.normal(size=(len(y), 2048)).astype(np.float32)
            x[:, :5] += y[:, None] * 5
            provenance = []
            for label in range(4):
                file = f"{runner.CLASSES[label]}_{load}.mat"
                manifest.append([split, file, label, load, f"X{label}_DE_time", 48000,
                                 16384, 4096, 2, 1800, "nominal", file, file])
                provenance.extend([(file, 0), (file, 2048)])
            return x, y, provenance

        fake.real = real
        fake.features = lambda raw: np.column_stack((raw[:, :5].mean(axis=1), raw.std(axis=1)))
        fake_torch = types.ModuleType("torch")
        fake_torch.__version__ = "test-double"
        fake_torch.set_num_threads = lambda n: None
        fake_torch.device = str
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

        def train(train, val, args, seed, out):
            events.append(("train", seed))
            self.assertFalse({p[0] for p in train[2]} & {p[0] for p in val[2]})
            path = out / "cnn.pt"
            path.write_bytes(b"stub")
            return path

        def load(path, args):
            self.assertEqual(sum(e[0] == "train" for e in events), 8)
            self.assertTrue(path.is_file())
            return lambda raw: np.clip(np.rint(raw[:, :5].mean(axis=1)/5), 0, 3).astype(int)

        make_eval = runner.make_eval

        def evaluate(*args):
            events.append(("test", None))
            self.assertEqual(sum(e[0] == "train" for e in events), 8)
            return make_eval(*args)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = parse_args(["--out", str(out), "--all-loads", "--seeds", "42", "52",
                               "--test-noise", "white", "--epochs", "1"])
            with patch.dict(sys.modules, {"bearing_experiment": fake, "torch": fake_torch}), \
                 patch.object(runner, "train_cnn", side_effect=train), \
                 patch.object(runner, "load_predictor", side_effect=load), \
                 patch.object(runner, "make_eval", side_effect=evaluate):
                runner.run(args)
            self.assertEqual(real_calls, [0, 1, 2, 3])
            with (out / "metrics.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4*3*13)
            self.assertEqual(sum(r["method"] == "CNN" for r in rows), 4*2*13)
            self.assertEqual(len({(r["fold"], r["method"], r["train_seed"], r["noise"],
                                  r["snr_db"], r["noise_seed"]) for r in rows}), len(rows))
            with (out / "summary.csv").open(newline="") as f:
                summary = list(csv.DictReader(f))
            self.assertEqual(len(summary), 4*2*5)
            self.assertTrue(all(r["models"] == ("2" if r["method"] == "CNN" else "1") for r in summary))
            self.assertTrue(all(r["accuracy_train_seed_sd"] == "" for r in summary if r["method"] == "SVM"))
            self.assertTrue(all(r["accuracy_mean_within_model_noise_sd"] == "" for r in summary if r["noise"] == "clean"))
            self.assertEqual(len(list(out.glob("fold_*/seed_*/cnn.pt"))), 8)

    @unittest.skipUnless(importlib.util.find_spec("bearing_experiment") is not None,
                         "Original bearing_experiment.py unavailable")
    def test_original_mat_reader_and_split(self):
        from scipy.io import savemat
        from bearing_experiment import NAMES, SOURCE_IDS
        from optimize_experiment import load_records, combine
        rng = np.random.default_rng(1234)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duplicate = None
            for load in range(4):
                for label, name in enumerate(NAMES):
                    key = f"X{SOURCE_IDS[label]+load:03d}_DE_time"
                    signal = rng.normal(size=16384)
                    mat = {key: signal}
                    if name == "Normal" and load == 1:
                        duplicate = signal
                    if name == "Normal" and load == 2:
                        mat["X098_DE_time"] = duplicate
                    savemat(root / f"{name}_{load}.mat", mat)
            records, manifest = load_records(root, 48000, 48000)
            self.assertEqual(len(manifest), 16)
            normal_2 = next(row for row in manifest if row[1] == "Normal_2.mat")
            self.assertEqual(normal_2[4], "X099_DE_time")
            parts = tuple(combine(records, loads) for loads in ((0, 1), (2,), (3,)))
            verify_split(parts)
            self.assertEqual([part[0].shape for part in parts], [(16,2048), (8,2048), (8,2048)])

    def test_mat_rpm_provenance_and_invalid_metadata(self):
        from scipy.io import savemat
        from bearing_experiment import L, NAMES, RPM, SOURCE_IDS, real
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            for name, source_id in zip(NAMES, SOURCE_IDS):
                savemat(root / f"{name}_0.mat",
                        {f"X{source_id:03d}_DE_time": rng.normal(size=L)})
            path = root / "Normal_0.mat"
            signal = {"X097_DE_time": rng.normal(size=L)}
            savemat(path, {**signal, "X097RPM": 1796})
            manifest = []
            real(root, [0], 12000, 12000, manifest, "test")
            self.assertEqual(manifest[0][9:11], [1796, "MAT"])
            self.assertEqual(manifest[1][9:11], [RPM[0], "nominal"])

            for fields in (
                {"X097RPM": 1796, "X097_RPM": 1797},
                {"X097RPM": [1796, 1797]},
                {"X097RPM": []},
                {"X097RPM": np.nan},
                {"X097RPM": -1},
                {"X097RPM": 0},
                {"X097RPM": "invalid"},
                {"X097RPM": 1796 + 1j},
            ):
                with self.subTest(fields=fields):
                    savemat(path, {**signal, **fields})
                    with self.assertRaisesRegex(ValueError, "RPM"):
                        real(root, [0], 12000, 12000, [], "test")

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None
                         and importlib.util.find_spec("bearing_experiment") is not None,
                         "PyTorch or original bearing_experiment.py unavailable")
    def test_real_torch_checkpoint_roundtrip(self):
        import torch
        import optimize_experiment as runner
        torch.set_num_threads(1)
        rng = np.random.default_rng(7)
        x = rng.normal(size=(8, 2048)).astype(np.float32)
        y = np.repeat(np.arange(4), 2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = parse_args(["--out", str(out), "--epochs", "1", "--batch-size", "4",
                               "--optimizer", "adamw", "--scheduler", "--augmentation", "mixed",
                               "--selection", "robust"])
            # Distinct validation windows even in this smoke test.
            val_x = rng.normal(size=x.shape).astype(np.float32)
            path = runner.train_cnn((x, y, []), (val_x, y.copy(), []), args, 42, out)
            predict = runner.load_predictor(path, args)
            np.testing.assert_equal(predict(x).shape, (8,))
            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
