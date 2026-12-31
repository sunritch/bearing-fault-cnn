"""Verify that legacy commands isolate local output and preserve archives."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat


SRC = Path(__file__).resolve().parents[1] / "src"


class LegacyOutputPolicyTests(unittest.TestCase):
    def run_script(self, root, script, *args):
        return subprocess.run(
            [sys.executable, str(SRC / script), *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_preprocessing_default_preserves_archived_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            archived = root / "prepared_cwru" / "dataset_manifest_processed.csv"
            archived.parent.mkdir()
            archived.write_text("archived manifest", encoding="utf-8")

            rng = np.random.default_rng(42)
            for name, first_id in zip(
                ("Normal", "Inner", "Outer", "Ball"), (97, 109, 135, 122)
            ):
                for load in range(4):
                    savemat(
                        data / f"{name}_{load}.mat",
                        {f"X{first_id + load:03d}_DE_time": rng.normal(size=8192)},
                    )

            result = self.run_script(root, "prepare_cwru.py")
            self.assertEqual(result.returncode, 0, result.stderr)
            generated = root / "prepared_reproduce"
            self.assertTrue((generated / "dataset_manifest_processed.csv").is_file())
            with np.load(generated / "cwru_splits.npz") as arrays:
                self.assertEqual(arrays["x_train"].shape, (8, 1, 2048))
                self.assertEqual(arrays["x_val"].shape, (4, 1, 2048))
                self.assertEqual(arrays["x_test"].shape, (4, 1, 2048))
            self.assertEqual(
                archived.read_text(encoding="utf-8"), "archived manifest"
            )

    def test_demo_default_uses_ignored_mode_specific_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archived = root / "results" / "plot_sim" / "signals.png"
            archived.parent.mkdir(parents=True)
            archived.write_bytes(b"archived plot")
            result = self.run_script(root, "bearing_demo.py", "--mode", "plot")
            self.assertEqual(result.returncode, 0, result.stderr)
            generated = root / "results" / "local" / "legacy_plot" / "signals.png"
            self.assertTrue(generated.is_file())
            self.assertGreater(generated.stat().st_size, 0)
            self.assertEqual(archived.read_bytes(), b"archived plot")

    def test_both_commands_reject_nonempty_output_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "archive"
            output.mkdir()
            marker = output / "sentinel.txt"
            marker.write_text("keep me", encoding="utf-8")
            for script, extra in (
                ("prepare_cwru.py", ()),
                ("bearing_demo.py", ("--mode", "plot")),
            ):
                with self.subTest(script=script):
                    result = self.run_script(root, script, "--out", str(output), *extra)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Output directory must be empty", result.stderr)
                    self.assertEqual(marker.read_text(encoding="utf-8"), "keep me")
                    self.assertEqual(list(output.iterdir()), [marker])


if __name__ == "__main__":
    unittest.main()
