"""Verify report figure reproduction without raw MAT files or PyTorch."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plot_report_figures import amplitude_spectrum, main, simulation_records
from bearing_experiment import FS, RATIOS


class ReportFigureTests(unittest.TestCase):
    def test_spectrum_frequency_resolution_and_amplitude(self):
        x = .8 * np.sin(2 * np.pi * 30 * np.arange(2 * FS) / FS)
        frequency, amplitude = amplitude_spectrum(x)
        self.assertEqual(frequency[1], .5)
        self.assertEqual(frequency[-1], FS / 2)
        self.assertEqual(frequency[np.argmax(amplitude)], 30)
        self.assertAlmostEqual(float(amplitude.max()), .8, places=5)

    def test_spectrum_endpoint_scaling(self):
        # The even-length Nyquist component must not be doubled.
        x = .8 * (-1.0) ** np.arange(128)
        f, amplitude = amplitude_spectrum(x)
        self.assertEqual(f[-1], FS / 2)
        self.assertAlmostEqual(amplitude[-1], .8, places=12)
        # Compare DC and the last bin for both odd and even lengths against
        # the two-sided FFT, including a nonzero window-weighted DC residual.
        for n in (127, 128):
            with self.subTest(n=n):
                x = np.random.default_rng(42).normal(size=n)
                window = np.hanning(n)
                full = np.abs(np.fft.fft((x - x.mean()) * window)) / window.sum()
                _, actual = amplitude_spectrum(x)
                expected = 2 * full[:n // 2 + 1]
                expected[0] = full[0]
                if n % 2 == 0:
                    expected[-1] = full[n // 2]
                np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_simulation_is_reproducible_and_peaks_match_theory(self):
        first, second = simulation_records(), simulation_records()
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(len(a), FS * 2)
        for c in (1, 2, 3):
            f, amp = amplitude_spectrum(np.abs(hilbert(first[c])))
            target = RATIOS[c] * 30
            mask = np.abs(f - target) <= 5
            peak = f[mask][np.argmax(amp[mask])]
            self.assertLessEqual(abs(peak - target), .5)

    def test_cli_output_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "plots"
            main(["--simulation-only", "--out", str(out)])
            self.assertEqual({p.name for p in out.iterdir()},
                             {"time.png", "spectrum.png", "envelope.png"})
            for p in out.iterdir():
                with Image.open(p) as image:
                    self.assertGreater(image.width, 1000)
                    image.verify()
            before = (out / "spectrum.png").read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--simulation-only", "--out", str(out)])
            self.assertEqual((out / "spectrum.png").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
