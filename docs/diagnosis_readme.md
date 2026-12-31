# Phase 2 — Verified bearing diagnosis and reproduction

The verified extension adds experiment and audit programs while retaining the
Phase 1 baseline source, requirements, Python version and historical results.
The original extension was based on commit
`6a8806a5cb61ba1085730e53a0e6d424fb97a697`. The repository includes archived
plots, CSV files, classification reports, configurations and verification logs.
Raw MAT records, NPZ arrays and CNN/SVM weights are deliberately excluded; the
commands below download or regenerate them.

## Environment

Use a separate Python 3.12 CPU environment to avoid changing the original
Python 3.11 environment and `requirements.txt`.

```bash
uv venv --python 3.12 .venv-diagnosis
uv pip install --python .venv-diagnosis/bin/python -r requirements-reproduction.txt
uv pip install --python .venv-diagnosis/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
```

On Windows, replace `.venv-diagnosis/bin/python` with
`.venv-diagnosis/Scripts/python.exe`. If the exact CPU package is unavailable
for your platform, use the supported ranges in `requirements-diagnosis.txt`
and the PyTorch build appropriate to your platform. Byte-for-byte reproduction
of the archived results is not guaranteed in a different environment.

## Reproduction

Run from the repository root with the dedicated interpreter (Linux/macOS):

```bash
.venv-diagnosis/bin/python src/download_cwru.py --data data
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru --prepare-only
.venv-diagnosis/bin/python src/bearing_experiment.py --mode sim
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru --augment-noise
.venv-diagnosis/bin/python src/audit_experiments.py
.venv-diagnosis/bin/python src/analyze_results.py
```

The download program validates and reuses existing MAT files in `data/`;
back up or remove a damaged file before retrying.

The default output locations are `prepared_diagnosis/` and
`results/reproduced/`; these do not overwrite the tracked archives.
If an output directory is already nonempty, use a different `--out` path
and pass the corresponding `--prepared` and `--models-root` paths to the
audit program. Keep its three run subdirectories named `sim`, `cwru` and
`cwru_noise_augmented`. For `src/analyze_results.py`, pass the matching
`--prepared` and `--results` options instead. The audit requires the 16 original records, the main
preprocessing protocol, and the original experiment version and seeds.
Numerical differences between environments can fail strict comparisons
without necessarily invalidating a newly trained model.

The audit compares newly generated weights and predictions with tracked
historical CSV/JSON evidence. To verify only the prepared data, run the
following command after preprocessing to the default `prepared_diagnosis/`
path (this small checker assumes that fixed path):

```bash
.venv-diagnosis/bin/python src/verify_prepared.py
```

The main protocol assumes 48 kHz for the normal baseline. The 12 kHz sensitivity
experiment is archived separately in `results/sampling_rate_sensitivity/`.
Model accuracy cannot determine the true acquisition sampling rate.

Reproduce the sensitivity experiment:

```bash
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru --normal-fs 12000 --out results/reproduced/sampling_rate_sensitivity
```

Generate simulation plots:

```bash
.venv-diagnosis/bin/python src/bearing_experiment.py --mode plot --out results/reproduced/plot
```

## Course-design figure reproduction

The standalone plotting program reproduces the report's three simulation
panels, the archived 3 HP envelope panel, training curves and technical block
diagrams. It does not train models, invent measurements, or change the
archived CSV/JSON/PNG evidence.

```bash
.venv-diagnosis/bin/python src/plot_report_figures.py --out results/local/report_figures
```

| Report figure | Local output |
| --- | --- |
| 2-1: simulated time-domain waveforms | `time.png` |
| 2-2: ordinary FFT amplitude spectra | `spectrum.png` |
| 2-3: Hilbert envelope spectra | `envelope.png` |
| 2-4: CWRU 3 HP envelope spectra | `real_envelope.png` |
| 3-1: preprocessing flow | `preprocess.png` |
| 4-1: CNN structure | `network.png` |
| 5-3: training and validation curves | `learning.png` |

All three simulated panels share the same deterministic 2 s records (seed 7,
1800 r/min, 5 dB, 12 kHz); the time-domain view shows the first 2048 samples.
The ordinary and envelope spectra use a Hann window and a single-sided FFT,
with 0.5 Hz bin spacing. Simulated amplitude is in arbitrary units. The
real-data composite preserves the archived plots and uses RPM values from
the archived frequency-check CSV; the source amplitude is not independently
calibrated. Training curves use the archived `history.csv` files only.
Other classification and robustness figures already exist in the tracked
experiment archives.

To reproduce only the simulated panels, with no archived inputs:

```bash
.venv-diagnosis/bin/python src/plot_report_figures.py --simulation-only --out results/local/report_simulation
```

Use a new or empty output directory. `--results` selects a different archive
root if needed. The default `results/local/` output is intentionally ignored.

## Archived evidence and documentation

- [Phase 1–2 technical report](stage_report.md): methods, literature notes and results.
- `cwru_download_manifest.csv`: official MAT URLs and local file names.
- `cwru_verified_downloads.csv` and `cwru_preprocessing_manifest.csv`: archived file/channel hashes,
  record provenance and split information.
- `final_audit.txt`: recorded independent audit output.
- `results/sim/`, `results/cwru/`, `results/cwru_noise_augmented/` and
  `results/sampling_rate_sensitivity/`: archived experiment evidence.
- `results/cwru_robustness_comparison.png`: baseline CNN, SVM and augmented CNN comparison.
- [Phase 3 optimization](optimization.md): current multi-seed runner and older optimization archives.
- [Version control and artifact policy](version_control.md): tracked and local files.

Baseline and augmented accuracy values apply only to the stated CWRU
cross-load protocol, not generalization to new bearing specimens. Augmentation
was explored after the baseline had been observed, so it is not a new blind test.
