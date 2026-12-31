# Rolling Bearing Fault Diagnosis with 1D-CNN

Four-class rolling bearing fault diagnosis (**Normal**, **Inner**, **Outer**, **Ball**) using a lightweight 1D Convolutional Neural Network (17,220 trainable parameters) on the Case Western Reserve University (CWRU) drive-end vibration dataset.

## Project Structure

```text
bearing-fault-cnn/
├── src/
│   ├── prepare_cwru.py         # Legacy preprocessing and load-based split
│   ├── bearing_demo.py         # Phase 1 baseline simulation and training
│   ├── bearing_experiment.py   # Verified simulation, CNN/SVM and noise evaluation
│   ├── plot_report_figures.py  # Course-design plots, including ordinary FFT spectra
│   ├── download_cwru.py        # Official CWRU download manifest
│   ├── verify_prepared.py      # Preprocessed data verification
│   ├── audit_experiments.py    # Historical experiment audit
│   ├── analyze_results.py      # Experiment result analysis
│   └── optimize_experiment.py  # V2: multi-seed and cross-load experiments
├── tests/
│   ├── test_optimize_experiment.py
│   ├── test_legacy_output_policy.py
│   └── test_report_figures.py
├── docs/
│   ├── diagnosis_readme.md     # Verified reproduction instructions
│   ├── stage_report.md         # Phase 1–2 technical report
│   ├── optimization.md        # V2 experiment protocol and archive provenance
│   └── version_control.md     # Source and artifact retention policy
├── data/                       # (Not committed) 16 raw CWRU MAT files
├── prepared_cwru/              # Manifest CSV; preprocessed NPZ files ignored
├── results/                    # Historical and selected new experiment outputs
├── .python-version
├── requirements.txt
├── requirements-diagnosis.txt
├── requirements-reproduction.txt
└── .gitignore
```

## Research Phases

- Phase 1 — Mechanism analysis, signal simulation, dataset preparation and initial CNN baseline.
- Phase 2 — Verified CNN/SVM comparisons, robustness, noise augmentation and independent audit.
- Phase 3 — Multi-seed optimization, rotated load splits and controlled noise protocols.

These phases describe research tasks, not calendar deadlines. The Phase 1 baseline, Phase 2 audit and Phase 3 archives use different experimental protocols.

## 1. Environment Setup (with `uv`)

For Phase 2 and Phase 3, use the separate CPU environment described in [the reproduction guide](docs/diagnosis_readme.md). The following environment is retained for historical Phase 1 reproduction. The pinned `requirements.txt` includes platform-specific CUDA packages and may not install on every operating system. Make sure [`uv`](https://docs.astral.sh/uv/) is installed, then clone the repository:

```bash
git clone https://github.com/sunritch/bearing-fault-cnn.git
cd bearing-fault-cnn

uv venv
uv pip install -r requirements.txt
```

Verify the environment points to this project's `.venv`:

```bash
uv run python -c "import sys, torch; print(sys.executable, torch.__version__)"
```

## 2. Dataset Preparation (CWRU Drive End)

Raw `.mat` files are not included in this repository. Download the 16 required files (`0.007"` fault diameter, outer race centered at `@6:00`, loads `0 / 1 / 2 / 3 HP`) into `data/`:

| Class (Label) | Source Page | Files on Website | Saved As |
| :--- | :--- | :--- | :--- |
| Normal (0) | [Normal Baseline Data](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) | `Normal_0` ~ `Normal_3` | `Normal_0.mat` ~ `Normal_3.mat` |
| Inner (1) | [48k DE Fault Data](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) | `IR007_0` ~ `IR007_3` | `Inner_0.mat` ~ `Inner_3.mat` |
| Outer (2) | [48k DE Fault Data](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) | `OR007@6_0` ~ `OR007@6_3` | `Outer_0.mat` ~ `Outer_3.mat` |
| Ball (3) | [48k DE Fault Data](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) | `B007_0` ~ `B007_3` | `Ball_0.mat` ~ `Ball_3.mat` |

The fault records are from the official 48 kHz drive-end page. The normal
baseline's 48 kHz rate is an explicit assumption of the main protocol, not a
rate confirmed by the MAT metadata. See the stage report for the sensitivity
experiment using a 12 kHz normal baseline. The verified reader selects
`X099_DE_time` from `Normal_2.mat` to exclude the additional duplicate channel.

## 3. Phase 1 — Baseline Reproduction

Use a new or empty output directory for each invocation. The preprocessing
command creates a standalone dataset archive and manifest; the baseline CNN
reads and preprocesses MAT files independently, not the generated NPZ.
Without an explicit `--out`, preprocessing writes to `prepared_reproduce/`
and the baseline demo writes to `results/local/legacy_<mode>/`. Both locations
are ignored by Git, and nonempty output directories are rejected.

```bash
# 1. Inspect, anti-alias downsample (48 kHz -> 12 kHz), window (L=2048), normalize, and split
uv run python src/prepare_cwru.py --data data --out prepared_reproduce

# 2. Generate simulated vibration waveforms & Hilbert envelope spectra
uv run python src/bearing_demo.py --mode plot --out results/reproduced/plot_sim

# 3. Train & evaluate 1D-CNN on synthetic data
uv run python src/bearing_demo.py --mode sim --epochs 20 --out results/reproduced/sim_cnn

# 4. Train on CWRU 0/1 HP, validate on 2 HP, test on held-out 3 HP (same bearing set)
uv run python src/bearing_demo.py --mode cwru --data data --epochs 20 --out results/reproduced/cwru_cnn
```

## 4. Phase 1 — Historical Baseline Results (CWRU 3 HP Test Set)

| Class | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Normal | 1.0000 | 1.0000 | 1.0000 | 59 |
| Inner | 0.9365 | 1.0000 | 0.9672 | 59 |
| Outer | 1.0000 | 1.0000 | 1.0000 | 59 |
| Ball | 1.0000 | 0.9322 | 0.9649 | 59 |
| **Macro avg** | **0.9841** | **0.9831** | **0.9830** | **236** |

**Historical accuracy: 98.31% (232/236).**

> Only 4 errors occurred on the 236-sample 3 HP test set (all 4 were `Ball` misclassified as `Inner`). This split evaluates cross-load adaptation on the same faulty bearing set rather than generalization to unseen bearings.

## 5. Phase 2 — Verified Diagnosis and Robustness

The legacy scripts and result folders above are retained as the historical baseline.
The checked extension is described in [Diagnosis experiments and reproduction](docs/diagnosis_readme.md) and the [Phase 1–2 technical report](docs/stage_report.md).

Phase 2 entry point: `src/bearing_experiment.py`; the download script loads the tracked official list in `docs/cwru_download_manifest.csv`. All 16 MAT records use their documented drive-end channel, including X099_DE_time in Normal_2.mat. This extension includes sim/CWRU CNN and SVM, noise augmentation, fixed-model noise evaluation, sampling-rate sensitivity, and an end-to-end audit.

Reproducing the historical README with newer dependencies may give different results. For the checked experiment use its separate CPU environment and follow the reproduction instructions. The original 232/236 result above is a historical result, not the new audit.


To recreate the course-design figures (including the ordinary FFT spectrum)
from the simulation function and archived evidence, use:

```bash
python src/plot_report_figures.py --out results/local/report_figures
```

See [figure reproduction](docs/diagnosis_readme.md#course-design-figure-reproduction).

## 6. Phase 3 — Optimization Experiments (V2)

The V2 runner is included at `src/optimize_experiment.py`. It keeps the
17,220-parameter 1D-CNN and preserves the historical experiment results. It supports:

- Five default independent training seeds (42, 52, 62, 72, 82).
- Four load rotations with disjoint original records (`--all-loads`).
- White, colored and sparse-impulse noise; training policies `none`, `white`
  and `mixed`.
- Common validation selection rules across augmentation policies: clean
  Macro-F1 by default, or `--selection robust` for fixed clean/noisy validation.
- Optional AdamW, learning-rate scheduling, early stopping and CPU/CUDA
  device selection. SVM is trained once per fold.
- All models are selected and checkpointed before any test scores are computed.

### Setup and checks

Use the verified CPU reproduction environment in
[Diagnosis experiments and reproduction](docs/diagnosis_readme.md).
No new third-party dependency is required by V2. Activate that environment or
use its Python executable for the commands below; avoid mixing the legacy
environment with the verified one. Run from the repository root and verify
the interpreter before training:

```bash
python -c "import sys, torch; print(sys.executable, torch.__version__)"
python -m unittest discover -s tests -v
python src/optimize_experiment.py --help
```

After placing the 16 MAT files in `data/`, run a one-epoch smoke check.
The output directory must be new or empty.

```bash
python src/optimize_experiment.py --seeds 42 --epochs 1 --test-noise white --out results/local/opt_smoke
```

This smoke check is for execution and checkpoint verification, not a performance
benchmark. The local verification suite covers deterministic noise generation,
data isolation, original MAT reading with generated fixtures, experiment
orchestration and metrics. The real PyTorch checkpoint test requires PyTorch
and the original model code. A complete real-data run using the current V2
protocol must be verified separately before reporting current-protocol
accuracy values. Earlier optimization archives are recorded below.

### Controlled experiments

Run comparisons with the same seeds, load split, validation selection, epoch
budget and test conditions. Use new output directories for each run.

```bash
# No augmentation
python src/optimize_experiment.py --out results/local/opt_baseline

# White-noise augmentation
python src/optimize_experiment.py --augmentation white --out results/local/opt_white

# Mixed-noise augmentation
python src/optimize_experiment.py --augmentation mixed --out results/local/opt_mixed

# Four load rotations
python src/optimize_experiment.py --all-loads --augmentation mixed --out results/local/opt_cross_load
```

To compare robust validation selection, pass `--selection robust` to every
compared run. Change optimizer, scheduler or epoch count separately if the
goal is an ablation rather than a combined optimization. Full settings and
limitations are described in [V2 optimization protocol](docs/optimization.md).

### Output files and version control

| Output | Meaning |
| :--- | :--- |
| `config.json`, `source_manifest.csv` | Settings, seeds and source-record provenance |
| `fold_N/split.json` | Load allocation and class counts |
| `fold_N/seed_*/history.csv`, `checkpoint.json` | Learning curves as CSV and selection metadata |
| `fold_N/seed_*/cnn.pt`, `fold_N/svm.joblib` | Local model weights (ignored) |
| `metrics.csv` | Per-model accuracy, Macro-F1, noise seed and confusion matrix |
| `summary.csv` | Means, training-seed SD and within-model noise-seed SD |

Keep new runs in `results/local/` or `results/reproduced/` so they cannot
overwrite tracked evidence. Raw MAT data, NPZ files, weights, virtual
environments and smoke-check directories are ignored. Review and promote
formal CSV/JSON results and selected plots only after verification. See
[Version control and artifact policy](docs/version_control.md).

### Interpretation

The Phase 1 baseline, Phase 2 verified results and Phase 3 optimization
archives use different protocols and must be reported separately. The tracked
`opt_baseline`, `opt_mixed` and `opt_cross_load` archives predate the current
shared selection schema: their configurations omit `selection`, the Adam runs
record weight decay of 1e-4, and the cross-load run changes optimizer, epoch
budget and scheduling. See [archive provenance](docs/optimization.md#archived-optimization-runs).
They are exploratory evidence, not a verified controlled comparison of the
current V2 defaults. Rotated CWRU loads retain the same bearing specimens,
so they assess cross-load performance rather than unseen-bearing generalization.
Gaussian, colored and impulsive added noise are modeled perturbations, not
measured industrial noise; the normal baseline sampling-rate assumption
also remains a limitation. Do not use test scores to tune the models.
