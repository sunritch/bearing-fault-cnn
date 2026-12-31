# Rolling Bearing Fault Diagnosis with 1D-CNN

Four-class rolling bearing fault diagnosis (**Normal**, **Inner**, **Outer**, **Ball**) using a lightweight 1D Convolutional Neural Network (17,220 trainable parameters) on the Case Western Reserve University (CWRU) drive-end vibration dataset.

## Project Structure

```text
bearing-fault-cnn/
├── src/
│   ├── prepare_cwru.py     # Inspect, resample (48->12 kHz), segment, normalize, and split by load
│   └── bearing_demo.py     # Signal simulation, 1D-CNN training, and evaluation
├── data/                   # (Not committed) 16 raw CWRU 48 kHz .mat files
├── prepared_cwru/          # (*.npz not committed) Preprocessed splits & manifest CSV
├── results/                # Experiment outputs (plots, history.csv, report.txt)
├── .python-version         # Python version pinned for uv
├── requirements.txt        # Python dependencies
└── .gitignore
```

## 1. Environment Setup (with `uv`)

Make sure [`uv`](https://docs.astral.sh/uv/) is installed, then clone the repository and recreate the environment:

```bash
git clone <your-repo-url>
cd bearing-fault-cnn

uv venv
uv pip install -r requirements.txt
```

Verify the environment points to this project's `.venv`:

```bash
uv run python -c "import sys, torch; print(sys.executable, torch.__version__)"
```

## 2. Dataset Preparation (CWRU 48 kHz Drive End)

Raw `.mat` files are not included in this repository. Download the 16 required files (`0.007"` fault diameter, outer race centered at `@6:00`, loads `0 / 1 / 2 / 3 HP`) into `data/`:

| Class (Label) | Source Page | Files on Website | Saved As |
| :--- | :--- | :--- | :--- |
| Normal (0) | [Normal Baseline Data](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) | `Normal_0` ~ `Normal_3` | `Normal_0.mat` ~ `Normal_3.mat` |
| Inner (1) | [48k DE Fault Data](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) | `IR007_0` ~ `IR007_3` | `Inner_0.mat` ~ `Inner_3.mat` |
| Outer (2) | [48k DE Fault Data](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) | `OR007@6_0` ~ `OR007@6_3` | `Outer_0.mat` ~ `Outer_3.mat` |
| Ball (3) | [48k DE Fault Data](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) | `B007_0` ~ `B007_3` | `Ball_0.mat` ~ `Ball_3.mat` |

## 3. Reproduce Week 1 Results

```bash
# 1. Inspect, anti-alias downsample (48 kHz -> 12 kHz), window (L=2048), normalize, and split
uv run python src/prepare_cwru.py --data data --out prepared_cwru

# 2. Generate simulated vibration waveforms & Hilbert envelope spectra
uv run python src/bearing_demo.py --mode plot --out results/plot_sim

# 3. Train & evaluate 1D-CNN on synthetic data
uv run python src/bearing_demo.py --mode sim --epochs 20 --out results/sim_cnn

# 4. Train on CWRU 0/1 HP, validate on 2 HP, test on independent 3 HP
uv run python src/bearing_demo.py --mode cwru --data data --epochs 20 --out results/cwru_cnn
```

## 4. Week 1 Baseline Result (CWRU 3 HP Test Set)

| Class | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Normal | 1.0000 | 1.0000 | 1.0000 | 59 |
| Inner | 0.9365 | 1.0000 | 0.9672 | 59 |
| Outer | 1.0000 | 1.0000 | 1.0000 | 59 |
| Ball | 1.0000 | 0.9322 | 0.9649 | 59 |
| **Accuracy / Macro avg** | **0.9841** | **0.9831** | **0.9830** | **236** |

> Only 4 errors occurred on the 236-sample 3 HP test set (all 4 were `Ball` misclassified as `Inner`). This split evaluates cross-load adaptation on the same faulty bearing set rather than generalization to unseen bearings.

## 5. Verified Bearing Diagnosis Experiments

The legacy scripts and result folders above are retained as the historical baseline.
The checked extension is described in [Diagnosis experiments and reproduction](docs/diagnosis_readme.md) and the [Chinese stage report](docs/stage_report.md).

New entry point: `src/bearing_experiment.py`; the download script loads the tracked official list in `docs/cwru_download_manifest.csv`. All 16 MAT records use their documented drive-end channel, including X099_DE_time in Normal_2.mat. This extension includes sim/CWRU CNN and SVM, noise augmentation, fixed-model noise evaluation, sampling-rate sensitivity, and an end-to-end audit.

Reproducing the historical README with newer dependencies may give different results. For the checked experiment use its separate CPU environment and follow the reproduction instructions. The original 232/236 result above is a historical result, not the new audit.
