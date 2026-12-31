# Independent optimization experiments

This additive extension targets the repository layout at commit 8f1036a.
It does not replace the existing `src/bearing_experiment.py`, historical
results, audit scripts, or model architecture. It reuses the verified
`real`, `norm`, `features` and `model` functions with their existing
signatures. The new results are exploratory and are not the old audits.

## Setup

Follow the repository's existing verified CPU reproduction environment and
download the 16 documented CWRU MAT files. No new runtime dependency is
introduced. Run from the repository root.

```sh
uv run python -m unittest discover -s tests -v
uv run python src/optimize_experiment.py --help
```

## Recommended controlled experiment

Run all comparisons using the same data, seeds, folds, selection protocol and test noise
conditions. The default selection protocol is clean validation Macro-F1 for every augmentation policy.
To test robust validation selection instead, pass `--selection robust` to **every** compared run. Output directories must be new or empty.

```sh
# New experiment baseline: default model, Adam and no augmentation.
uv run python src/optimize_experiment.py --out results/opt_baseline

# Change one factor: white training noise.
uv run python src/optimize_experiment.py --augmentation white --out results/opt_white

# Change one factor: diverse training noise.
uv run python src/optimize_experiment.py --augmentation mixed --out results/opt_mixed

# Candidate optimizer/scheduler experiment: multiple factors change here.
uv run python src/optimize_experiment.py --augmentation mixed --optimizer adamw --scheduler --patience 10 --epochs 40 --out results/opt_adamw

# Cross-load exploration (four folds and five training seeds each).
uv run python src/optimize_experiment.py --all-loads --augmentation mixed --out results/opt_cross_load

# Run a small local smoke experiment when MAT files and torch are available.
uv run python src/optimize_experiment.py --seeds 42 --epochs 1 --test-noise white --out results/opt_smoke
```

To isolate AdamW from scheduler/epoch budget effects, use additional runs
with only one change at a time, then compare the pre-specified settings on
unobserved data. The commands above are candidate experiments, not claims of
performance improvement. CPU is the default; `--device auto` or
`--device cuda` is optional. Explicit CUDA is rejected early if unavailable;
for deterministic CUDA runs the runner sets CUBLAS_WORKSPACE_CONFIG before
importing PyTorch, unless already set. CUDA behavior is platform-dependent.
Adam defaults to zero weight decay; AdamW defaults to 1e-4. Explicit
`--weight-decay` is respected by either optimizer.

## Outputs

* `config.json` and `source_manifest.csv`: parameters, selected channels,
  source hash, sample-rate assumptions, seeds, and split definitions
* `fold_N/split.json`: load membership and class counts
* `fold_N/seed_*/history.csv`, `cnn.pt` and `checkpoint.json`: validation
  history, best CPU state dict and metadata
* `fold_N/svm.joblib` and `svm_selection.json`: one SVM per fold, selected
  on validation Macro-F1 (trusted local serialized files only)
* `metrics.csv`: per-model, per-condition, per-noise-seed accuracy,
  Macro-F1, correct/total and confusion matrix
* `summary.csv`: within-fold means and sample SD across trained CNN seeds.
  Each model's three noise repetitions are averaged first; one-model training-seed SD is
  left blank. Separately, mean within-model noise SD is the arithmetic mean of each
  model's sample SD across noise repetitions (blank for clean). The SVM is not mislabeled
  as five independent trainings.

## Protocol and limitations

The baseline architecture is unchanged. The new runner selects CNN weights
on clean validation Macro-F1 (default), or with `--selection robust` on a
50/50 weighting of clean and noisy validation Macro-F1. Robust validation
uses the same three noise families, 5/0 dB conditions and independent fixed
noise seeds for all augmentation policies, including no augmentation.
All fold/seed checkpoints and SVMs are finalized before any test score is
computed. Checkpoints are reloaded one at a time for evaluation, rather than
keeping an entire ensemble resident on the GPU.
This differs from the old runner's selection protocol; new and historical
results are not interchangeable. It trains each SVM only once per fold,
caches raw records and clean normalized tensors, and supports deterministic
multi-seed CNN training with optional AdamW, scheduler and early stopping.
Noise is added before per-window normalization and is relative to original
window power; mixed noise contains white, AR(1)-colored and sparse impulse
noise, not measured industrial noise.

All train/validation/test sets are disjoint by original source record; exact
duplicate windows are rejected. Four rotated folds still use the same CWRU
bearing specimens. This is exploratory within-dataset cross-load assessment,
not generalization to unseen bearings or a new blind test. Do not use fold
test scores for hyperparameter tuning. Obtain additional separately held-out
bearing specimens or data sets for final confirmation. The normal-data
sampling rate remains a documented assumption (default 48 kHz); the
`--normal-fs 12000` sensitivity run is not a method for choosing the true rate.

## Verification

The standard-library unittest suite includes deterministic noise, selection
protocol, input validation, statistics, and a full four-fold orchestration
test (uses real scikit-learn SVM and simulated inputs; CNN is a test double).
When the original source and PyTorch are present, it additionally tests
the original MAT reader with generated fixtures and a one-epoch checkpoint
round-trip using the original CNN. These checks are not a real-data
performance benchmark.
