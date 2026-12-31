"""
CWRU 48 kHz drive-end dataset inspection, anti-aliasing resampling, segmentation,
per-segment z-score normalization, and source-record separation by load.

Usage:
    uv run python src/prepare_cwru.py --data data --out prepared_reproduce

Prerequisites:
    Download all 16 .mat files listed in docs/cwru_download_manifest.csv and place them
    in data/ using the standardized filenames.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

FS_RAW = 48000
FS_TARGET = 12000
WINDOW_LEN = 2048
STRIDE = 2048  # Non-overlapping sliding window
NAMES = ["Normal", "Inner", "Outer", "Ball"]
LOADS_HP = [0, 1, 2, 3]
RPM_MAP = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
SPLIT_MAP = {0: "train", 1: "train", 2: "val", 3: "test"}

# The official CWRU Normal_2.mat (99.mat) contains both X098_DE_time and
# X099_DE_time. X098_DE_time belongs to Normal_1.mat (1 HP), so explicitly
# select X099_DE_time to prevent train/validation data leakage.
KEY_OVERRIDES = {
    "Normal_2.mat": "X099_DE_time",
}


def normalize_segment(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def inspect_and_load_mat(path: Path):
    mat = loadmat(path)
    if path.name in KEY_OVERRIDES and KEY_OVERRIDES[path.name] in mat:
        de_key = KEY_OVERRIDES[path.name]
    else:
        de_keys = [k for k in mat.keys() if k.endswith("_DE_time")]
        if len(de_keys) != 1:
            raise ValueError(f"{path}: expected exactly 1 *_DE_time field, found {de_keys}")
        de_key = de_keys[0]
    raw = np.asarray(mat[de_key], dtype=np.float64).ravel()
    if raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError(f"{path}: signal is empty or contains NaN/Inf values")
    return de_key, raw


def prepare(data_dir: Path, out_dir: Path):
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"Output directory must be empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": ([], []), "val": ([], []), "test": ([], [])}
    records = []

    missing = []
    for load in LOADS_HP:
        split_name = SPLIT_MAP[load]
        for label, name in enumerate(NAMES):
            filename = f"{name}_{load}.mat"
            path = data_dir / filename
            if not path.exists():
                missing.append(filename)
                continue
            de_key, raw = inspect_and_load_mat(path)
            sig_12k = resample_poly(raw, 1, 4)  # Anti-aliasing downsample: 48 kHz -> 12 kHz
            windows = [
                normalize_segment(sig_12k[i : i + WINDOW_LEN])
                for i in range(0, len(sig_12k) - WINDOW_LEN + 1, STRIDE)
            ]
            if not windows:
                raise ValueError(
                    f"{path}: resampled length {len(sig_12k)} is too short for window {WINDOW_LEN}"
                )
            splits[split_name][0].extend(windows)
            splits[split_name][1].extend([label] * len(windows))
            records.append(
                {
                    "filename": filename,
                    "class_name": name,
                    "label": label,
                    "load_hp": load,
                    "rpm_approx": RPM_MAP[load],
                    "split": split_name,
                    "de_key": de_key,
                    "raw_len_48k": int(raw.size),
                    "resampled_len_12k": int(sig_12k.size),
                    "duration_s": round(raw.size / FS_RAW, 3),
                    "num_windows_2048": len(windows),
                    "status": "OK",
                }
            )

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} file(s) in {data_dir}. Download and rename per manifest:\n"
            + ", ".join(missing)
        )

    manifest_path = out_dir / "dataset_manifest_processed.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    save_dict = {}
    print("=== CWRU Dataset Preprocessing & Split Summary ===")
    for split_name in ("train", "val", "test"):
        xs, ys = splits[split_name]
        x_arr = np.asarray(xs, dtype=np.float32)[:, None, :]
        y_arr = np.asarray(ys, dtype=np.int64)
        save_dict[f"x_{split_name}"] = x_arr
        save_dict[f"y_{split_name}"] = y_arr
        counts = [int((y_arr == c).sum()) for c in range(4)]
        print(f"{split_name:<5} | shape={str(x_arr.shape):<18} | class counts (N/I/O/B)={counts}")

    npz_path = out_dir / "cwru_splits.npz"
    np.savez_compressed(npz_path, **save_dict)
    print(f"Saved: {manifest_path}")
    print(f"Saved: {npz_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inspect, preprocess, and split CWRU .mat files by source record"
    )
    parser.add_argument("--data", type=Path, default=Path("data"), help="Raw .mat directory")
    parser.add_argument("--out", type=Path, default=Path("prepared_reproduce"), help="New or empty output directory (default: prepared_reproduce)")
    args = parser.parse_args()
    prepare(args.data, args.out)
