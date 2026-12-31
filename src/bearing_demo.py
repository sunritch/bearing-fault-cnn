"""
Four-class rolling bearing fault diagnosis using a 1D-CNN (Phase 1 baseline).

Modes:
  - plot : Generate simulated time waveforms and envelope spectra (signals.png)
  - sim  : Train and evaluate on synthetic signals (independent seeds 10/20/30)
  - cwru : Train and evaluate on CWRU data split by load (0/1 HP train, 2 HP val, 3 HP test)

Usage:
  uv run python src/bearing_demo.py --mode plot --out results/reproduced/plot_sim
  uv run python src/bearing_demo.py --mode sim --epochs 20 --out results/reproduced/sim_cnn
  uv run python src/bearing_demo.py --mode cwru --data data --epochs 20 --out results/reproduced/cwru_cnn
"""
import argparse
import copy
import random
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert, resample_poly
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 12000
L = 2048
NAMES = ["Normal", "Inner", "Outer", "Ball"]

# The official CWRU Normal_2.mat (99.mat) contains both X098_DE_time and
# X099_DE_time. X098_DE_time belongs to Normal_1.mat (1 HP), so explicitly
# select X099_DE_time to prevent train/validation data leakage.
KEY_OVERRIDES = {
    "Normal_2.mat": "X099_DE_time",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def simulate(label: int, rng: np.random.Generator, snr: float = 5.0) -> np.ndarray:
    t = np.arange(L) / FS
    fr = rng.uniform(28.8, 30.0)
    x = 0.08 * np.sin(2 * np.pi * fr * t + rng.uniform(0, 2 * np.pi))
    if label:
        rate = fr * [0, 5.4152, 3.5848, 4.7135][label]
        u = np.arange(int(0.035 * FS)) / FS
        h = np.exp(-rng.uniform(180, 360) * u) * np.sin(
            2 * np.pi * rng.uniform(2200, 3200) * u
        )
        for tk in np.arange(rng.uniform(0, 1 / rate), t[-1], 1 / rate):
            tk += rng.normal(0, 0.00015)
            j = int(round(tk * FS))
            if not 0 <= j < L:
                continue
            amp = rng.uniform(0.7, 1.3)
            if label in (1, 3):
                fm = fr if label == 1 else 0.39828 * fr
                amp *= 1 + 0.65 * np.cos(2 * np.pi * fm * tk)
            m = min(len(h), L - j)
            x[j : j + m] += amp * h[:m]
    noise = rng.normal(size=L)
    noise *= np.sqrt(np.mean(x * x) / (10 ** (snr / 10) * np.mean(noise ** 2)))
    return (x + noise).astype(np.float32)


def plot_signals(out: Path):
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(4, 2, figsize=(9, 6.8))
    colors = ["#1E3A5F", "#C0392B", "#2E7D32", "#D97706"]
    for c, name in enumerate(NAMES):
        x = simulate(c, rng, snr=5.0)
        env = np.abs(hilbert(x))
        f = np.fft.rfftfreq(L, 1 / FS)
        spec = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(L)))
        ax[c, 0].plot(np.arange(L) / FS, x, lw=0.65, color=colors[c])
        ax[c, 0].set_ylabel(name, fontweight="bold")
        ax[c, 1].plot(f, spec, lw=0.85, color=colors[c])
        ax[c, 1].set_xlim(0, 450)
    ax[0, 0].set_title("Time waveform")
    ax[0, 1].set_title("Envelope spectrum")
    ax[-1, 0].set_xlabel("Time (s)")
    ax[-1, 1].set_xlabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out / "signals.png", dpi=150)
    plt.close(fig)


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def sim_split(seed: int, n_per_class: int):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for c in range(4):
        for _ in range(n_per_class):
            x.append(normalize(simulate(c, rng, snr=float(rng.uniform(0, 12)))))
            y.append(c)
    return np.asarray(x)[:, None, :], np.asarray(y, dtype=np.int64)


def cwru_split(root: Path, loads):
    x, y = [], []
    for load in loads:
        for c, name in enumerate(NAMES):
            path = root / f"{name}_{load}.mat"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing file: {path} (download and rename all 16 CWRU .mat files first)"
                )
            mat = loadmat(path)
            if path.name in KEY_OVERRIDES and KEY_OVERRIDES[path.name] in mat:
                key = KEY_OVERRIDES[path.name]
            else:
                keys = [k for k in mat if k.endswith("_DE_time")]
                if len(keys) != 1:
                    raise ValueError(f"{path}: expected exactly 1 DE_time field, got {keys}")
                key = keys[0]
            raw = np.asarray(mat[key], dtype=np.float64).ravel()
            if not np.isfinite(raw).all():
                raise ValueError(f"{path}: detected NaN or Inf values")
            sig = resample_poly(raw, 1, 4)  # Anti-aliasing downsample: 48 kHz -> 12 kHz
            windows = [normalize(sig[i : i + L]) for i in range(0, len(sig) - L + 1, L)]
            if not windows:
                raise ValueError(f"{path}: insufficient signal length")
            x.extend(windows)
            y.extend([c] * len(windows))
    return np.asarray(x)[:, None, :], np.asarray(y, dtype=np.int64)


def build_model():
    from torch import nn

    def block(a: int, b: int, k: int, stride: int):
        return nn.Sequential(
            nn.Conv1d(a, b, k, stride=stride, padding=k // 2),
            nn.BatchNorm1d(b),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

    return nn.Sequential(
        block(1, 16, 63, 4),
        block(16, 32, 7, 1),
        block(32, 64, 5, 1),
        nn.AdaptiveAvgPool1d(8),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(512, 4),
    )


def train(args):
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.metrics import classification_report, ConfusionMatrixDisplay

    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    if args.mode == "sim":
        tr, va, te = sim_split(10, 240), sim_split(20, 60), sim_split(30, 60)
    else:
        tr = cwru_split(args.data, [0, 1])
        va = cwru_split(args.data, [2])
        te = cwru_split(args.data, [3])

    def loader(data, shuffle: bool = False):
        x, y = data
        return DataLoader(
            TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
            batch_size=args.batch_size,
            shuffle=shuffle,
        )

    model = build_model()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"1D-CNN trainable parameters: {n_params:,}")
    print(f"Split sizes | train={len(tr[1])}, val={len(va[1])}, test={len(te[1])}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    def evaluate(data):
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in loader(data):
                ys.extend(y.tolist())
                ps.extend(model(x).argmax(1).tolist())
        return np.asarray(ys), np.asarray(ps)

    best, state = -1.0, None
    history = []
    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in loader(tr, shuffle=True):
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        y_va, p_va = evaluate(va)
        acc = float(np.mean(y_va == p_va))
        train_loss = total / len(tr[1])
        history.append((ep + 1, train_loss, acc))
        if acc > best:
            best, state = acc, copy.deepcopy(model.state_dict())
        print(f"Epoch {ep + 1:02d}/{args.epochs}: loss={train_loss:.4f}, val_acc={acc:.4f}")

    model.load_state_dict(state)
    y_te, p_te = evaluate(te)
    report = classification_report(
        y_te, p_te, labels=range(4), target_names=NAMES, digits=4, zero_division=0
    )
    print(report)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.txt").write_text(report, encoding="utf-8")
    torch.save(model.state_dict(), args.out / "cnn.pt")
    np.savetxt(
        args.out / "history.csv",
        history,
        delimiter=",",
        header="epoch,train_loss,val_accuracy",
        comments="",
    )

    ConfusionMatrixDisplay.from_predictions(
        y_te, p_te, labels=range(4), display_labels=NAMES, cmap="Blues"
    )
    plt.tight_layout()
    plt.savefig(args.out / "confusion.png", dpi=150)
    plt.close()

    h = np.asarray(history)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(h[:, 0], h[:, 1])
    ax[0].set_title("Training loss")
    ax[1].plot(h[:, 0], h[:, 2])
    ax[1].set_title("Validation accuracy")
    for a in ax:
        a.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(args.out / "learning.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="1D-CNN bearing fault diagnosis simulation and training")
    p.add_argument("--mode", choices=["sim", "cwru", "plot"], default="sim")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, help="New or empty output directory (default: results/local/legacy_<mode>)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be a positive integer")
    if args.out is None:
        args.out = Path("results/local") / f"legacy_{args.mode}"
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error(f"Output directory must be empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    plot_signals(args.out)
    if args.mode != "plot":
        train(args)
