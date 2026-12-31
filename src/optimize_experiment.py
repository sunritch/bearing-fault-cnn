"""Additive, configurable experiments; historical baseline remains untouched."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASSES = ("Normal", "Inner", "Outer", "Ball")
FOLDS = (
    ((0, 1), 2, 3),
    ((1, 2), 3, 0),
    ((2, 3), 0, 1),
    ((0, 3), 1, 2),
)
TEST_SEEDS = (101, 102, 103)
VAL_SEEDS = (5001, 5002, 5003)
NOISE_TYPES = ("white", "colored", "impulse")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def validate_fold(fold):
    train, val, test = fold
    if len(train) != 2 or set((*train, val, test)) != {0, 1, 2, 3}:
        raise ValueError("Each load must occur exactly once in a fold")


def add_noise(raw, snr, rng, kind="white"):
    """Added noise power, measured relative to each original window's power."""
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or not np.isfinite(snr):
        raise ValueError("Expected finite [N,L] windows and finite SNR")
    if kind not in NOISE_TYPES:
        raise ValueError(f"Unknown noise type: {kind}")
    z = rng.normal(size=x.shape)
    if kind == "colored":
        z = lfilter([1.], [1., -.85], z, axis=-1)
    elif kind == "impulse":
        # Sparse impulsive component plus a weak broadband background.
        z = .03 * z + rng.normal(size=x.shape) * (rng.random(x.shape) < .015)
    power = np.mean(x ** 2, axis=-1, keepdims=True)
    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError("Added SNR is undefined for zero-power or nonfinite windows")
    noise_power = np.mean(z ** 2, axis=-1, keepdims=True)
    y = x + z * np.sqrt(power / (10. ** (snr / 10.) * np.maximum(noise_power, 1e-30)))
    return y.astype(np.float32)


def augment(raw, rng, policy):
    if policy == "none":
        return raw
    x = raw.copy()
    selected = rng.random(len(x)) < .6
    if policy == "white":
        snr = rng.choice((20, 10, 5, 0), size=len(x), p=(.1/.6, .15/.6, .2/.6, .15/.6))
        for value in (20, 10, 5, 0):
            mask = selected & (snr == value)
            if mask.any():
                x[mask] = add_noise(x[mask], value, rng)
    elif policy == "mixed":
        # Continuous SNR and diverse noise families; only the training set.
        for i in np.flatnonzero(selected):
            x[i:i+1] = add_noise(x[i:i+1], rng.uniform(0, 20), rng, rng.choice(NOISE_TYPES))
    else:
        raise ValueError(f"Unknown augmentation policy: {policy}")
    return x


def load_records(root, normal_fs, fault_fs):
    from bearing_experiment import real
    records, manifest = {}, []
    for load in range(4):
        records[load] = real(root, [load], normal_fs, fault_fs, manifest, f"load_{load}")
    if len(manifest) != 16 or len({r[-1] for r in manifest}) != 16:
        raise ValueError("Expected 16 distinct selected signal channels")
    return records, manifest


def combine(records, loads):
    return (np.concatenate([records[k][0] for k in loads]),
            np.concatenate([records[k][1] for k in loads]),
            [item for k in loads for item in records[k][2]])


def verify_split(parts):
    seen_files = set()
    seen_windows = set()
    import hashlib
    for raw, y, provenance in parts:
        if raw.ndim != 2 or raw.shape[1] != 2048 or y.ndim != 1 or not len(raw) or len(raw) != len(y) or len(raw) != len(provenance):
            raise ValueError("Empty or inconsistent dataset split")
        if not np.issubdtype(y.dtype, np.integer) or set(np.unique(y)) != set(range(4)) or not np.isfinite(raw).all():
            raise ValueError("Each split must contain finite data from all four classes")
        if np.any(np.std(raw.astype(np.float64), axis=1) <= 0):
            raise ValueError("Constant window cannot support fault classification or SNR calculation")
        if len(set(provenance)) != len(provenance) or any(start < 0 for _, start in provenance):
            raise ValueError("Duplicate or invalid source window provenance")
        files = {file for file, _ in provenance}
        if seen_files & files:
            raise ValueError("Source record occurs in multiple splits")
        seen_files |= files
        # Across-split duplicates are rejected; identical windows within one
        # split are also rejected, rather than silently inflating metrics.
        for window in raw:
            digest = hashlib.sha256(np.ascontiguousarray(window).tobytes()).digest()
            if digest in seen_windows:
                raise ValueError("Duplicate raw window")
            seen_windows.add(digest)


def make_eval(raw, kinds, seeds):
    yield "clean", None, None, raw
    for kind in kinds:
        for snr in (20, 10, 5, 0):
            for seed in seeds:
                yield kind, snr, seed, add_noise(raw, snr, np.random.default_rng(seed), kind)


def measurement(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.ndim != 1 or pred.shape != y.shape or not y.size or not np.isin(y, range(4)).all() or not np.isin(pred, range(4)).all():
        raise ValueError("Expected equal-length one-dimensional class-label arrays")
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=range(4), average="macro", zero_division=0)),
            "correct": int(np.sum(y == pred)), "total": int(len(y)),
            "confusion": json.dumps(confusion_matrix(y, pred, labels=range(4)).tolist())}


def selection_conditions(selection):
    """Fixed validation conditions shared by every augmentation policy."""
    if selection == "clean":
        return ()
    if selection != "robust":
        raise ValueError(f"Unknown selection: {selection}")
    return tuple((kind, snr, seed) for kind in NOISE_TYPES for snr in (5, 0) for seed in VAL_SEEDS)


def resolve_device(torch, requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu")
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested)


def train_cnn(train, val, args, seed, out):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from bearing_experiment import model, norm

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(args.deterministic)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = args.deterministic
    device = resolve_device(torch, args.device)
    net = model().to(device)
    opt = (torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
           if args.optimizer == "adamw" else torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay))
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5, patience=3)
                 if args.scheduler else None)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    aug_rng = np.random.default_rng(seed + 500)
    ytrain = torch.from_numpy(np.asarray(train[1], dtype=np.int64))
    val_y = val[1]
    train_clean = torch.from_numpy(norm(train[0])[:, None, :])
    val_clean = torch.from_numpy(norm(val[0])[:, None, :])

    def loader(tensor):
        return DataLoader(TensorDataset(tensor, ytrain), batch_size=args.batch_size,
                          shuffle=True, generator=gen, pin_memory=device.type == "cuda")

    fixed_loader = loader(train_clean) if args.augmentation == "none" else None
    noise_val = []
    # The selection protocol must not depend on augmentation policy.
    for kind, snr, val_seed in selection_conditions(args.selection):
        x = add_noise(val[0], snr, np.random.default_rng(val_seed), kind)
        noise_val.append(torch.from_numpy(norm(x)[:, None, :]))

    def predict_tensor(tensor):
        net.eval()
        with torch.inference_mode():
            return np.concatenate([net(batch.to(device)).argmax(1).cpu().numpy()
                                   for batch in tensor.split(args.batch_size)])
    best_score, best_epoch, stale, state, history = -1., 0, 0, None, []
    for epoch in range(1, args.epochs + 1):
        net.train()
        batches = fixed_loader
        if batches is None:
            batches = loader(torch.from_numpy(norm(augment(train[0], aug_rng, args.augmentation))[:, None, :]))
        total = 0.
        for x, y in batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, seed {seed}")
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        pred = predict_tensor(val_clean)
        clean_acc = float(accuracy_score(val_y, pred))
        clean_f1 = float(f1_score(val_y, pred, labels=range(4), average="macro", zero_division=0))
        noisy_f1 = [float(f1_score(val_y, predict_tensor(t), labels=range(4),
                                  average="macro", zero_division=0)) for t in noise_val]
        noise_f1 = float(np.mean(noisy_f1)) if noisy_f1 else None
        score = .5 * clean_f1 + .5 * noise_f1 if noise_f1 is not None else clean_f1
        history.append(dict(epoch=epoch, train_loss=total/len(ytrain), val_accuracy=clean_acc,
                            val_macro_f1=clean_f1, val_noise_macro_f1=noise_f1,
                            selection_score=score, lr=opt.param_groups[0]["lr"]))
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
        if scheduler:
            scheduler.step(score)
        if args.patience and stale >= args.patience:
            break
    net.load_state_dict(state)
    torch.save(state, out / "cnn.pt")
    write_csv(out / "history.csv", list(history[0]), history)
    write_json(out / "checkpoint.json", dict(seed=seed, device=str(device), torch=torch.__version__,
                  best_epoch=best_epoch, best_selection_score=best_score, selection=args.selection,
                  parameters=sum(p.numel() for p in net.parameters()),
                  target_fs=12000, window=2048, classes=CLASSES))
    return out / "cnn.pt"


def load_predictor(path, args):
    """Reload a trusted state dict and keep only one evaluation model resident."""
    import torch
    from bearing_experiment import model, norm
    device = resolve_device(torch, args.device)
    net = model().to(device)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()

    def predict(raw):
        tensor = torch.from_numpy(norm(raw)[:, None, :])
        with torch.inference_mode():
            return np.concatenate([net(batch.to(device)).argmax(1).cpu().numpy()
                                   for batch in tensor.split(args.batch_size)])
    return predict


def run(args):
    if args.deterministic and args.device in ("auto", "cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import joblib
    from bearing_experiment import features
    torch.set_num_threads(args.threads)
    device = resolve_device(torch, args.device)
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError(f"Output directory must be empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    records, manifest = load_records(args.data, args.normal_fs, args.fault_fs)
    columns = ["split", "file", "label", "load", "key", "source_fs", "raw_points",
               "resampled_points", "windows", "rpm", "rpm_source", "file_sha256", "channel_sha256"]
    write_csv(args.out / "source_manifest.csv", columns, [dict(zip(columns, row)) for row in manifest])
    folds = FOLDS if args.all_loads else (FOLDS[0],)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.out / "config.json", dict(config, folds=folds, python=platform.python_version(),
               numpy=np.__version__, torch=torch.__version__, actual_device=str(device), val_noise_seeds=VAL_SEEDS,
               test_noise_seeds=TEST_SEEDS, note="Exploratory CWRU same-bearing cross-load tests"))
    rows = []
    fields = ["fold", "method", "train_seed", "noise", "snr_db", "noise_seed",
              "accuracy", "macro_f1", "correct", "total", "confusion"]
    plans = []
    # Phase 1: train/select every fold and seed; never evaluate test scores here.
    for index, fold in enumerate(folds):
        validate_fold(fold)
        train_loads, val_load, test_load = fold
        train, val, test = (combine(records, train_loads), combine(records, (val_load,)),
                            combine(records, (test_load,)))
        verify_split((train, val, test))
        folder = args.out / f"fold_{index}"
        folder.mkdir()
        write_json(folder / "split.json", {"train": train_loads, "val": val_load, "test": test_load,
                   "counts": {s: np.bincount(d[1], minlength=4).tolist()
                              for s, d in zip(("train", "val", "test"), (train, val, test))}})
        # SVM trains once per fold; hyperparameter selection uses validation only.
        ft, fv = features(train[0]), features(val[0])
        candidates = []
        for c in (1, 10, 100):
            svm = make_pipeline(StandardScaler(), SVC(C=c, gamma="scale", class_weight="balanced"))
            svm.fit(ft, train[1])
            candidates.append((f1_score(val[1], svm.predict(fv), labels=range(4), average="macro",
                                        zero_division=0), c, svm))
        _, c, svm = max(candidates, key=lambda t: (t[0], -t[1]))
        joblib.dump(svm, folder / "svm.joblib")
        write_json(folder / "svm_selection.json", {"selected_C": c,
                   "candidates": [{"C": t[1], "val_macro_f1": float(t[0])} for t in candidates]})
        checkpoints = []
        for seed in args.seeds:
            seed_dir = folder / f"seed_{seed}"
            seed_dir.mkdir()
            checkpoints.append((seed, train_cnn(train, val, args, seed, seed_dir)))
        plans.append((index, folder, test, checkpoints))
        print(f"Trained fold {index}: train={train_loads}, val={val_load}", flush=True)

    # Phase 2: only after every checkpoint is frozen, start test evaluation.
    # Recreate the same noise for each model; never retain all GPU models.
    for index, folder, test, checkpoints in plans:
        svm = joblib.load(folder / "svm.joblib")
        for kind, snr, noise_seed, raw in make_eval(test[0], args.test_noise, TEST_SEEDS):
            base = dict(fold=index, noise=kind, snr_db=snr, noise_seed=noise_seed)
            rows.append(dict(base, method="SVM", train_seed="",
                             **measurement(test[1], svm.predict(features(raw)))))
        for seed, path in checkpoints:
            predict = load_predictor(path, args)
            for kind, snr, noise_seed, raw in make_eval(test[0], args.test_noise, TEST_SEEDS):
                base = dict(fold=index, noise=kind, snr_db=snr, noise_seed=noise_seed)
                rows.append(dict(base, method="CNN", train_seed=seed,
                                 **measurement(test[1], predict(raw))))
            del predict
        write_csv(args.out / "metrics.csv", fields, rows)
        print(f"Evaluated fold {index}", flush=True)
    # Summarize training-seed variation separately from noise-seed variation:
    # first average noise repeats for each trained model, then summarize models.
    summary = summarize(rows)
    write_csv(args.out / "summary.csv", list(summary[0]), summary)


def summarize(rows):
    from collections import defaultdict
    per_model = defaultdict(list)
    for r in rows:
        key = (r["fold"], r["method"], r["noise"], r["snr_db"], r["train_seed"])
        per_model[key].append([r["accuracy"], r["macro_f1"]])
    groups = defaultdict(list)
    for key, values in per_model.items():
        values = np.asarray(values)
        groups[key[:-1]].append((values.mean(axis=0),
                                 values.std(axis=0, ddof=1) if len(values) > 1 else None, len(values)))
    result = []
    for (fold, method, kind, snr), values in groups.items():
        v = np.asarray([item[0] for item in values])
        noise_sds = [item[1] for item in values if item[1] is not None]
        noise_sd = np.mean(noise_sds, axis=0) if noise_sds else [None, None]
        avg = v.mean(axis=0)
        sd = v.std(axis=0, ddof=1) if len(v) > 1 else [None, None]
        result.append(dict(fold=fold, method=method, noise=kind, snr_db=snr, models=len(v),
                           accuracy_mean=avg[0], accuracy_train_seed_sd=sd[0],
                           accuracy_mean_within_model_noise_sd=noise_sd[0],
                           macro_f1_mean=avg[1], macro_f1_train_seed_sd=sd[1],
                           macro_f1_mean_within_model_noise_sd=noise_sd[1],
                           noise_repeats_per_model=values[0][2]))
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 52, 62, 72, 82])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=None,
                   help="default: 0 for Adam, 1e-4 for AdamW")
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    p.add_argument("--scheduler", action="store_true")
    p.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    p.add_argument("--augmentation", choices=["none", "white", "mixed"], default="none")
    p.add_argument("--selection", choices=["clean", "robust"], default="clean",
                   help="shared validation selection protocol, independent of augmentation")
    p.add_argument("--test-noise", nargs="+", choices=NOISE_TYPES, default=list(NOISE_TYPES))
    p.add_argument("--all-loads", action="store_true")
    p.add_argument("--normal-fs", type=int, choices=[12000, 48000], default=48000)
    p.add_argument("--fault-fs", type=int, choices=[12000, 48000], default=48000)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args(argv)
    if min(a.epochs, a.batch_size, a.threads) < 1 or a.patience < 0:
        p.error("epochs, batch-size and threads must be positive; patience nonnegative")
    if a.weight_decay is None:
        a.weight_decay = 1e-4 if a.optimizer == "adamw" else 0.
    if not np.isfinite(a.lr) or a.lr <= 0 or not np.isfinite(a.weight_decay) or a.weight_decay < 0:
        p.error("lr must be positive and weight-decay nonnegative")
    if len(set(a.seeds)) != len(a.seeds) or any(s < 0 or s >= 2**32 - 500 for s in a.seeds):
        p.error("seeds must be unique and in [0, 2**32-500)")
    if len(set(a.test_noise)) != len(a.test_noise):
        p.error("duplicate test noise types")
    return a


if __name__ == "__main__":
    run(parse_args())
