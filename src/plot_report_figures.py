"""Reproduce course-design figures without retraining or changing archived results."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import hilbert
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

from bearing_experiment import FS, L, NAMES, RATIOS, amplitude_spectrum, simulate


def simulation_records():
    """Generate the same four 2 s, 1800 rpm, 5 dB records as the report."""
    rng = np.random.default_rng(7)
    return [simulate(c, rng, FS * 2, snr=5, fr=30) for c in range(len(NAMES))]


def plot_simulation(out):
    """Produce report Figures 2-1 through 2-3 from shared simulated records."""
    records = simulation_records()
    for kind, name in (
        ("time", "time.png"),
        ("spectrum", "spectrum.png"),
        ("envelope", "envelope.png"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.1), layout="constrained")
        try:
            for c, (x, ax) in enumerate(zip(records, axes.flat)):
                if kind == "time":
                    ax.plot(np.arange(L) / FS, x[:L], lw=.7, color="#225c8a")
                    ax.set(xlabel="Time (s)", ylabel="Amplitude (a.u.)",
                           xlim=(0, L / FS))
                elif kind == "spectrum":
                    freq, amp = amplitude_spectrum(x)
                    ax.plot(freq, amp, lw=.65, color="#225c8a")
                    ax.set(xlabel="Frequency (Hz)", ylabel="Amplitude (a.u.)",
                           xlim=(0, FS / 2))
                    ax.axvspan(2200, 3200, alpha=.14, color="#da8a36")
                else:
                    freq, amp = amplitude_spectrum(np.abs(hilbert(x)))
                    ax.plot(freq, amp, lw=.65, color="#225c8a")
                    ax.set(xlabel="Frequency (Hz)",
                           ylabel="Envelope amplitude (a.u.)", xlim=(0, 450))
                    if c:
                        ax.axvline(RATIOS[c] * 30, color="#ae4d21", ls="--", lw=1)
                ax.set_title(NAMES[c])
                ax.grid(alpha=.16)
            fig.savefig(out / name, dpi=230)
        finally:
            plt.close(fig)


def plot_archived_envelopes(results, out):
    """Arrange archived 3 HP envelope panels, preserving their original axes."""
    signals = results / "cwru" / "signals"
    with (signals / "frequency_check.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rpms = {row["class"]: float(row["rpm"]) for row in rows}
    if len(rows) != len(NAMES) or set(rpms) != set(NAMES):
        raise ValueError("Expected one archived frequency-check row per class")
    if not all(np.isfinite(rpm) and rpm > 0 for rpm in rpms.values()):
        raise ValueError("Archived RPM values must be finite and positive")
    # The archived images each contain a waveform on the left and an
    # envelope spectrum on the right. Keep the envelope panel and its scale.
    panels = []
    for name in NAMES:
        with Image.open(signals / f"{name}_signal.png") as image:
            w, h = image.size
            panels.append(image.convert("RGB").crop((int(w * .495), int(h * .196), w, h)))
    cell_w = max(880, max(panel.width for panel in panels))
    cell_h = max(525, max(panel.height + 45 for panel in panels))
    canvas = Image.new("RGB", (2 * cell_w, 2 * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(findfont("DejaVu Sans"), 28)
    for i, (name, panel) in enumerate(zip(NAMES, panels)):
        x, y = i % 2 * cell_w, i // 2 * cell_h
        canvas.paste(panel, (x, y + 45))
        draw.text((x + cell_w // 2, y + 12), f"{name} — {rpms[name]:.0f} r/min",
                  font=font, fill="black", anchor="mt")
    canvas.save(out / "real_envelope.png")


def plot_training_history(results, out):
    """Read real logged epochs, losses and validation accuracy, not test scores."""
    series = (
        ("sim", "Simulation CNN", "#265c95"),
        ("cwru", "CWRU baseline CNN", "#47915d"),
        ("cwru_noise_augmented", "CWRU noise-augmented CNN", "#c27428"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.05), layout="constrained")
    try:
        for directory, label, color in series:
            array = np.atleast_1d(np.genfromtxt(
                results / directory / "history.csv", delimiter=",", names=True))
            required = {"epoch", "train_loss", "val_accuracy"}
            if not required.issubset(array.dtype.names or ()):
                raise ValueError(f"{directory}: missing training history fields")
            if not len(array) or not all(np.isfinite(array[k]).all() for k in required):
                raise ValueError(f"{directory}: empty or nonfinite history")
            if np.any(np.diff(array["epoch"]) <= 0) or np.any(
                (array["val_accuracy"] < 0) | (array["val_accuracy"] > 1)
            ) or np.any(array["train_loss"] < 0):
                raise ValueError(f"{directory}: invalid history values")
            axes[0].plot(array["epoch"], array["train_loss"], label=label,
                         color=color, marker="o", ms=3, lw=1.4)
            axes[1].plot(array["epoch"], 100 * array["val_accuracy"], label=label,
                         color=color, marker="o", ms=3, lw=1.4)
        for ax, title, ylabel in zip(
            axes, ("Training loss", "Validation accuracy"),
            ("Cross-entropy loss (dimensionless)", "Accuracy (%)"),
        ):
            ax.set(xlabel="Epoch", ylabel=ylabel, title=title, xticks=[1, 5, 10, 15, 20])
            ax.grid(alpha=.18)
            ax.legend(fontsize=8, loc="best")
        # Preserve the original report scaling for the archived runs; include
        # lower values if the user explicitly supplies alternative run logs.
        lower = min(50, min(float(np.min(line.get_ydata())) for line in axes[1].lines))
        axes[1].set_ylim(lower, 102)
        fig.savefig(out / "learning.png", dpi=230)
    finally:
        plt.close(fig)


def flow_diagram(out, filename, labels, figsize):
    """Draw a six-stage serpentine block diagram with explicit arrows."""
    if len(labels) != 6:
        raise ValueError("Expected six stages")
    fig, ax = plt.subplots(figsize=figsize)
    try:
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        coords = [(.17, .75), (.5, .75), (.83, .75),
                  (.83, .25), (.5, .25), (.17, .25)]
        for (x, y), label in zip(coords, labels):
            ax.add_patch(FancyBboxPatch(
                (x - .143, y - .17), .286, .34,
                boxstyle="round,pad=0.004,rounding_size=0.01",
                facecolor="#f4f7fa", edgecolor="#25547b", lw=1.1))
            ax.text(x, y, label, ha="center", va="center",
                    fontsize=11, linespacing=1.2)
        for (x, y), (x2, y2) in zip(coords, coords[1:]):
            if y == y2:
                direction = 1 if x2 > x else -1
                start = (x + direction * .145, y)
                end = (x2 - direction * .145, y2)
            else:
                start, end = (x, y - .172), (x2, y2 + .172)
            ax.annotate("", end, start,
                        arrowprops=dict(arrowstyle="-|>", color="#25547b", lw=1.3))
        fig.savefig(out / filename, dpi=220, bbox_inches="tight", pad_inches=.08)
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"),
                        help="Root containing archived CWRU plots and training histories")
    parser.add_argument("--out", type=Path, default=Path("results/local/report_figures"),
                        help="New or empty output directory")
    parser.add_argument("--simulation-only", action="store_true",
                        help="Generate only the three simulated figures without archived results")
    args = parser.parse_args(argv)
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Output directory must be new or empty")
    if not args.simulation_only:
        required = [args.results / d / "history.csv" for d in (
            "sim", "cwru", "cwru_noise_augmented")]
        required.append(args.results / "cwru" / "signals" / "frequency_check.csv")
        required.extend(args.results / "cwru" / "signals" / f"{n}_signal.png" for n in NAMES)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            parser.error("Missing archived inputs: " + ", ".join(missing))
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9}):
        plot_simulation(args.out)
        if not args.simulation_only:
            plot_archived_envelopes(args.results, args.out)
            plot_training_history(args.results, args.out)
            flow_diagram(args.out, "preprocess.png", [
                "MAT files\nDE_time channel", "Group by load\nTrain / Val / Test",
                "Anti-aliasing\n48 → 12 kHz*", "Non-overlapping\n2048-point windows",
                "Per-window\nz-score", "CNN input\nB × 1 × 2048"], (10.4, 3.4))
            flow_diagram(args.out, "network.png", [
                "Input\n1 × 2048", "Conv1d / BN / ReLU / Pool\n16 × 256",
                "Conv1d / BN / ReLU / Pool\n32 × 128", "Conv1d / BN / ReLU / Pool\n64 × 64",
                "Adaptive AvgPool + Flatten\n64 × 8 → 512",
                "Dropout 0.2 / Linear\n4 logits"], (11.5, 3.5))


if __name__ == "__main__":
    main()
