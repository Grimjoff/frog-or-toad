"""Soft-voting ensemble: grid-search the model weights on the validation set.

    python -m frogtoad.ensemble
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import CLASSES  # noqa: E402
from .data import get_dataloaders  # noqa: E402
from .engine import balanced_accuracy, predict_probs  # noqa: E402
from .models import MODELS, load_model  # noqa: E402

ORDER = ["scratch", "convnext", "vit"]


def grid_search(probs: dict, labels: np.ndarray, step: float = 0.01):
    """Exhaustively search convex weight combinations (w_scratch + w_convnext + w_vit = 1)."""
    n = int(round(1 / step))
    best = dict(balanced=-1.0)
    for i in range(n + 1):
        for j in range(n + 1 - i):
            w = (i * step, j * step, (n - i - j) * step)
            mix = sum(wk * probs[name] for wk, name in zip(w, ORDER))
            overall, frog, toad, bal = balanced_accuracy(mix.argmax(1), labels)
            if bal > best["balanced"]:
                best = dict(weights=w, overall=overall, frog=frog, toad=toad, balanced=bal)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--output-dir", default="results")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, loaders = get_dataloaders(args.data_dir, pin_memory=device.type == "cuda")

    probs, labels = {}, None
    for name in ORDER:
        print(f"Predicting with {MODELS[name]['title']} ...")
        model = load_model(name, args.checkpoint_dir, device)
        probs[name], labels = predict_probs(model, loaders["val"], device)

    metrics = {name: balanced_accuracy(probs[name].argmax(1), labels) for name in ORDER}
    singles = {name: m[3] for name, m in metrics.items()}
    best = grid_search(probs, labels)

    for name in ORDER:
        _, frog, toad, bal = metrics[name]
        print(f"{MODELS[name]['title']:<15} balanced acc: {bal:.4f}  frog: {frog:.4f}  toad: {toad:.4f}")
    w = best["weights"]
    print(f"\nBest weights  scratch={w[0]:.2f}  convnext={w[1]:.2f}  vit={w[2]:.2f}")
    print(f"Ensemble      balanced acc: {best['balanced']:.4f}  overall acc: {best['overall']:.4f}  "
          f"frog: {best['frog']:.4f}  toad: {best['toad']:.4f}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ensemble.json").write_text(json.dumps(dict(single_models={n: dict(zip(("overall", "frog", "toad", "balanced"), m)) for n, m in metrics.items()}, ensemble=best), indent=2))

    labels_plot = [MODELS[n]["title"] for n in ORDER] + ["Weighted ensemble"]
    values = [singles[n] for n in ORDER] + [best["balanced"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels_plot, values, color=["gray", "royalblue", "forestgreen", "darkorange"], width=0.6)
    ax.set(title="Validation balanced accuracy", ylabel="Balanced accuracy", ylim=(0.5, 0.95))
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=120)
    plt.close(fig)

    # Confusion matrices (rows = true class, columns = predicted class)
    w = best["weights"]
    mix = sum(wk * probs[n] for wk, n in zip(w, ORDER))
    panels = [(MODELS[n]["title"], probs[n]) for n in ORDER] + [("Weighted ensemble", mix)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (title, pr) in zip(axes, panels):
        cm = np.zeros((2, 2), dtype=int)
        np.add.at(cm, (labels, pr.argmax(1)), 1)
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center",
                        color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set(title=title, xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=120)


if __name__ == "__main__":
    main()
