"""Train one model and save its best checkpoint.

    python -m frogtoad.train --model scratch
    python -m frogtoad.train --model convnext
    python -m frogtoad.train --model vit
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from .data import get_dataloaders  # noqa: E402
from .engine import fit  # noqa: E402
from .models import MODELS, build_model  # noqa: E402


def plot_history(history, title, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(epochs, history["train_loss"], "o-", label="Train loss", color="royalblue")
    ax1.plot(epochs, history["val_loss"], "o-", label="Val loss", color="darkorange")
    ax1.set(title=f"{title}: loss", xlabel="Epoch", ylabel="Loss")
    ax2.plot(epochs, history["train_acc"], "o-", label="Train acc", color="royalblue")
    ax2.plot(epochs, history["val_acc"], "o-", label="Val acc", color="darkorange")
    ax2.plot(epochs, history["val_balanced_acc"], "s--", label="Val balanced acc", color="forestgreen")
    ax2.set(title=f"{title}: accuracy", xlabel="Epoch", ylabel="Accuracy")
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--epochs", type=int, help="override the default number of epochs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    cfg = MODELS[args.model]
    image_datasets, loaders = get_dataloaders(args.data_dir, args.batch_size, args.num_workers,
                                              pin_memory=device.type == "cuda")
    sizes = {k: len(v) for k, v in image_datasets.items()}
    print(f"Train: {sizes['train']}  Val: {sizes['val']}  Classes: {image_datasets['train'].classes}")

    model = build_model(args.model, pretrained=True).to(device)
    model, history, best_bal = fit(model, loaders, sizes, cfg, device, epochs=args.epochs)
    print(f"\nBest validation balanced accuracy: {best_bal:.4f}")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / cfg["checkpoint"])
    (ckpt_dir / f"{args.model}_history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, cfg["title"], ckpt_dir / f"{args.model}_curves.png")
    print(f"Saved checkpoint, history and curves to {ckpt_dir}/")


if __name__ == "__main__":
    main()
