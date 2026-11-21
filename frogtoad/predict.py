"""Classify a single image with all three models and the weighted ensemble.

    python -m frogtoad.predict path/to/image.jpg
"""
import argparse

import torch
from PIL import Image

from . import CLASSES
from .data import eval_transform
from .models import MODELS, load_model

# Weights found by the validation-set grid search (see README): scratch, convnext, vit
ENSEMBLE_WEIGHTS = {"scratch": 0.06, "convnext": 0.70, "vit": 0.24}


@torch.no_grad()
def predict(image_path, checkpoint_dir="checkpoints", device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = eval_transform()(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    probs = {}
    for name in MODELS:
        model = load_model(name, checkpoint_dir, device)
        probs[name] = torch.softmax(model(x), dim=1)[0].cpu()
    probs["ensemble"] = sum(ENSEMBLE_WEIGHTS[n] * probs[n] for n in MODELS) / sum(ENSEMBLE_WEIGHTS.values())
    return probs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    args = p.parse_args()

    probs = predict(args.image, args.checkpoint_dir)
    for name, pr in probs.items():
        title = MODELS[name]["title"] if name in MODELS else "Ensemble"
        print(f"{title:<15} -> {CLASSES[int(pr.argmax())].upper():<5} "
              f"(frog {pr[0]:.3f} | toad {pr[1]:.3f})")


if __name__ == "__main__":
    main()
