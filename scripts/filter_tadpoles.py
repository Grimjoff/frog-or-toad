"""Remove tadpole photos from the dataset with CLIP zero-shot classification.

iNaturalist observations of frogs/toads sometimes show tadpoles, which look nothing like the
adults. Each image is scored against three text prompts; images whose top class (or >50 %
probability mass) is "tadpole" are moved into ``<data-dir>/filtered_tadpoles`` (mirroring the
folder layout) and logged to ``filtered_tadpoles_log.csv`` so the step is auditable/reversible.

    python scripts/filter_tadpoles.py --data-dir data/raw

Model: openai/clip-vit-base-patch32 (Radford et al., 2021), via Hugging Face ``transformers``.
"""
import argparse
import csv
import shutil
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

LABELS = ["a photo of a frog", "a photo of a toad", "a photo of a tadpole"]
TADPOLE_IDX = 2
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


class ImageList(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            return Image.open(path).convert("RGB"), path
        except Exception:  # corrupted file -> skipped by collate_fn
            return None, path


def collate_fn(batch):
    batch = [b for b in batch if b[0] is not None]
    return [b[0] for b in batch], [b[1] for b in batch]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/raw", help="folder containing frog/ and toad/ sub-folders")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    filtered_dir = data_dir / "filtered_tadpoles"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    files = sorted(f for f in data_dir.rglob("*")
                   if f.suffix.lower() in IMAGE_EXTS and filtered_dir not in f.parents)
    print(f"Scanning {len(files)} images ...")
    loader = DataLoader(ImageList(files), batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_fn)

    moved = 0
    log_path = data_dir / "filtered_tadpoles_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "predicted_class", "frog_prob", "toad_prob", "tadpole_prob"])

        for images, paths in tqdm(loader, desc="CLIP zero-shot"):
            if not images:
                continue
            inputs = processor(text=LABELS, images=images, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                probs = model(**inputs).logits_per_image.softmax(dim=1).cpu().numpy()

            for pr, path in zip(probs, paths):
                if pr.argmax() == TADPOLE_IDX or pr[TADPOLE_IDX] > 0.5:
                    rel = path.relative_to(data_dir)
                    dest = filtered_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(dest))
                    writer.writerow([rel.as_posix(), LABELS[pr.argmax()], *(f"{x:.4f}" for x in pr)])
                    moved += 1

    print(f"Moved {moved} tadpole images to '{filtered_dir}'. Log: '{log_path}'")


if __name__ == "__main__":
    main()
