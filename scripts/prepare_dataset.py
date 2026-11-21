"""Build the frog/toad dataset from an extracted iNaturalist 2021 "train_mini" folder.

iNat21 folders are named ``<id>_Animalia_Chordata_Amphibia_Anura_<Family>_<Genus>_<species>``.
Labels are derived from the taxonomic family:

    toad = Bufonidae  (true toads)
    frog = every other Anura family

Steps
    1. ``collect``  copy Anura images into ``<out>/raw/{frog,toad}``
       (then optionally run ``scripts/filter_tadpoles.py --data-dir <out>/raw``)
    2. ``split``    stratified, seeded 80/20 train/val split of ``<out>/raw`` into ``<out>/{train,val}``

    python scripts/prepare_dataset.py collect --inat-dir path/to/train_mini --out data
    python scripts/filter_tadpoles.py --data-dir data/raw
    python scripts/prepare_dataset.py split --out data
"""
import argparse
import random
import shutil
from pathlib import Path

TOAD_FAMILIES = {"Bufonidae"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def collect(inat_dir: Path, out: Path):
    counts = {"frog": 0, "toad": 0}
    for species_dir in sorted(inat_dir.iterdir()):
        parts = species_dir.name.split("_")
        # [id, Animalia, Chordata, Amphibia, Anura, Family, Genus, species]
        if not species_dir.is_dir() or len(parts) < 6 or parts[4] != "Anura":
            continue
        label = "toad" if parts[5] in TOAD_FAMILIES else "frog"
        dest = out / "raw" / label
        dest.mkdir(parents=True, exist_ok=True)
        for img in species_dir.iterdir():
            if img.suffix.lower() in IMAGE_EXTS:
                shutil.copy2(img, dest / f"{species_dir.name}_{img.name}")
                counts[label] += 1
    print(f"Collected {counts}")


def split(out: Path, val_ratio: float, seed: int):
    rng = random.Random(seed)
    for label in ("frog", "toad"):
        files = sorted(f for f in (out / "raw" / label).iterdir() if f.suffix.lower() in IMAGE_EXTS)
        rng.shuffle(files)
        n_val = int(len(files) * val_ratio)
        for i, f in enumerate(files):
            target = out / ("val" if i < n_val else "train") / label
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target / f.name)
        print(f"{label}: {len(files) - n_val} train / {n_val} val")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--inat-dir", type=Path, required=True)
    c.add_argument("--out", type=Path, default=Path("data"))
    s = sub.add_parser("split")
    s.add_argument("--out", type=Path, default=Path("data"))
    s.add_argument("--val-ratio", type=float, default=0.2)
    s.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.cmd == "collect":
        collect(args.inat_dir, args.out)
    else:
        split(args.out, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
