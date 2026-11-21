# Frog or Toad?

Fine-grained image classification of **frogs vs. toads** with PyTorch: a CNN trained from scratch, two fine-tuned ImageNet models (ConvNeXt-Tiny and ViT-B/16), and a weighted soft-voting ensemble.

![Frog](docs/examples/train_frog_02973.jpg)

Frogs and toads look alike, and the data is noisy (wild iNaturalist photos), which makes this a good testbed for comparing architectures and transfer learning on a small dataset. Originally built for a university *Advanced Machine Learning* course.

## Results

Evaluated on a held-out 20 % validation split (1,166 images: 858 frogs, 308 toads). The classes are imbalanced (~2.8 : 1), so **balanced accuracy** (mean per-class recall) is the headline metric.

| Model | Type | Balanced acc. | Frog recall | Toad recall |
|---|---|---|---|---|
| Custom CNN | trained from scratch | 0.704 | 0.708 | 0.701 |
| ViT-B/16 | fine-tuned Transformer | 0.827 | 0.881 | 0.773 |
| ConvNeXt-Tiny | fine-tuned CNN | 0.870 | 0.906 | 0.834 |
| **Weighted ensemble** | soft voting | **0.881** | 0.921 | 0.841 |

The ensemble reaches 90.0 % overall accuracy. The ensemble weights found by the grid search are **0.70 ConvNeXt-Tiny, 0.24 ViT-B/16 and 0.06 custom CNN**, so the best single model also gets the largest vote. All numbers are reproducible with `python -m frogtoad.ensemble`.

![Model comparison](docs/figures/model_comparison.png)

Confusion matrices (rows = true class, counts and per-class share):

![Confusion matrices](docs/figures/confusion_matrices.png)

Training curves: [custom CNN](docs/figures/training_curves_scratch_cnn.png) · [ConvNeXt](docs/figures/training_curves_convnext.png) · [ViT](docs/figures/training_curves_vit.png)

### Takeaways

- **Transfer learning wins by a wide margin.** With ~4.6k training images, ImageNet features give +12 to +17 points of balanced accuracy over the from-scratch CNN.
- **The CNN beat the Transformer here.** ViT-B/16 overfits quickly: validation loss rises from the first epochs while training accuracy approaches 100 %, so its best checkpoint comes early. ConvNeXt's convolutional inductive bias suits a small dataset and texture cues (smooth vs. warty skin).
- **Toads are the hard class.** Toad recall is 7-9 points below frog recall for the fine-tuned models, even with class-balanced sampling, so checkpoints and ensemble weights are selected on balanced accuracy rather than raw accuracy.

### Caveats

- Early-stopping checkpoints and ensemble weights were both selected on the same validation split, and there is no separate test set. The reported numbers are therefore somewhat optimistic.
- The split is random per image, not grouped by observer or species, so near-duplicate photos can land on both sides.
- Frog/toad is defined by taxonomic family (see below), which is a simplification: some "frogs" in common usage, such as spadefoots, are not classified as toads here.

## Approach

**Data.** [iNaturalist 2021](https://github.com/visipedia/inat_comp/tree/master/2021) (`train_mini`), all *Anura* species. Labels come from the taxonomic family: *Bufonidae* = toad, every other family = frog. After cleaning this gives 4,287 frog and 1,531 toad images, split 80/20 (seed 42) into train/val.

**Cleaning.** Some observations show tadpoles rather than adults. [`scripts/filter_tadpoles.py`](scripts/filter_tadpoles.py) removes them with zero-shot [CLIP](https://arxiv.org/abs/2103.00020) (`clip-vit-base-patch32`) and writes an audit log of everything it moved (132 images). The result was then checked manually.

**Models** ([`frogtoad/models.py`](frogtoad/models.py))

| Name | Architecture | Training |
|---|---|---|
| `scratch` | 5 × (Conv-BN-ReLU-MaxPool) → 2×2 adaptive avg-pool → MLP with dropout. The 2×2 pooling (instead of global pooling) keeps coarse spatial texture information. | Adam, lr 5e-4, cosine decay, 40 epochs |
| `convnext` | torchvision ConvNeXt-Tiny, ImageNet weights, new 2-class head | full fine-tuning, AdamW, lr 2e-5, cosine decay, 15 epochs |
| `vit` | torchvision ViT-B/16, ImageNet weights, new 2-class head | full fine-tuning, AdamW, lr 2e-5, cosine decay, 15 epochs |

**Training details.** 224×224 inputs; random resized crop, flip, rotation and colour jitter; a `WeightedRandomSampler` to balance classes; the checkpoint with the best validation balanced accuracy is kept.

**Ensemble.** The softmax outputs of the three models are mixed with weights found by exhaustive grid search (step 0.01) on validation balanced accuracy.

### How hard is the data?

Often the animal is front and centre and the task is easy:

![Easy example: a frog in clear view](docs/examples/train_frog_02983.jpg)

Other times, not so much. These are photos from the wild, taken from random perspectives rather than staged animal portraits. In the left image there is a toad somewhere, allegedly; in the right one a frog is hiding in the leaves.

| Toad (can you find it?) | Frog, well camouflaged |
|---|---|
| <img src="docs/examples/train_toad_02942.jpg" width="400"> | <img src="docs/examples/val_frog_02983.jpg" width="260"> |

Given that, about 90 % accuracy seems pretty acceptable.

## Getting started

```bash
pip install -r requirements.txt
```

**1. Prepare the data** (needs the extracted iNaturalist 2021 `train_mini` images)

```bash
python scripts/prepare_dataset.py collect --inat-dir path/to/train_mini --out data
python scripts/filter_tadpoles.py --data-dir data/raw
python scripts/prepare_dataset.py split --out data
```

**2. Train** (writes `checkpoints/*.pth`, a history JSON and a curves plot)

```bash
python -m frogtoad.train --model scratch
python -m frogtoad.train --model convnext
python -m frogtoad.train --model vit
```

**3. Evaluate the ensemble**

```bash
python -m frogtoad.ensemble
```

**4. Classify an image**

```bash
python -m frogtoad.predict some_photo.jpg
```

Model weights are not stored in the repo (ConvNeXt ≈ 107 MB, ViT ≈ 328 MB), so train them as above. Training was done on a single RTX 3070 (8 GB).

## Credits and licences

- Images: [iNaturalist](https://www.inaturalist.org/) observations via the iNat 2021 competition dataset. The dataset is **not** redistributed here. The four example photos in this README (`docs/examples/`) are individual iNaturalist observations, each under its own Creative Commons licence set by the original observer; they are shown for illustration only, and credit belongs to those observers.
- Liu et al., *A ConvNet for the 2020s* (ConvNeXt, 2022) · Dosovitskiy et al., *An Image is Worth 16x16 Words* (ViT, 2020) · Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, 2021).
- Code released under the [MIT License](LICENSE).
