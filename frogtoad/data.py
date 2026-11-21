"""Datasets, augmentation pipelines and class-balanced dataloaders."""
from pathlib import Path

from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def eval_transform() -> transforms.Compose:
    """Plain resize + normalisation, used for validation and inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_transforms(train: bool) -> transforms.Compose:
    """Training: crop/flip/rotate/color-jitter. Evaluation: plain resize."""
    if not train:
        return eval_transform()
    return transforms.Compose([
        transforms.RandomResizedCrop((IMAGE_SIZE, IMAGE_SIZE), scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_dataloaders(data_dir, batch_size: int = 32, num_workers: int = 0, pin_memory: bool = True):
    """Build train/val loaders from ``data_dir/{train,val}/{frog,toad}``.

    The dataset is imbalanced (~2.8 frogs per toad), so the training loader uses a
    ``WeightedRandomSampler`` that draws both classes with equal probability.
    """
    data_dir = Path(data_dir)
    image_datasets = {
        "train": datasets.ImageFolder(data_dir / "train", get_transforms(train=True)),
        "val": datasets.ImageFolder(data_dir / "val", get_transforms(train=False)),
    }

    targets = image_datasets["train"].targets
    class_counts = [targets.count(i) for i in range(len(image_datasets["train"].classes))]
    sample_weights = [1.0 / class_counts[t] for t in targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    loaders = {
        # drop_last avoids a BatchNorm crash on a final batch of size 1
        "train": DataLoader(image_datasets["train"], batch_size=batch_size, sampler=sampler,
                            num_workers=num_workers, pin_memory=pin_memory, drop_last=True),
        "val": DataLoader(image_datasets["val"], batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=pin_memory),
    }
    return image_datasets, loaders
