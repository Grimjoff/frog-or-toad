"""Model definitions: from-scratch CNN plus ImageNet-pretrained ConvNeXt-Tiny and ViT-B/16."""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ConvNeXt_Tiny_Weights, ViT_B_16_Weights, convnext_tiny, vit_b_16

NUM_CLASSES = 2


class FrogToadCNN(nn.Module):
    """Five Conv-BN-ReLU-MaxPool blocks followed by a small MLP head.

    Uses 2x2 adaptive average pooling instead of global (1x1) pooling so that some spatial
    layout of the skin texture (smooth vs. warty) survives into the classifier.
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        channels = [3, 32, 64, 128, 256, 512]
        blocks = []
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
            ]
        self.features = nn.Sequential(*blocks)  # (3,224,224) -> (512,7,7)
        self.global_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512 * 2 * 2, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.global_pool(self.features(x))
        return self.classifier(torch.flatten(x, 1))


def _scratch(pretrained: bool = False) -> nn.Module:
    return FrogToadCNN()


def _convnext(pretrained: bool = False) -> nn.Module:
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    return model


def _vit(pretrained: bool = False) -> nn.Module:
    model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT if pretrained else None)
    model.heads = nn.Sequential(nn.Linear(model.heads[0].in_features, NUM_CLASSES))
    return model


# Registry: name -> builder + training hyper-parameters
MODELS = {
    "scratch": dict(
        build=_scratch, optimizer="adam", lr=5e-4, weight_decay=1e-4, epochs=40, eta_min=1e-6,
        checkpoint="scratch_cnn.pth", title="Scratch CNN"),
    "convnext": dict(
        build=_convnext, optimizer="adamw", lr=2e-5, weight_decay=1e-2, epochs=15, eta_min=1e-6,
        checkpoint="convnext_tiny.pth", title="ConvNeXt-Tiny"),
    "vit": dict(
        build=_vit, optimizer="adamw", lr=2e-5, weight_decay=1e-2, epochs=15, eta_min=1e-6,
        checkpoint="vit_b16.pth", title="ViT-B/16"),
}


def build_model(name: str, pretrained: bool = False) -> nn.Module:
    """``pretrained=True`` downloads ImageNet weights (for training); False builds an empty shell (for loading)."""
    return MODELS[name]["build"](pretrained=pretrained)


def load_model(name: str, checkpoint_dir="checkpoints", device="cpu") -> nn.Module:
    model = build_model(name, pretrained=False)
    path = Path(checkpoint_dir) / MODELS[name]["checkpoint"]
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()
