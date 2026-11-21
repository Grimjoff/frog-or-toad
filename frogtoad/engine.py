"""Training / evaluation loop shared by all three models."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def balanced_accuracy(preds: np.ndarray, labels: np.ndarray):
    """Return (overall_acc, frog_acc, toad_acc, balanced_acc). Balanced = mean per-class recall."""
    frog = float(np.mean(preds[labels == 0] == 0)) if (labels == 0).any() else 0.0
    toad = float(np.mean(preds[labels == 1] == 1)) if (labels == 1).any() else 0.0
    return float(np.mean(preds == labels)), frog, toad, (frog + toad) / 2.0


def make_optimizer(model, cfg):
    cls = optim.Adam if cfg["optimizer"] == "adam" else optim.AdamW
    return cls(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def fit(model, loaders, sizes, cfg, device, epochs=None):
    """Train with cosine LR decay; keep the weights with the best validation *balanced* accuracy.

    Returns (model with best weights loaded, history dict, best balanced accuracy).
    """
    epochs = epochs or cfg["epochs"]
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, cfg)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg["eta_min"])

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_balanced_acc")}
    best_bal, best_wts = 0.0, copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}\n" + "-" * 15)
        for phase in ("train", "val"):
            model.train(phase == "train")
            running_loss, running_correct = 0.0, 0
            all_preds, all_labels = [], []

            for inputs, labels in loaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                if phase == "train":
                    optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                preds = outputs.argmax(1)
                running_loss += loss.item() * inputs.size(0)
                running_correct += (preds == labels).sum().item()
                if phase == "val":
                    all_preds.append(preds.cpu().numpy())
                    all_labels.append(labels.cpu().numpy())

            loss_ep = running_loss / sizes[phase]
            acc_ep = running_correct / sizes[phase]
            history[f"{phase}_loss"].append(loss_ep)
            history[f"{phase}_acc"].append(acc_ep)

            if phase == "train":
                scheduler.step()
                print(f"Train loss {loss_ep:.4f}  acc {acc_ep:.4f}")
            else:
                _, frog, toad, bal = balanced_accuracy(np.concatenate(all_preds), np.concatenate(all_labels))
                history["val_balanced_acc"].append(bal)
                print(f"Val   loss {loss_ep:.4f}  acc {acc_ep:.4f} | frog {frog:.4f}  toad {toad:.4f}  balanced {bal:.4f}")
                if bal > best_bal:
                    best_bal, best_wts = bal, copy.deepcopy(model.state_dict())
                    print("  -> new best model")

    model.load_state_dict(best_wts)
    return model, history, best_bal


@torch.no_grad()
def predict_probs(model, loader, device):
    """Softmax probabilities and labels for a whole loader."""
    model.eval()
    probs, labels = [], []
    for inputs, y in loader:
        probs.append(torch.softmax(model(inputs.to(device)), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)
