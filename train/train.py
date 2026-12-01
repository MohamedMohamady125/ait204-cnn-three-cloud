"""Train the baseline and improved CNNs on CIFAR-10 under the same
compute budget (identical epochs and batch size), then export
everything the report and the app need:

- models/{baseline,improved}.pt            weights
- docs/report/{name}_curves.png            loss/accuracy curves
- docs/report/{name}_confusion.png         confusion matrix heatmap
- docs/report/metrics.json                 all numbers (acc, per-class P/R)
- docs/gallery/*.png + gallery.json        >=5 correct and >=5 incorrect
                                           test images for Compare Models

Run: python train/train.py  (from the repo root)
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.labels import CLASSES  # noqa: E402
from shared.model import build_model  # noqa: E402
from shared.preprocess import NORM_MEAN, NORM_STD  # noqa: E402

SEED = 42
EPOCHS = 15
BATCH_SIZE = 128
VAL_SIZE = 5000
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

NORMALIZE = transforms.Normalize(NORM_MEAN, NORM_STD)
EVAL_TF = transforms.Compose([transforms.ToTensor(), NORMALIZE])
AUG_TF = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    NORMALIZE,
])

CONFIGS = {
    "baseline": {
        "augmentation": False,
        "optimizer": "adam",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "scheduler": False,
        "techniques": [],
    },
    "improved": {
        "augmentation": True,
        "optimizer": "adam",
        "lr": 1e-3,
        "weight_decay": 5e-4,
        "scheduler": True,
        "techniques": [
            "data_augmentation",
            "batch_normalization",
            "dropout",
            "weight_decay",
            "lr_scheduling",
        ],
    },
}


def loaders(augment: bool):
    train_full = datasets.CIFAR10(
        ROOT / "data", train=True, download=True,
        transform=AUG_TF if augment else EVAL_TF,
    )
    val_full = datasets.CIFAR10(ROOT / "data", train=True, transform=EVAL_TF)
    test_set = datasets.CIFAR10(ROOT / "data", train=False, download=True,
                                transform=EVAL_TF)

    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    train_idx, val_idx = perm[VAL_SIZE:], perm[:VAL_SIZE]

    train = DataLoader(Subset(train_full, train_idx), batch_size=BATCH_SIZE,
                       shuffle=True, num_workers=2, persistent_workers=True)
    val = DataLoader(Subset(val_full, val_idx), batch_size=512, num_workers=2)
    test = DataLoader(test_set, batch_size=512, num_workers=2)
    return train, val, test, test_set


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss_sum += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return loss_sum / n, correct / n


@torch.no_grad()
def test_predictions(model, loader):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        out = model(x.to(DEVICE))
        preds.append(out.argmax(1).cpu())
        targets.append(y)
    return torch.cat(preds), torch.cat(targets)


def confusion(preds, targets, k=10):
    cm = torch.zeros(k, k, dtype=torch.long)
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    return cm


def per_class_pr(cm):
    tp = cm.diag().float()
    precision = (tp / cm.sum(0).clamp(min=1)).tolist()
    recall = (tp / cm.sum(1).clamp(min=1)).tolist()
    return precision, recall


def plot_curves(name, hist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    ep = range(1, len(hist["train_loss"]) + 1)
    a1.plot(ep, hist["train_loss"], label="train")
    a1.plot(ep, hist["val_loss"], label="validation")
    a1.set(title=f"{name}: loss", xlabel="epoch", ylabel="cross-entropy")
    a1.legend()
    a2.plot(ep, hist["train_acc"], label="train")
    a2.plot(ep, hist["val_acc"], label="validation")
    a2.set(title=f"{name}: accuracy", xlabel="epoch", ylabel="accuracy")
    a2.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "docs/report" / f"{name}_curves.png", dpi=130)
    plt.close(fig)


def plot_confusion(name, cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set(title=f"{name}: test confusion matrix",
           xlabel="predicted", ylabel="true")
    for i in range(10):
        for j in range(10):
            v = int(cm[i, j])
            ax.text(j, i, v, ha="center", va="center", fontsize=7,
                    color="white" if v > cm.max() * 0.5 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/report" / f"{name}_confusion.png", dpi=130)
    plt.close(fig)


def train_one(name: str):
    cfg = CONFIGS[name]
    train, val, test, _ = loaders(cfg["augmentation"])
    model = build_model(name).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
             if cfg["scheduler"] else None)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in train:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += y.size(0)
        if sched:
            sched.step()
        vl, va = evaluate(model, val, criterion)
        hist["train_loss"].append(loss_sum / n)
        hist["train_acc"].append(correct / n)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        print(f"[{name}] epoch {epoch:2d}/{EPOCHS} "
              f"train_loss {loss_sum / n:.4f} acc {correct / n:.4f} | "
              f"val_loss {vl:.4f} acc {va:.4f}", flush=True)

    preds, targets = test_predictions(model, test)
    cm = confusion(preds, targets)
    precision, recall = per_class_pr(cm)
    test_acc = (preds == targets).float().mean().item()
    print(f"[{name}] test top-1 accuracy {test_acc:.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), ROOT / "models" / f"{name}.pt")
    plot_curves(name, hist)
    plot_confusion(name, cm)
    return model, {
        "history": hist,
        "test_top1_acc": test_acc,
        "confusion_matrix": cm.tolist(),
        "per_class_precision": dict(zip(CLASSES, precision)),
        "per_class_recall": dict(zip(CLASSES, recall)),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": cfg["lr"],
        "optimizer": cfg["optimizer"],
        "techniques": cfg["techniques"],
    }


@torch.no_grad()
def build_gallery(models_by_name):
    """Pick >=5 test images the improved model gets right and >=5 it
    gets wrong; record both models' predictions for each."""
    from PIL import Image

    raw = datasets.CIFAR10(ROOT / "data", train=False)
    _, _, test, _ = loaders(False)
    probs = {}
    for name, model in models_by_name.items():
        model.eval()
        out = []
        for x, _ in test:
            out.append(torch.softmax(model(x.to(DEVICE)), 1).cpu())
        probs[name] = torch.cat(out)

    imp_pred = probs["improved"].argmax(1)
    targets = torch.tensor(raw.targets)
    correct_idx = (imp_pred == targets).nonzero().flatten()
    wrong_idx = (imp_pred != targets).nonzero().flatten()

    g = torch.Generator().manual_seed(SEED)
    pick_c = correct_idx[torch.randperm(len(correct_idx), generator=g)[:6]]
    pick_w = wrong_idx[torch.randperm(len(wrong_idx), generator=g)[:6]]

    gallery = []
    gdir = ROOT / "docs/gallery"
    for group, idxs in (("correct", pick_c), ("incorrect", pick_w)):
        for i in idxs.tolist():
            img: Image.Image = raw[i][0]
            fname = f"test_{i}.png"
            img.resize((128, 128), Image.NEAREST).save(gdir / fname)
            entry = {"file": fname, "index": i, "group": group,
                     "true_label": CLASSES[raw.targets[i]]}
            for name in ("baseline", "improved"):
                p = probs[name][i]
                top = int(p.argmax())
                entry[name] = {"predicted": CLASSES[top],
                               "prob": round(float(p[top]), 4)}
            gallery.append(entry)
    (gdir / "gallery.json").write_text(json.dumps(gallery, indent=2))


def main():
    print(f"device: {DEVICE}", flush=True)
    results, models_by_name = {}, {}
    for name in ("baseline", "improved"):
        model, metrics = train_one(name)
        results[name] = metrics
        models_by_name[name] = model
    build_gallery(models_by_name)
    (ROOT / "docs/report/metrics.json").write_text(
        json.dumps(results, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
