"""Shared data, model, training and evaluation code for all three setups.

Every setup uses the same model, optimizer, batch size, input pipeline and test
set, so the only thing that differs between them is who trains on what data.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

CACHE = Path(__file__).parent / "cache" / "audio"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_split(group: str, cache: Path = CACHE) -> dict:
    """group: "source" (leak-free) or "clip" (still leaks sibling clips; for comparison)."""
    return json.loads((cache / f"split_{group}.json").read_text())


def load_images(cache: Path = CACHE) -> np.ndarray:
    # Memory-mapped so several processes share one copy via the page cache.
    return np.load(cache / "images.npy", mmap_mode="r")


def load_labels(cache: Path = CACHE) -> np.ndarray:
    rows = json.loads((cache / "index.json").read_text())
    return np.array([r["label"] for r in rows], dtype=np.int64)


def make_model(num_classes: int, seed: int, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained MobileNetV3-Small with a fresh classifier head.

    pretrained=False builds the bare architecture, for loading a state dict into.
    """
    torch.manual_seed(seed)
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def _batch(images, labels, idx, dev):
    x = torch.from_numpy(np.ascontiguousarray(images[np.sort(idx)]))
    y = torch.from_numpy(labels[np.sort(idx)])
    # .contiguous() matters: the permuted NHWC view trains ~1.8x slower on MPS.
    x = x.to(dev).permute(0, 3, 1, 2).contiguous().float().div_(255)
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return x, y.to(dev)


def make_optimizer(model, lr):
    return torch.optim.Adam(model.parameters(), lr=lr)


def train_epochs(model, images, labels, idx, *, epochs, batch_size, seed, dev, opt, max_batches=None):
    """Train in place on images[idx]. Returns (mean loss, examples seen, seconds).

    Pass the same `opt` across calls to keep Adam's state (centralized, local-only);
    FedAvg clients get a fresh optimizer every round, as is standard.
    """
    model.to(dev).train()
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    total, seen, t0 = 0.0, 0, time.time()
    for _ in range(epochs):
        order = rng.permutation(idx)
        for b, start in enumerate(range(0, len(order), batch_size)):
            if max_batches is not None and b >= max_batches:
                break
            x, y = _batch(images, labels, order[start : start + batch_size], dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            seen += len(y)
    if dev.type == "mps":
        torch.mps.synchronize()
    return total / max(seen, 1), seen, time.time() - t0


@torch.no_grad()
def evaluate(model, images, labels, idx, *, dev, batch_size=256):
    """Returns (accuracy, mean loss) on images[idx]."""
    model.to(dev).eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    idx = np.asarray(idx)
    correct, total = 0, 0.0
    for start in range(0, len(idx), batch_size):
        x, y = _batch(images, labels, idx[start : start + batch_size], dev)
        out = model(x)
        total += loss_fn(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
    return correct / len(idx), total / len(idx)


def test_metrics(model, images, labels, split, dev) -> dict:
    """Accuracy on held-out clips. The primary number is test_acc_original: one
    un-augmented spectrogram per test clip. *_all uses all 9 variants per clip."""
    out = {}
    for name in ("test", "val"):
        acc_o, loss_o = evaluate(model, images, labels, split[f"{name}_orig_idx"], dev=dev)
        acc_a, _ = evaluate(model, images, labels, split[f"{name}_idx"], dev=dev)
        out.update({f"{name}_acc_original": acc_o, f"{name}_loss_original": loss_o, f"{name}_acc_all": acc_a})
    return out
