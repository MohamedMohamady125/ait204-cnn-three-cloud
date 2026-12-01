"""Shared preprocessing: the exact same normalization at train and
serve time, plus the SHA-256 hashing that keeps raw images out of
the database."""

from __future__ import annotations

import hashlib
import io

import torch
from PIL import Image

# CIFAR-10 channel statistics.
NORM_MEAN = (0.4914, 0.4822, 0.4465)
NORM_STD = (0.2470, 0.2435, 0.2616)

INPUT_SIZE = 32


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_image(data: bytes) -> Image.Image:
    """Decode an upload into RGB. Raises if the bytes are not an image."""
    img = Image.open(io.BytesIO(data))
    return img.convert("RGB")


def to_model_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB image -> normalized 1x3x32x32 float tensor."""
    small = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    x = torch.frombuffer(bytearray(small.tobytes()), dtype=torch.uint8)
    x = x.view(INPUT_SIZE, INPUT_SIZE, 3).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(NORM_MEAN).view(3, 1, 1)
    std = torch.tensor(NORM_STD).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)
