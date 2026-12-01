"""Model serving: load trained weights once, classify uploads, and
produce the Grad-CAM overlay. Everything runs on CPU in production."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from api.gradcam import GradCAM, overlay_png_b64
from shared.labels import CLASSES
from shared.model import build_model
from shared.preprocess import load_image, sha256_hex, to_model_tensor

ROOT = Path(__file__).resolve().parents[1]
SERVING_MODEL = "improved"  # the model behind /predict


@dataclass
class Prediction:
    image_hash: str
    width: int
    height: int
    label: str
    probabilities: dict[str, float]   # all 10 classes
    top5: list[dict]                  # [{label, prob}] descending
    gradcam_png_b64: str


@lru_cache(maxsize=None)
def get_model(name: str) -> torch.nn.Module:
    model = build_model(name)
    state = torch.load(ROOT / "models" / f"{name}.pt",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@lru_cache(maxsize=None)
def get_gradcam(name: str) -> GradCAM:
    model = get_model(name)
    return GradCAM(model, model.last_conv)


def predict(data: bytes, model_name: str = SERVING_MODEL) -> Prediction:
    img: Image.Image = load_image(data)
    x = to_model_tensor(img)

    model = get_model(model_name)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    top_idx = int(probs.argmax())
    cam = get_gradcam(model_name).compute(x, top_idx)
    order = probs.argsort(descending=True)[:5]

    return Prediction(
        image_hash=sha256_hex(data),
        width=img.width,
        height=img.height,
        label=CLASSES[top_idx],
        probabilities={CLASSES[i]: round(float(probs[i]), 6)
                       for i in range(len(CLASSES))},
        top5=[{"label": CLASSES[int(i)], "prob": round(float(probs[i]), 6)}
              for i in order],
        gradcam_png_b64=overlay_png_b64(img, cam),
    )
