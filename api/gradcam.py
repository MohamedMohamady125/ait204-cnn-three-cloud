"""Grad-CAM: visualize which pixels drove a CNN decision.

For a class score y_c and the activations A^k of the last conv layer,
the channel weights are the spatial mean of dy_c/dA^k, and the map is
ReLU(sum_k alpha_k A^k), upsampled onto the input image.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module, _inp, output):
        self._activations = output.detach()

    def _save_gradients(self, _module, _grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def compute(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        """Return a HxW float map in [0, 1] for one 1x3x32x32 input."""
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        out[0, class_idx].backward()

        grads = self._gradients[0]          # C x h x w
        acts = self._activations[0]         # C x h x w
        weights = grads.mean(dim=(1, 2))    # alpha_k
        cam = torch.relu((weights[:, None, None] * acts).sum(0))
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.cpu().numpy()


def _jet(v: np.ndarray) -> np.ndarray:
    """Minimal jet colormap: [0,1] -> RGB uint8, no matplotlib needed."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay_png_b64(original: Image.Image, cam: np.ndarray,
                    alpha: float = 0.45) -> str:
    """Blend the CAM heatmap over the original image at its native
    size and return a base64-encoded PNG."""
    w, h = original.size
    heat = Image.fromarray(_jet(cam)).resize((w, h), Image.BILINEAR)
    base = np.asarray(original.convert("RGB"), dtype=np.float32)
    blend = (1 - alpha) * base + alpha * np.asarray(heat, dtype=np.float32)
    img = Image.fromarray(blend.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
