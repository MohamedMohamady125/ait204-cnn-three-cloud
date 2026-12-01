"""The Grad-CAM overlay returned by the API must match the uploaded
image's dimensions, whatever they are."""

import base64
import io

import pytest
from PIL import Image

from tests.conftest import make_png


@pytest.mark.parametrize("width,height", [(96, 64), (64, 96), (300, 171)])
def test_gradcam_overlay_matches_input_dimensions(api_client, width, height):
    resp = api_client.post(
        "/predict",
        files={"file": ("img.png", make_png(width, height), "image/png")})
    assert resp.status_code == 200

    overlay = Image.open(io.BytesIO(
        base64.b64decode(resp.json()["gradcam_png_b64"])))
    assert overlay.size == (width, height)
