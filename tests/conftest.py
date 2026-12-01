from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAKE_RUN_ID = "00000000-0000-0000-0000-000000000000"


def make_png(width: int, height: int) -> bytes:
    """A deterministic in-memory RGB test image."""
    from PIL import Image

    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = (x * 7 % 256, y * 5 % 256, (x + y) % 256)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def api_client(monkeypatch):
    """TestClient with Supabase calls stubbed out: exercises upload
    parsing, inference, and Grad-CAM without any network."""
    from api import db

    monkeypatch.setattr(db, "serving_run_id", lambda name: FAKE_RUN_ID)
    monkeypatch.setattr(db, "upsert_image_metadata",
                        lambda *a, **k: None)
    monkeypatch.setattr(db, "insert_prediction",
                        lambda *a, **k: {"id": "test"})
    monkeypatch.setattr(db, "ping", lambda: True)

    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)
