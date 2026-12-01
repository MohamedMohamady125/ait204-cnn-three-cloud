"""Regression test: a fixed reference image must keep producing the
same prediction. Catches silent weight or preprocessing changes."""

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
IMAGE = FIXTURES / "reference.png"
EXPECTED = FIXTURES / "reference.json"


@pytest.mark.skipif(not (IMAGE.exists() and EXPECTED.exists()),
                    reason="reference fixture not generated yet")
def test_reference_image_prediction_is_stable(api_client):
    expected = json.loads(EXPECTED.read_text())
    resp = api_client.post(
        "/predict",
        files={"file": ("reference.png", IMAGE.read_bytes(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()

    assert body["label"] == expected["label"]
    assert abs(body["top5"][0]["prob"] - expected["prob"]) < 0.05
    assert body["image_hash"] == expected["sha256"]
