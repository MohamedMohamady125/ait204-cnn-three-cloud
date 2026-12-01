"""Multipart upload smoke test for POST /predict."""

from shared.labels import CLASSES
from tests.conftest import FAKE_RUN_ID, make_png


def test_predict_multipart_upload(api_client):
    png = make_png(64, 64)
    resp = api_client.post(
        "/predict", files={"file": ("photo.png", png, "image/png")})
    assert resp.status_code == 200
    body = resp.json()

    assert body["label"] in CLASSES
    assert body["served_by_run_id"] == FAKE_RUN_ID

    probs = body["probabilities"]
    assert len(probs) == len(CLASSES)
    assert abs(sum(probs.values()) - 1.0) < 1e-3

    top5 = body["top5"]
    assert len(top5) == 5
    assert top5[0]["label"] == body["label"]
    assert all(top5[i]["prob"] >= top5[i + 1]["prob"] for i in range(4))


def test_predict_rejects_non_image(api_client):
    resp = api_client.post(
        "/predict", files={"file": ("notes.txt", b"not an image",
                                    "text/plain")})
    assert resp.status_code == 422


def test_predict_rejects_empty(api_client):
    resp = api_client.post(
        "/predict", files={"file": ("empty.png", b"", "image/png")})
    assert resp.status_code == 400
