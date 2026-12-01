"""Round-trip test against the real Supabase project: POST /predict
must log a predictions row linked to a runs row. Runs only when the
service credentials are in the environment; cleans up after itself."""

import os

import pytest

from tests.conftest import make_png

needs_supabase = pytest.mark.skipif(
    not (os.environ.get("SUPABASE_URL")
         and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
    reason="SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set",
)


@needs_supabase
def test_predict_logs_prediction_linked_to_run():
    from fastapi.testclient import TestClient

    from api import db
    from api.main import app

    client = TestClient(app)
    png = make_png(48, 48)

    resp = client.post(
        "/predict", files={"file": ("rt.png", png, "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    image_hash = body["image_hash"]
    run_id = body["served_by_run_id"]

    try:
        rows = (db.client().table("predictions")
                .select("id, predicted_label, served_by_run_id, "
                        "runs(id, model_name)")
                .eq("image_hash", image_hash)
                .order("created_at", desc=True).limit(1).execute()).data
        assert rows, "prediction row was not written"
        row = rows[0]
        assert row["predicted_label"] == body["label"]
        assert row["served_by_run_id"] == run_id
        # the join proves the foreign key resolves to a real runs row
        assert row["runs"]["id"] == run_id
        assert row["runs"]["model_name"] == "improved"

        meta = (db.client().table("image_metadata").select("*")
                .eq("hash", image_hash).execute()).data
        assert meta and meta[0]["width"] == 48 and meta[0]["height"] == 48
    finally:
        db.client().table("predictions").delete().eq(
            "image_hash", image_hash).execute()
        db.client().table("image_metadata").delete().eq(
            "hash", image_hash).execute()
