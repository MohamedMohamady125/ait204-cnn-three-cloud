"""Supabase persistence for the API tier (service-role key; RLS
bypassed). The Streamlit tier never imports this module: it only
holds the read-only anon key."""

from __future__ import annotations

import os
from functools import lru_cache

from supabase import Client, create_client


@lru_cache(maxsize=1)
def client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    return create_client(url, key)


def project_ref() -> str:
    try:
        host = os.environ["SUPABASE_URL"].split("//", 1)[-1]
        return host.split(".")[0]
    except Exception:
        return "unknown"


def ping() -> bool:
    try:
        client().table("runs").select("id").limit(1).execute()
        return True
    except Exception:
        return False


def serving_run_id(model_name: str) -> str | None:
    """The most recent training run for the serving model; stamped on
    every prediction as served_by_run_id."""
    res = (client().table("runs").select("id")
           .eq("model_name", model_name)
           .order("created_at", desc=True).limit(1).execute())
    return res.data[0]["id"] if res.data else None


def upsert_image_metadata(hash_: str, width: int, height: int,
                          label: str) -> None:
    client().table("image_metadata").upsert(
        {"hash": hash_, "width": width, "height": height, "label": label}
    ).execute()


def insert_prediction(image_hash: str, predicted_label: str,
                      top5: list[dict], run_id: str) -> dict:
    res = client().table("predictions").insert({
        "image_hash": image_hash,
        "predicted_label": predicted_label,
        "top5": top5,
        "served_by_run_id": run_id,
    }).execute()
    return res.data[0]


def list_runs(limit: int = 20) -> list[dict]:
    res = (client().table("runs")
           .select("id, model_name, dataset, epochs, lr, batch_size, "
                   "optimizer, techniques, test_metrics, weights_pointer, "
                   "created_at")
           .order("created_at", desc=True).limit(limit).execute())
    return res.data


def list_predictions(limit: int = 50) -> list[dict]:
    """Recent predictions joined to the run that served them."""
    res = (client().table("predictions")
           .select("id, image_hash, predicted_label, top5, created_at, "
                   "served_by_run_id, runs(model_name, dataset)")
           .order("created_at", desc=True).limit(limit).execute())
    return res.data
