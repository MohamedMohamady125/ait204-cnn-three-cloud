"""FastAPI model tier for the three-cloud CNN image classifier.

Streamlit posts image uploads here as multipart form data; this
service classifies them, renders Grad-CAM, and logs hash-only
metadata to Supabase. No raw image bytes are ever stored.
"""

from __future__ import annotations

import os
import subprocess

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

from api import db, inference
from shared.labels import CLASSES

TAGS = [
    {"name": "inference", "description": "Classify images and explain "
     "the decision with Grad-CAM."},
    {"name": "data", "description": "Training runs and the anonymized "
     "prediction log, read from Supabase."},
    {"name": "ops", "description": "Health and build metadata."},
]

app = FastAPI(
    title="Three-Cloud CNN Image Classifier API",
    description="Model tier: serves a CIFAR-10 CNN with Grad-CAM "
    "explanations, backed by Supabase Postgres.",
    version="1.0.0",
    openapi_tags=TAGS,
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def _git_sha() -> str:
    sha = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_SHA")
    if sha:
        return sha
    try:
        return (subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode().strip())
    except Exception:
        return "unknown"


@app.post("/predict", tags=["inference"])
async def predict(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="image larger than 5 MB")
    try:
        result = inference.predict(data)
    except Exception:
        raise HTTPException(status_code=422,
                            detail="file could not be decoded as an image")

    run_id = db.serving_run_id(inference.SERVING_MODEL)
    if run_id is None:
        raise HTTPException(status_code=503,
                            detail="no training run registered in Supabase")

    db.upsert_image_metadata(result.image_hash, result.width,
                             result.height, result.label)
    db.insert_prediction(result.image_hash, result.label,
                         result.top5, run_id)

    return {
        "label": result.label,
        "probabilities": result.probabilities,
        "top5": result.top5,
        "gradcam_png_b64": result.gradcam_png_b64,
        "image_hash": result.image_hash,
        "served_by_run_id": run_id,
        "model_name": inference.SERVING_MODEL,
    }


@app.get("/runs", tags=["data"])
def runs(limit: int = 20) -> list[dict]:
    return db.list_runs(limit=min(limit, 100))


@app.get("/predictions", tags=["data"])
def predictions(limit: int = 50) -> list[dict]:
    return db.list_predictions(limit=min(limit, 200))


@app.get("/classes", tags=["inference"])
def classes() -> list[str]:
    return CLASSES


@app.get("/healthz", tags=["ops"])
def healthz() -> dict:
    try:
        inference.get_model(inference.SERVING_MODEL)
        model_ok = True
    except Exception:
        model_ok = False
    supabase_ok = db.ping()
    if not (model_ok and supabase_ok):
        raise HTTPException(status_code=503, detail={
            "model_loader": model_ok, "supabase": supabase_ok})
    return {"status": "ok", "model_loader": model_ok,
            "supabase": supabase_ok}


@app.get("/version", tags=["ops"])
def version() -> dict:
    return {
        "git_sha": _git_sha(),
        "pytorch_version": torch.__version__,
        "serving_model": inference.SERVING_MODEL,
        "supabase_project_ref": db.project_ref(),
    }
