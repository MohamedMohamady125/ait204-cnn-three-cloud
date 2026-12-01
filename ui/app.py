"""Streamlit UI for the three-cloud CNN image classifier.

This process contains no model code and no SQL. Every classification
goes over HTTPS to the FastAPI tier; the Recent Classifications tab
reads Supabase through the read-only anon key.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def _secret(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return default


API_URL = _secret("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = _secret("SUPABASE_URL").rstrip("/")
SUPABASE_ANON_KEY = _secret("SUPABASE_ANON_KEY")

st.set_page_config(page_title="CNN Image Classifier", page_icon="🖼️",
                   layout="wide")
st.title("Three-Cloud CNN Image Classifier")
st.caption("Streamlit UI → FastAPI model tier → Supabase Postgres. "
           "A CNN does not see the way you do: check the Grad-CAM heatmap "
           "before you trust the label.")

tab_concepts, tab_try, tab_compare, tab_recent, tab_card = st.tabs(
    ["Concepts", "Try It", "Compare Models", "Recent Classifications",
     "Model Card"])


# ---------------------------------------------------------------- Concepts
with tab_concepts:
    st.header("What a CNN computes")

    st.subheader("The convolution operation")
    st.markdown(
        "A convolutional layer slides a small learned kernel over the "
        "image. Each output value is a dot product between the kernel "
        "and one patch of the input:")
    st.latex(r"""
        (X * K)_{i,j} \;=\; \sum_{c=1}^{C}\sum_{m=0}^{k-1}\sum_{n=0}^{k-1}
        X_{c,\,i+m,\,j+n}\; K_{c,m,n} \;+\; b
    """)
    st.markdown(
        "The same kernel is reused at every location (weight sharing), so "
        "the layer detects a pattern wherever it appears, with far fewer "
        "parameters than a fully connected layer.")

    st.subheader("The receptive field")
    st.markdown(
        "The receptive field is the patch of input pixels that can "
        "influence one activation. It grows layer by layer:")
    st.latex(r"""
        r_l \;=\; r_{l-1} \;+\; (k_l - 1)\prod_{i=1}^{l-1} s_i
    """)
    st.markdown(
        "with kernel size $k_l$, stride $s_i$, and $r_0 = 1$. In our "
        "improved network, three 2x2 pooling stages let the last "
        "convolution see most of the 32x32 image at once. That is why "
        "late layers can respond to whole objects, not just edges.")

    st.subheader("Grad-CAM, derived")
    st.markdown(
        "Let $y^c$ be the score for class $c$ before softmax and $A^k$ "
        "the $k$-th feature map of the last conv layer. Grad-CAM first "
        "measures how much each map matters to the class, by averaging "
        "the gradient over all spatial positions:")
    st.latex(r"""
        \alpha_k^c \;=\; \frac{1}{Z}\sum_i \sum_j
        \frac{\partial y^c}{\partial A^k_{ij}}
    """)
    st.markdown(
        "then combines the maps with those weights and keeps only the "
        "positive evidence:")
    st.latex(r"""
        L^c_{\text{Grad-CAM}} \;=\;
        \mathrm{ReLU}\!\left(\sum_k \alpha_k^c\, A^k\right)
    """)
    st.markdown(
        "The result is upsampled onto the input image as a heatmap. Red "
        "regions are pixels whose activations pushed the score for the "
        "predicted class up. If the red sits on the background instead "
        "of the object, the model is right for the wrong reasons; that "
        "is exactly the failure mode this demo exists to teach.")


# ------------------------------------------------------------------ Try It
with tab_try:
    st.header("Classify an image")
    st.markdown("Upload a photo. The model was trained on CIFAR-10, so it "
                "can only answer with one of ten classes: airplane, "
                "automobile, bird, cat, deer, dog, frog, horse, ship, "
                "truck.")

    upload = st.file_uploader("Image (PNG or JPG, max 5 MB)",
                              type=["png", "jpg", "jpeg"])
    if upload is not None and st.button("Classify", type="primary"):
        data = upload.getvalue()
        with st.spinner("Asking the model..."):
            try:
                resp = requests.post(
                    f"{API_URL}/predict",
                    files={"file": (upload.name, data, upload.type)},
                    timeout=120,
                )
            except requests.RequestException:
                st.error("Could not reach the model API. It may be waking "
                         "up. Try again in a few seconds.")
                resp = None
        if resp is not None:
            if resp.status_code != 200:
                st.error(f"API error {resp.status_code}: {resp.text[:300]}")
            else:
                st.session_state["last_prediction"] = resp.json()
                st.session_state["last_image"] = data

    result = st.session_state.get("last_prediction")
    if result:
        st.success(f"Predicted class: **{result['label']}** "
                   f"({result['top5'][0]['prob']:.1%} confidence)")
        col_img, col_cam = st.columns(2)
        with col_img:
            st.subheader("Your image")
            st.image(st.session_state["last_image"],
                     use_container_width=True)
        with col_cam:
            st.subheader("Where the model looked (Grad-CAM)")
            st.image(base64.b64decode(result["gradcam_png_b64"]),
                     use_container_width=True)
            st.caption("Red pixels raised the score of the predicted "
                       "class the most.")

        st.subheader("Top-5 probabilities")
        top5 = pd.DataFrame(result["top5"])
        top5["prob"] = top5["prob"].map(lambda p: f"{p:.2%}")
        st.table(top5.rename(columns={"label": "class",
                                      "prob": "probability"}))

        probs = pd.Series(result["probabilities"]).sort_values()
        st.bar_chart(probs)
        st.caption(f"Served by run `{result['served_by_run_id'][:8]}…` "
                   f"({result['model_name']} model). Only the SHA-256 "
                   "hash of your image was logged, never the pixels.")


# ---------------------------------------------------------- Compare Models
with tab_compare:
    st.header("Baseline vs. improved")

    runs_rows: list[dict] = []
    try:
        runs_rows = requests.get(f"{API_URL}/runs", timeout=30).json()
    except requests.RequestException:
        st.warning("Could not load runs from the API right now.")

    if runs_rows:
        summary = []
        for r in runs_rows:
            tm = r.get("test_metrics") or {}
            summary.append({
                "model": r["model_name"],
                "test top-1 accuracy": tm.get("test_top1_acc"),
                "epochs": r["epochs"],
                "lr": r["lr"],
                "batch size": r["batch_size"],
                "techniques": ", ".join(r.get("techniques") or [])
                or "none (plain baseline)",
                "run id": r["id"][:8] + "…",
            })
        st.subheader("Training runs (from the runs table)")
        st.dataframe(pd.DataFrame(summary), use_container_width=True,
                     hide_index=True)

    gallery_path = ROOT / "docs/gallery/gallery.json"
    if gallery_path.exists():
        gallery = json.loads(gallery_path.read_text())
        st.subheader("Held-out test gallery")
        st.markdown("Six images the improved model classifies correctly "
                    "and six it gets wrong, with both models' answers. "
                    "Wrong answers are marked ❌.")
        for group, title in (("correct", "Improved model: correct"),
                             ("incorrect", "Improved model: incorrect")):
            st.markdown(f"**{title}**")
            items = [g for g in gallery if g["group"] == group]
            cols = st.columns(len(items))
            for col, item in zip(cols, items):
                with col:
                    st.image(str(ROOT / "docs/gallery" / item["file"]),
                             use_container_width=True)
                    st.caption(f"true: **{item['true_label']}**")
                    for m in ("baseline", "improved"):
                        pred = item[m]
                        mark = ("✅" if pred["predicted"] ==
                                item["true_label"] else "❌")
                        st.caption(f"{m}: {pred['predicted']} "
                                   f"{pred['prob']:.0%} {mark}")
    else:
        st.info("Gallery not found in this deployment.")


# -------------------------------------------------- Recent Classifications
with tab_recent:
    st.header("Recent classifications (anonymized)")
    st.markdown("Live from Supabase with the read-only anon key. Only "
                "image hashes are stored, never the images themselves. "
                "Click a column header to sort.")

    if not (SUPABASE_URL and SUPABASE_ANON_KEY):
        st.warning("Supabase credentials are not configured for the UI.")
    else:
        try:
            resp = requests.get(
                f"{SUPABASE_URL}/rest/v1/predictions",
                params={
                    "select": "created_at,predicted_label,image_hash,"
                              "top5,served_by_run_id,"
                              "runs(model_name,dataset)",
                    "order": "created_at.desc",
                    "limit": "100",
                },
                headers={"apikey": SUPABASE_ANON_KEY,
                         "Authorization": f"Bearer {SUPABASE_ANON_KEY}"},
                timeout=30,
            )
            rows = resp.json() if resp.status_code == 200 else []
        except requests.RequestException:
            rows = []

        if not rows:
            st.info("No classifications yet. Be the first: use the "
                    "Try It tab.")
        else:
            table = pd.DataFrame([{
                "when (UTC)": r["created_at"][:19].replace("T", " "),
                "predicted": r["predicted_label"],
                "top-1 prob": (r["top5"][0]["prob"]
                               if r.get("top5") else None),
                "image hash": r["image_hash"][:12] + "…",
                "model": (r.get("runs") or {}).get("model_name", "?"),
                "run": r["served_by_run_id"][:8] + "…",
            } for r in rows])
            st.dataframe(table, use_container_width=True, hide_index=True)

            st.subheader("Class distribution")
            counts = table["predicted"].value_counts()
            st.bar_chart(counts)

            picked = st.selectbox(
                "Drill into the run behind a classification",
                options=table["run"].unique().tolist())
            if picked and runs_rows:
                full = next((r for r in runs_rows
                             if r["id"].startswith(picked[:8])), None)
                if full:
                    tm = full.get("test_metrics") or {}
                    st.markdown(
                        f"Run `{full['id']}`: **{full['model_name']}** on "
                        f"{full['dataset']}, {full['epochs']} epochs, "
                        f"lr {full['lr']}, batch {full['batch_size']}, "
                        f"test top-1 accuracy "
                        f"**{tm.get('test_top1_acc', 0):.2%}**. Weights: "
                        f"`{full['weights_pointer']}`")


# -------------------------------------------------------------- Model Card
with tab_card:
    card = ROOT / "model_card.md"
    if card.exists():
        st.markdown(card.read_text())
    else:
        st.info("model_card.md not found.")
