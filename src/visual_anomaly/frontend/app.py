"""Streamlit demo.

    streamlit run src/visual_anomaly/frontend/app.py

Talks to the FastAPI service over HTTP rather than importing the model directly, so
what the demo exercises is the same code path a real client would use -- if the API
contract breaks, the demo breaks, instead of quietly working via a back door.
"""

from __future__ import annotations

import base64
import io
import os

import requests
import streamlit as st
from PIL import Image

API_URL = os.environ.get("VA_API_URL", "http://localhost:8000")
TIMEOUT = 60

st.set_page_config(page_title="Visual Anomaly Detection", page_icon="🔍", layout="wide")


@st.cache_data(ttl=30)
def fetch_health(api_url: str) -> dict | None:
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


@st.cache_data(ttl=30)
def fetch_categories(api_url: str) -> list[dict]:
    try:
        response = requests.get(f"{api_url}/categories", timeout=10)
        response.raise_for_status()
        return response.json()["categories"]
    except requests.RequestException:
        return []


def decode(payload: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(payload)))


st.title("Visual Anomaly Detection")
st.caption(
    "PaDiM on frozen ResNet-18 features. Fitted on defect-free images only — "
    "the model has never seen a labelled defect."
)

with st.sidebar:
    st.header("Service")
    api_url = st.text_input("API URL", value=API_URL)
    health = fetch_health(api_url)

    if health is None:
        st.error("API unreachable")
        st.code("uvicorn visual_anomaly.api.main:app --port 8000", language="bash")
        st.stop()
    if not health["ready"]:
        st.warning("API is up but has no fitted artifacts.")
        st.caption(f"Looked in `{health['artifacts_dir']}`")
        st.markdown("Run the Kaggle notebook and unpack `artifacts.zip` — see `docs/kaggle.md`.")
        st.stop()

    st.success(f"{health['n_categories']} categories · {health['device']}")

categories = fetch_categories(api_url)
if not categories:
    st.error("No categories returned by the API.")
    st.stop()

names = [c["category"] for c in categories]
left, right = st.columns([1, 2])

with left:
    category = st.selectbox("Product category", names)
    info = next(c for c in categories if c["category"] == category)

    st.metric("Decision threshold", f"{info['threshold']:.2f}")
    if info.get("image_auroc") is not None:
        st.metric("Image AUROC (test split)", f"{info['image_auroc']:.4f}")
    if info.get("pixel_auroc") is not None:
        st.metric("Pixel AUROC (test split)", f"{info['pixel_auroc']:.4f}")
    st.caption(
        f"Fitted on {info['n_fit_images']} normal images; threshold calibrated on "
        f"{info['n_calib_images']} held-out normal images."
    )

    uploaded = st.file_uploader("Image to inspect", type=["png", "jpg", "jpeg", "bmp"])

with right:
    if uploaded is None:
        st.info("Upload an image to inspect. Use a test image from the chosen category.")
        st.stop()

    with st.spinner("Scoring…"):
        try:
            response = requests.post(
                f"{api_url}/predict",
                files={"file": (uploaded.name, uploaded.getvalue())},
                data={"category": category, "include_heatmap": "true"},
                timeout=TIMEOUT,
            )
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    if response.status_code != 200:
        st.error(f"{response.status_code}: {response.json().get('detail', response.text)}")
        st.stop()

    result = response.json()

    if result["is_anomalous"]:
        st.error(
            f"ANOMALY — score {result['anomaly_score']:.2f} vs threshold {result['threshold']:.2f}"
        )
    else:
        st.success(
            f"NORMAL — score {result['anomaly_score']:.2f} vs threshold {result['threshold']:.2f}"
        )

    ratio = result.get("score_ratio")
    if ratio is not None:
        st.progress(min(ratio / 2.0, 1.0), text=f"score / threshold = {ratio:.2f}")

    image_column, heat_column = st.columns(2)
    with image_column:
        st.image(decode(result["input_png_base64"]), caption="Input (preprocessed)")
    with heat_column:
        st.image(
            decode(result["heatmap_png_base64"]),
            caption="Mahalanobis anomaly map; white outline marks pixels over threshold",
        )

    st.caption(
        f"Hottest pixel at (row, col) = {tuple(result['peak_location'])}. "
        "The map is the model's own distance field, not a post-hoc saliency method."
    )

    with st.expander("Raw response"):
        st.json({k: v for k, v in result.items() if not k.endswith("_base64")})
