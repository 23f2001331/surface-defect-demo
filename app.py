"""Streamlit demo: upload a surface strip image, see the four defect masks."""
import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from model import build_model

WIDTH, HEIGHT = 800, 128
NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLOR_NAMES = ["red", "green", "blue", "orange"]
COLORS = np.array([[255, 0, 0], [0, 200, 140], [0, 90, 255], [255, 150, 0]], dtype=np.float32)
# Per-class settings tuned on the validation set (postprocess.json of the training run).
THRESHOLDS = [0.20, 0.15, 0.15, 0.20]
MIN_AREAS = [50, 100, 100, 100]  # pixels; smaller blobs are removed


@st.cache_resource
def load_model():
    model = build_model()
    model.load_state_dict(torch.load("weights.pt", map_location="cpu", weights_only=True))
    return model.eval()


def preprocess(gray):
    """Same as training: grayscale scaled to [0, 1], shape (1, 1, 128, 800)."""
    return torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None]


def clean_mask(prob, threshold, min_area):
    mask = prob >= threshold
    if min_area > 0 and mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        mask = keep[labels]
    return mask


def predict(image):
    """PIL image -> (800x128 overlay image, one boolean mask per class)."""
    gray = np.array(image.convert("L").resize((WIDTH, HEIGHT)))
    x = preprocess(gray)
    model = load_model()
    # Flip test-time augmentation, as used for the competition submission.
    flips = [(), (-1,), (-2,), (-2, -1)]
    with torch.inference_mode():
        total = sum(torch.sigmoid(model(x.flip(d) if d else x)).flip(d) if d else torch.sigmoid(model(x))
                    for d in flips)
    probs = (total / len(flips))[0].numpy()

    masks = [clean_mask(p, t, a) for p, t, a in zip(probs, THRESHOLDS, MIN_AREAS)]
    overlay = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    for mask, color in zip(masks, COLORS):
        overlay[mask] = 0.5 * overlay[mask] + 0.5 * color
    return Image.fromarray(overlay.astype(np.uint8)), masks


st.title("Industrial surface defect segmentation")
st.write("Legend: " + ", ".join(f"**{n}** {c}" for n, c in zip(NAMES, COLOR_NAMES)))
upload = st.file_uploader("Surface image", type=["png", "jpg", "jpeg"])
if upload is not None:
    image = Image.open(upload)
    st.image(image, caption="Input", width="stretch")
    if st.button("Predict"):
        result, masks = predict(image)
        st.image(result, caption="Predicted masks", width="stretch")
        found = [f"{n}: {int(m.sum())} pixels" for n, m in zip(NAMES, masks) if m.any()]
        st.write("; ".join(found) if found else "No defects found.")
