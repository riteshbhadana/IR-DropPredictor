import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt
import os, sys
from pathlib import Path

# Add src/ to Python path so we can import model.py
sys.path.append(os.path.abspath("../src"))

from model import UNet

# --------- CONFIG ---------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = os.path.abspath("../src/checkpoints/best_unet.pth")

# ⭐ FIX: Absolute path to dataset
DATASET_DIR = r"C:\Users\ACER\Documents\ir_drop_project\src\dataset"

SAMPLE_LIMIT = 2000

st.set_page_config(page_title="AI IR-Drop Predictor", layout="wide")

# --------- LOAD MODEL ---------
@st.cache_resource
def load_model():
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    if "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model

model = load_model()

st.markdown(
    "<h1 style='text-align:center; color:#0b6e4f;'>⚡ AI IR-Drop Predictor</h1>"
    "<p style='text-align:center; color:#666;'>style demo — upload maps or load samples</p>",
    unsafe_allow_html=True,
)
st.write("")

st.write("Upload `.npy` maps **or** auto-load samples from the dataset.")

# --------------------------------------------------------
# SIDEBAR — Sample Loader (Clean)
# --------------------------------------------------------
st.sidebar.header("Sample Loader")
use_sample = st.sidebar.checkbox("Use dataset samples", value=True)

sample_index = None
sample_list = []

if use_sample and os.path.isdir(DATASET_DIR):
    pg_dir = os.path.join(DATASET_DIR, "input_power_grid")
    files = sorted([f for f in os.listdir(pg_dir) if f.endswith(".npy")])
    sample_list = [os.path.splitext(f)[0] for f in files][:SAMPLE_LIMIT]

    st.sidebar.success(f"Detected samples: {len(sample_list)}")

    if len(sample_list) > 0:
        sample_choice = st.sidebar.selectbox("Pick sample index", sample_list)

        if st.sidebar.button("Auto-load sample"):
            sample_index = sample_choice

# --------------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    uploaded_pg = st.file_uploader("Upload power_grid.npy", type=["npy"], key="pg")
with col2:
    uploaded_cd = st.file_uploader("Upload cell_density.npy", type=["npy"], key="cd")
with col3:
    uploaded_sw = st.file_uploader("Upload switching.npy", type=["npy"], key="sw")


# --------------------------------------------------------
# ⭐ FULL FIX: Flexible Label Finder (works for 999.npy)
# --------------------------------------------------------
def find_label_file(idx):
    labels_dir = os.path.join(DATASET_DIR, "labels_ir_drop")

    if not os.path.exists(labels_dir):
        return None

    idx = str(idx).strip()

    for f in os.listdir(labels_dir):
        fname = f.replace(".npy", "")
        if idx == fname or idx in fname:   # match partial names too
            return os.path.join(labels_dir, f)

    return None


# --------------------------------------------------------
# LOAD SAMPLE FROM DATASET
# --------------------------------------------------------
def load_sample_arrays(idx_name):
    try:
        idx_name = str(idx_name).strip()

        pg = np.load(os.path.join(DATASET_DIR, "input_power_grid", f"{idx_name}.npy"))
        cd = np.load(os.path.join(DATASET_DIR, "input_cell_density", f"{idx_name}.npy"))
        sw = np.load(os.path.join(DATASET_DIR, "input_switching", f"{idx_name}.npy"))

        # Auto-detect label file
        label_path = find_label_file(idx_name)
        label = np.load(label_path) if label_path else None

        return pg, cd, sw, label

    except Exception as e:
        st.error(f"Error loading sample {idx_name}: {e}")
        return None, None, None, None


uploaded_label = None

if sample_index is not None:
    pg, cd, sw, uploaded_label = load_sample_arrays(sample_index)
    uploaded_pg = pg
    uploaded_cd = cd
    uploaded_sw = sw


# --------------------------------------------------------
# PREDICTION
# --------------------------------------------------------
if st.button("Predict IR-Drop"):

    # Dataset sample
    if sample_index is not None and isinstance(uploaded_pg, np.ndarray):
        pg = uploaded_pg
        cd = uploaded_cd
        sw = uploaded_sw
        true_label = uploaded_label

    else:
        # Uploaded files
        if not (uploaded_pg and uploaded_cd and uploaded_sw):
            st.error("Upload 3 input files OR choose a dataset sample.")
            st.stop()

        pg = np.load(uploaded_pg)
        cd = np.load(uploaded_cd)
        sw = np.load(uploaded_sw)
        true_label = None

    if not (pg.shape == cd.shape == sw.shape):
        st.error("Input maps must have the same shape.")
        st.stop()

    X = np.stack([pg, cd, sw]).astype(np.float32)
    X_t = torch.tensor(X).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(X_t).squeeze().cpu().numpy()

    # --------------------------------------------------------
    # DISPLAY INPUTS
    # --------------------------------------------------------
    st.subheader("Input Maps")
    a, b, c = st.columns(3)

    with a:
        st.caption("Power Grid")
        plt.imshow(pg, cmap="inferno")
        plt.axis("off")
        st.pyplot(plt)

    with b:
        st.caption("Cell Density")
        plt.imshow(cd, cmap="inferno")
        plt.axis("off")
        st.pyplot(plt)

    with c:
        st.caption("Switching Activity")
        plt.imshow(sw, cmap="inferno")
        plt.axis("off")
        st.pyplot(plt)

    # --------------------------------------------------------
    # PREDICTION VISUALS
    # --------------------------------------------------------
    st.subheader("Prediction")

    c1, c2, c3 = st.columns(3)

    # True IR-drop
    with c1:
        st.caption("True IR-Drop")
        if true_label is not None:
            plt.imshow(true_label, cmap="inferno")
            plt.axis("off")
            st.pyplot(plt)
        else:
            st.info("Ground truth not available.")

    # Predicted IR-drop
    with c2:
        st.caption("Predicted IR-Drop")
        plt.imshow(pred, cmap="inferno")
        plt.axis("off")
        st.pyplot(plt)

    # Difference map
    with c3:
        st.caption("Difference Map (True - Pred)")
        if true_label is not None:
            diff = true_label - pred
            plt.imshow(diff, cmap="bwr")
            plt.axis("off")
            st.pyplot(plt)
        else:
            st.info("Difference requires ground truth.")

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------
    st.subheader("📊 IR-Drop Summary Report")

    max_drop = float(pred.max())
    avg_drop = float(pred.mean())
    hotspots = int(np.sum(pred > 0.7))

    if max_drop < 0.3:
        risk = "LOW RISK"
    elif max_drop < 0.6:
        risk = "MODERATE RISK"
    else:
        risk = "HIGH RISK"

    summary = f"""
### 🔎 IR-DROP SUMMARY  
- **Max IR-Drop:** {max_drop:.4f}  
- **Avg IR-Drop:** {avg_drop:.4f}  
- **Hotspots (>0.7):** {hotspots}  
- **Risk Level:** **{risk}**
"""

    st.markdown(summary)

    # Save summary
    with open("ir_drop_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)

    with open("ir_drop_summary.txt", "rb") as f:
        st.download_button("📄 Download Summary", f, "ir_drop_summary.txt")

    st.success("Prediction Completed Successfully!")
