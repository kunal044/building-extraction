"""
🏙️ Satellite Building Extraction — Streamlit App
U-Net vs RSU-Net comparison interface
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras import backend as K

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Building Extractor | U-Net vs RSU-Net",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark satellite-map aesthetic
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    /* ── Root variables ── */
    :root {
        --bg:        #0d1117;
        --surface:   #161b22;
        --border:    #30363d;
        --unet:      #4C9BE8;
        --rsunet:    #E8834C;
        --accent:    #58d68d;
        --text:      #e6edf3;
        --muted:     #8b949e;
    }

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: var(--bg);
        color: var(--text);
    }
    .stApp { background-color: var(--bg); }

    /* ── Header ── */
    .hero {
        background: linear-gradient(135deg, #0d1117 0%, #1a2332 50%, #0d1117 100%);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(76,155,232,0.08) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero h1 {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        letter-spacing: -1px;
        color: var(--text);
    }
    .hero p {
        color: var(--muted);
        margin: 0;
        font-size: 0.95rem;
    }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 1px;
        margin-right: 6px;
    }
    .badge-unet   { background: rgba(76,155,232,0.15); color: var(--unet);   border: 1px solid rgba(76,155,232,0.3); }
    .badge-rsunet { background: rgba(232,131,76,0.15); color: var(--rsunet); border: 1px solid rgba(232,131,76,0.3); }
    .badge-binary { background: rgba(88,214,141,0.15); color: var(--accent); border: 1px solid rgba(88,214,141,0.3); }

    /* ── Cards ── */
    .card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .card-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 0.6rem;
    }

    /* ── Metric tiles ── */
    .metric-row { display: flex; gap: 10px; flex-wrap: wrap; margin: 0.8rem 0; }
    .metric-tile {
        flex: 1;
        min-width: 90px;
        background: var(--bg);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        text-align: center;
    }
    .metric-label {
        font-size: 0.65rem;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: var(--muted);
        font-family: 'Space Mono', monospace;
    }
    .metric-value {
        font-size: 1.4rem;
        font-weight: 600;
        font-family: 'Space Mono', monospace;
        margin-top: 2px;
    }
    .metric-delta {
        font-size: 0.7rem;
        margin-top: 2px;
    }

    /* ── Divider ── */
    .divider {
        height: 1px;
        background: var(--border);
        margin: 1.5rem 0;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: var(--surface);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] .stMarkdown p { color: var(--muted); font-size: 0.85rem; }

    /* ── Streamlit widget overrides ── */
    .stSlider > div > div { background: var(--border); }
    .stFileUploader { background: var(--surface); border: 2px dashed var(--border); border-radius: 10px; }
    div[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.8rem; }

    /* hide default streamlit branding */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Loss / metric functions (needed to load .h5 models)
# ─────────────────────────────────────────────────────────────────────────────
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (
        K.sum(y_true_f) + K.sum(y_pred_f) + smooth
    )

def bce_dice_loss(y_true, y_pred):
    bce  = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return 0.5 * bce + 0.5 * dice_loss(y_true, y_pred)

def iou_metric(y_true, y_pred, smooth=1e-6):
    y_pred_bin   = tf.cast(y_pred > 0.5, tf.float32)
    intersection = K.sum(y_true * y_pred_bin)
    union        = K.sum(y_true) + K.sum(y_pred_bin) - intersection
    return (intersection + smooth) / (union + smooth)

def f1_metric(y_true, y_pred, smooth=1e-6):
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    tp  = K.sum(y_true * y_pred_bin)
    fp  = K.sum((1 - y_true) * y_pred_bin)
    fn  = K.sum(y_true * (1 - y_pred_bin))
    p   = (tp + smooth) / (tp + fp + smooth)
    r   = (tp + smooth) / (tp + fn + smooth)
    return 2 * p * r / (p + r + smooth)

CUSTOM_OBJECTS = {
    "bce_dice_loss": bce_dice_loss,
    "iou_metric":    iou_metric,
    "f1_metric":     f1_metric,
}


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (cached — loads only once)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    """Load both models from the models/ directory."""
    unet_path   = os.path.join("models", "unet_final.h5")
    rsunet_path = os.path.join("models", "rsunet_final.h5")

    missing = []
    if not os.path.exists(unet_path):   missing.append(unet_path)
    if not os.path.exists(rsunet_path): missing.append(rsunet_path)
    if missing:
        return None, None, missing

    unet   = tf.keras.models.load_model(unet_path,   custom_objects=CUSTOM_OBJECTS, compile=False)
    rsunet = tf.keras.models.load_model(rsunet_path, custom_objects=CUSTOM_OBJECTS, compile=False)
    return unet, rsunet, []


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE = 128

def preprocess(image: Image.Image) -> np.ndarray:
    """Resize and normalise image to model input format."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(img, dtype=np.float32)[np.newaxis] / 255.0  # (1,128,128,3)

def predict(model, img_array: np.ndarray, threshold: float):
    """Run inference and return (binary_mask, probability_map)."""
    prob = model.predict(img_array, verbose=0)[0, ..., 0]  # (128,128)
    mask = (prob > threshold).astype(np.float32)
    return mask, prob

def compute_metrics_from_masks(gt: np.ndarray, pred: np.ndarray):
    """Pixel-level metrics from two binary masks."""
    yt = gt.flatten().astype(int)
    yp = pred.flatten().astype(int)
    tp = np.sum((yt == 1) & (yp == 1))
    fp = np.sum((yt == 0) & (yp == 1))
    fn = np.sum((yt == 1) & (yp == 0))
    tn = np.sum((yt == 0) & (yp == 0))
    acc  = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    iou  = tp / (tp + fp + fn + 1e-8)
    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "IoU": iou}


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers (return matplotlib figures → st.pyplot)
# ─────────────────────────────────────────────────────────────────────────────
def make_overlay_figure(img: np.ndarray, mask: np.ndarray, color: str, title: str):
    """Satellite image with semi-transparent mask overlay."""
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    display = img.copy()
    ax.imshow(display)
    colored = np.zeros((*mask.shape, 4))
    r, g, b = (0.30, 0.61, 0.91) if color == "blue" else (0.91, 0.52, 0.30)
    colored[mask == 1] = [r, g, b, 0.55]
    ax.imshow(colored)
    ax.set_title(title, color="white", fontsize=10, pad=6,
                 fontfamily="monospace", fontweight="bold")
    ax.axis("off")
    plt.tight_layout(pad=0.3)
    return fig

def make_error_figure(img: np.ndarray, gt: np.ndarray,
                       pred: np.ndarray, title: str):
    """TP/FP/FN error overlay figure."""
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    overlay = img.copy()
    tp = (gt == 1) & (pred == 1)
    fp = (gt == 0) & (pred == 1)
    fn = (gt == 1) & (pred == 0)
    overlay[tp] = [0.22, 0.78, 0.39]
    overlay[fp] = [0.91, 0.30, 0.30]
    overlay[fn] = [0.30, 0.61, 0.91]
    ax.imshow(overlay)
    ax.set_title(title, color="white", fontsize=10, pad=6,
                 fontfamily="monospace", fontweight="bold")
    ax.axis("off")
    tp_p = mpatches.Patch(color=(0.22, 0.78, 0.39), label=f"TP {tp.sum()}")
    fp_p = mpatches.Patch(color=(0.91, 0.30, 0.30), label=f"FP {fp.sum()}")
    fn_p = mpatches.Patch(color=(0.30, 0.61, 0.91), label=f"FN {fn.sum()}")
    ax.legend(handles=[tp_p, fp_p, fn_p], loc="lower right",
              fontsize=7, facecolor="#161b22", edgecolor="#30363d",
              labelcolor="white")
    plt.tight_layout(pad=0.3)
    return fig

def make_bar_figure(m_unet: dict, m_rsunet: dict):
    """Grouped bar chart comparing metrics."""
    names  = list(m_unet.keys())
    x      = np.arange(len(names))
    w      = 0.35
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#161b22")
    b1 = ax.bar(x - w/2, list(m_unet.values()),   w,
                color="#4C9BE8", alpha=0.9, label="U-Net",   edgecolor="#0d1117")
    b2 = ax.bar(x + w/2, list(m_rsunet.values()), w,
                color="#E8834C", alpha=0.9, label="RSU-Net", edgecolor="#0d1117")
    for bar in [*b1, *b2]:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=8,
                color="white", fontfamily="monospace")
    ax.set_xticks(x)
    ax.set_xticklabels(names, color="#8b949e", fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.tick_params(colors="#8b949e")
    ax.spines[:].set_color("#30363d")
    ax.set_facecolor("#161b22")
    ax.legend(fontsize=9, facecolor="#0d1117",
              edgecolor="#30363d", labelcolor="white")
    ax.yaxis.label.set_color("#8b949e")
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='font-family:Space Mono,monospace; font-size:1.1rem;
                font-weight:700; color:#e6edf3; margin-bottom:0.3rem;'>
        ⚙️ Controls
    </div>
    """, unsafe_allow_html=True)

    threshold = st.slider(
        "Prediction Threshold",
        min_value=0.1, max_value=0.9,
        value=0.5, step=0.05,
        help="Pixels above this probability are classified as buildings."
    )

    show_overlay    = st.checkbox("Show mask overlay",    value=True)
    show_error_map  = st.checkbox("Show error map (needs GT mask)", value=False)
    show_prob_map   = st.checkbox("Show probability heatmap", value=False)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("""
    <p style='font-size:0.8rem; color:#8b949e;'>
    <b style='color:#e6edf3;'>Models</b><br>
    U-Net — standard encoder-decoder<br><br>
    RSU-Net — Residual U-block U-Net with multi-scale context at every stage
    </p>
    <p style='font-size:0.8rem; color:#8b949e;'>
    <b style='color:#e6edf3;'>Loss</b><br>
    0.5 × BCE + 0.5 × Dice
    </p>
    <p style='font-size:0.8rem; color:#8b949e;'>
    <b style='color:#e6edf3;'>Input size</b><br>
    128 × 128 px (RGB)
    </p>
    """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Load saved comparison CSV if available
    csv_path = os.path.join("outputs", "model_comparison.csv")
    if os.path.exists(csv_path):
        st.markdown("<p style='font-size:0.8rem; color:#58d68d;'>✅ model_comparison.csv loaded</p>",
                    unsafe_allow_html=True)
        saved_df = pd.read_csv(csv_path, index_col=0)
        st.dataframe(saved_df.style.format("{:.4f}"), use_container_width=True)
    else:
        st.markdown("<p style='font-size:0.8rem; color:#8b949e;'>No model_comparison.csv found in outputs/</p>",
                    unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <h1>🏙️ Building Extraction</h1>
    <p>Satellite image segmentation &nbsp;·&nbsp; Binary classification &nbsp;·&nbsp; Massachusetts Buildings Dataset</p>
    <br>
    <span class='badge badge-unet'>U-NET</span>
    <span class='badge badge-rsunet'>RSU-NET</span>
    <span class='badge badge-binary'>BINARY SEG</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Loading models..."):
    unet, rsunet, missing = load_models()

if missing:
    st.error(f"❌ Model files not found: `{'`, `'.join(missing)}`  \n"
             f"Place your `.h5` files in the `models/` folder.")
    st.stop()

st.success("✅ Both models loaded successfully.", icon="🧠")


# ─────────────────────────────────────────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

col_upload, col_gt = st.columns([1, 1])
with col_upload:
    st.markdown("<div class='card-title'>📡 Upload Satellite Image</div>",
                unsafe_allow_html=True)
    uploaded_img = st.file_uploader(
        "Upload satellite image",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed"
    )

with col_gt:
    st.markdown("<div class='card-title'>🗺️ Upload Ground Truth Mask (optional)</div>",
                unsafe_allow_html=True)
    uploaded_gt = st.file_uploader(
        "Upload ground truth mask",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed"
    )

if not uploaded_img:
    st.markdown("""
    <div class='card' style='text-align:center; padding:3rem; color:#8b949e;'>
        <div style='font-size:2.5rem; margin-bottom:0.8rem;'>🛰️</div>
        <div style='font-family:Space Mono,monospace; font-size:0.9rem;'>
            Upload a satellite image above to run inference
        </div>
        <div style='font-size:0.8rem; margin-top:0.5rem;'>
            PNG or JPG · any resolution · auto-resized to 128×128
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
image    = Image.open(uploaded_img)
img_arr  = preprocess(image)
img_disp = np.array(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))) / 255.0

with st.spinner("Running inference on both models..."):
    unet_mask,   unet_prob   = predict(unet,   img_arr, threshold)
    rsunet_mask, rsunet_prob = predict(rsunet, img_arr, threshold)

# Ground truth (optional)
gt_mask = None
if uploaded_gt:
    gt_img  = Image.open(uploaded_gt).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    gt_mask = (np.array(gt_img) > 127).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PREDICTION GRID
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("<div class='card-title'>🔍 Prediction Results</div>",
            unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("<p style='text-align:center; font-family:Space Mono,monospace; "
                "font-size:0.75rem; color:#8b949e; letter-spacing:1px;'>ORIGINAL</p>",
                unsafe_allow_html=True)
    st.image(image, use_column_width=True)

with col2:
    if gt_mask is not None:
        st.markdown("<p style='text-align:center; font-family:Space Mono,monospace; "
                    "font-size:0.75rem; color:#58d68d; letter-spacing:1px;'>GROUND TRUTH</p>",
                    unsafe_allow_html=True)
        st.image(gt_mask, use_column_width=True, clamp=True)
    else:
        st.markdown("<p style='text-align:center; font-family:Space Mono,monospace; "
                    "font-size:0.75rem; color:#8b949e; letter-spacing:1px;'>NO GT MASK</p>",
                    unsafe_allow_html=True)
        st.info("Upload a ground truth mask to enable metrics & error maps.")

with col3:
    st.markdown("<p style='text-align:center; font-family:Space Mono,monospace; "
                "font-size:0.75rem; color:#4C9BE8; letter-spacing:1px;'>U-NET PREDICTION</p>",
                unsafe_allow_html=True)
    if show_overlay:
        fig = make_overlay_figure(img_disp, unet_mask, "blue", "U-Net Overlay")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.image(unet_mask, use_column_width=True, clamp=True)

with col4:
    st.markdown("<p style='text-align:center; font-family:Space Mono,monospace; "
                "font-size:0.75rem; color:#E8834C; letter-spacing:1px;'>RSU-NET PREDICTION</p>",
                unsafe_allow_html=True)
    if show_overlay:
        fig = make_overlay_figure(img_disp, rsunet_mask, "orange", "RSU-Net Overlay")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.image(rsunet_mask, use_column_width=True, clamp=True)


# ─────────────────────────────────────────────────────────────────────────────
# QUICK STATS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("<div class='card-title'>📊 Quick Stats</div>",
            unsafe_allow_html=True)

q1, q2, q3, q4, q5 = st.columns(5)
unet_cov   = unet_mask.mean() * 100
rsunet_cov = rsunet_mask.mean() * 100
agree      = np.mean(unet_mask == rsunet_mask) * 100
diff       = rsunet_cov - unet_cov

q1.metric("U-Net Coverage",   f"{unet_cov:.1f}%",   help="% pixels predicted as building")
q2.metric("RSU-Net Coverage", f"{rsunet_cov:.1f}%", delta=f"{diff:+.1f}% vs U-Net")
q3.metric("Agreement",        f"{agree:.1f}%",       help="% pixels where both models agree")
q4.metric("Threshold",        f"{threshold:.2f}")
q5.metric("Input size",       f"{IMG_SIZE}×{IMG_SIZE}")


# ─────────────────────────────────────────────────────────────────────────────
# PROBABILITY HEATMAPS (optional)
# ─────────────────────────────────────────────────────────────────────────────
if show_prob_map:
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='card-title'>🌡️ Probability Heatmaps</div>",
                unsafe_allow_html=True)
    h1, h2 = st.columns(2)
    with h1:
        fig, ax = plt.subplots(figsize=(4, 4))
        fig.patch.set_facecolor("#161b22")
        im = ax.imshow(unet_prob, cmap="plasma", vmin=0, vmax=1)
        ax.set_title("U-Net — Raw Probability", color="white",
                     fontfamily="monospace", fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with h2:
        fig, ax = plt.subplots(figsize=(4, 4))
        fig.patch.set_facecolor("#161b22")
        im = ax.imshow(rsunet_prob, cmap="plasma", vmin=0, vmax=1)
        ax.set_title("RSU-Net — Raw Probability", color="white",
                     fontfamily="monospace", fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS & ERROR MAP (only if GT mask uploaded)
# ─────────────────────────────────────────────────────────────────────────────
if gt_mask is not None:
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='card-title'>📏 Metrics vs Ground Truth</div>",
                unsafe_allow_html=True)

    m_unet   = compute_metrics_from_masks(gt_mask, unet_mask)
    m_rsunet = compute_metrics_from_masks(gt_mask, rsunet_mask)

    # Metric tiles
    metric_names = list(m_unet.keys())
    cols = st.columns(len(metric_names))
    for col, name in zip(cols, metric_names):
        u_val = m_unet[name]
        r_val = m_rsunet[name]
        delta = r_val - u_val
        col.metric(
            label=name,
            value=f"U {u_val:.3f}",
            delta=f"RSU {r_val:.3f} ({delta:+.3f})",
        )

    # Bar chart
    st.markdown("<br>", unsafe_allow_html=True)
    fig = make_bar_figure(m_unet, m_rsunet)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Comparison DataFrame
    df = pd.DataFrame({
        "U-Net":   m_unet,
        "RSU-Net": m_rsunet,
        "Δ":       {k: m_rsunet[k] - m_unet[k] for k in m_unet}
    }).T
    st.dataframe(df.style.format("{:.4f}").background_gradient(
        cmap="Blues", subset=list(m_unet.keys())
    ), use_container_width=True)

    # Error maps
    if show_error_map:
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>🔴 Error Maps — Green=TP · Red=FP · Blue=FN</div>",
                    unsafe_allow_html=True)
        e1, e2 = st.columns(2)
        with e1:
            fig = make_error_figure(img_disp, gt_mask, unet_mask,   "U-Net Errors")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with e2:
            fig = make_error_figure(img_disp, gt_mask, rsunet_mask, "RSU-Net Errors")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# SAVED TRAINING PLOTS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("<div class='card-title'>📈 Training History (from outputs/)</div>",
            unsafe_allow_html=True)

plot_files = {
    "metric_comparison.png" : "Test Set Metric Comparison",
    "error_overlay.png"     : "Error Overlay (Test Set)",
    "training_curves.png"   : "Training Curves",
    "sample_images.png"     : "Sample Images",
}

found = [(f, t) for f, t in plot_files.items()
         if os.path.exists(os.path.join("outputs", f))]

if found:
    cols = st.columns(min(len(found), 2))
    for i, (fname, title) in enumerate(found):
        with cols[i % 2]:
            st.markdown(f"<p style='font-size:0.8rem; color:#8b949e; "
                        f"font-family:Space Mono,monospace;'>{title}</p>",
                        unsafe_allow_html=True)
            st.image(os.path.join("outputs", fname), use_column_width=True)
else:
    st.info("No output plots found in `outputs/`. "
            "Run the notebook first and copy the saved PNGs to `outputs/`.")


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("""
<p style='text-align:center; font-size:0.78rem; color:#8b949e;
   font-family:Space Mono,monospace;'>
    Building Extraction · U-Net vs RSU-Net · Massachusetts Buildings Dataset ·
    TensorFlow/Keras · Streamlit
</p>
""", unsafe_allow_html=True)
