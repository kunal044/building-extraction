# 🏙️ Building Extraction from Satellite Images
### U-Net vs RSU-Net — Deep Learning Segmentation Pipeline

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary%20Segmentation-green?style=flat-square)

A complete deep learning pipeline that trains and compares two architectures —
**Standard U-Net** and **RSU-Net (Residual U-block U-Net)** — for pixel-level
building detection in satellite imagery.

---

## 📁 Project Structure

```
building-extraction/
│
├── models/
│   ├── unet_final.h5        ← trained U-Net
│   ├── rsunet_final.h5      ← trained RSU-Net
│   ├── UNet_best.h5         ← best checkpoint (ModelCheckpoint)
│   └── RSUNet_best.h5       ← best checkpoint (ModelCheckpoint)
│
├── outputs/
│   ├── model_comparison.csv ← test-set metric table
│   ├── metric_comparison.png
│   ├── error_overlay.png
│   └── training_curves.png
│
├── notebooks/
│   └── unet_vs_rsunet_building_extraction.ipynb
│
├── app.py                   ← Streamlit web app
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 Models

| Model | Architecture | Key Feature |
|---|---|---|
| **U-Net** | Encoder-Decoder + skip connections | Standard baseline |
| **RSU-Net** | U-Net with Residual U-blocks | Multi-scale context at every stage via mini encoder-decoder blocks + residual shortcuts |

Both models:
- Input: `128 × 128 × 3`
- Output: `128 × 128 × 1` with **Sigmoid** activation
- Same depth (4 encoder + bottleneck + 4 decoder stages)

---

## ⚙️ Training Setup

| Setting | Value |
|---|---|
| Loss | 0.5 × BCE + 0.5 × Dice |
| Optimizer | Adam (`lr=1e-4`) |
| Epochs | Up to 150 (EarlyStopping patience=10) |
| Batch size | 8 |
| Threshold | 0.5 |
| Split | 70% train / 20% val / 10% test |

**Augmentation:** Horizontal flip · Vertical flip · Rotation · Zoom · Brightness · Gaussian noise

---

## 📊 Metrics

All metrics computed at threshold = 0.5 on the held-out test set:

- Accuracy
- Precision
- Recall
- F1 Score
- IoU (Jaccard Index)

---

## 🚀 Running Locally

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/building-extraction.git
cd building-extraction
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add model files
Download your `.h5` files from Google Drive and place them in `models/`.

### 5. Launch the app
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🌐 Deployment

Deploy for free on **Streamlit Cloud**:

1. Push this repo to GitHub (models excluded via `.gitignore`)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → set main file as `app.py`
4. Upload model files via the app's file uploader or use Streamlit secrets

---

## 📦 Dataset

**Massachusetts Buildings Dataset** — Balraj98 on Kaggle  
High-resolution aerial images of Massachusetts with binary building annotations.

```
kaggle datasets download -d balraj98/massachusetts-buildings-dataset
```

---

## 📄 References

- Ronneberger et al. — *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015)
- Qin et al. — *U²-Net: Going Deeper with Nested U-Structure* (2020) — RSU block inspiration
