"""
🌍 Air Quality Prediction Dashboard
=====================================
A professional Streamlit dashboard for predicting Air Quality Index (AQI)
using trained machine learning models. Features real-time single predictions,
batch CSV processing, interactive visualizations, and a beautiful modern UI.

Author  : Avni S.
Project : AQI Prediction (Portfolio)
"""

import sys
import os
import io
import math
from pathlib import Path
from datetime import datetime

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
import joblib

# ─────────────────────────────────────────────
# PATH SETUP — so we can import from src/
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"

# ─────────────────────────────────────────────
# TRY IMPORTING src modules (graceful fallback)
# ─────────────────────────────────────────────
_SRC_AVAILABLE = False
try:
    from src.prediction import load_model, predict_aqi, classify_aqi, get_aqi_color, batch_predict
    from src.preprocessing import scale_features_transform
    _SRC_AVAILABLE = True
except ImportError:
    pass

# ─────────────────────────────────────────────
# BUILT-IN AQI LOGIC (fallback when src/ is absent)
# ─────────────────────────────────────────────
AQI_CATEGORIES = [
    {"label": "Good",          "range": (0, 50),    "color": "#009966", "emoji": "🟢", "advice": "Air quality is satisfactory. Enjoy outdoor activities!"},
    {"label": "Satisfactory",  "range": (51, 100),  "color": "#58bc5e", "emoji": "🟡", "advice": "Acceptable quality. Sensitive people should limit prolonged outdoor exertion."},
    {"label": "Moderate",      "range": (101, 200), "color": "#ffde33", "emoji": "🟠", "advice": "May cause discomfort to people with breathing problems."},
    {"label": "Poor",          "range": (201, 300), "color": "#ff9933", "emoji": "🔴", "advice": "May cause breathing discomfort on prolonged exposure."},
    {"label": "Very Poor",     "range": (301, 400), "color": "#cc0033", "emoji": "🟣", "advice": "May cause respiratory illness on prolonged exposure."},
    {"label": "Severe",        "range": (401, 500), "color": "#7e0023", "emoji": "⚫", "advice": "Health alert! Everyone may experience serious health effects."},
]

def _classify_aqi(value: float) -> dict:
    """Classify an AQI value into a category dict."""
    for cat in AQI_CATEGORIES:
        lo, hi = cat["range"]
        if lo <= value <= hi:
            return cat
    if value > 500:
        return AQI_CATEGORIES[-1]
    return AQI_CATEGORIES[0]

def _get_aqi_color(category_label: str) -> str:
    for cat in AQI_CATEGORIES:
        if cat["label"] == category_label:
            return cat["color"]
    return "#999999"

# ─────────────────────────────────────────────
# FEATURE DEFINITIONS
# ─────────────────────────────────────────────
FEATURE_CONFIG = {
    "PM2.5":       {"min": 0.0, "max": 500.0, "default": 50.0,  "unit": "µg/m³", "icon": "🌫️"},
    "PM10":        {"min": 0.0, "max": 600.0, "default": 80.0,  "unit": "µg/m³", "icon": "💨"},
    "NO":          {"min": 0.0, "max": 150.0, "default": 15.0,  "unit": "µg/m³", "icon": "🧪"},
    "NO2":         {"min": 0.0, "max": 200.0, "default": 25.0,  "unit": "µg/m³", "icon": "🧪"},
    "NOx":         {"min": 0.0, "max": 300.0, "default": 35.0,  "unit": "ppb",    "icon": "⚗️"},
    "NH3":         {"min": 0.0, "max": 200.0, "default": 20.0,  "unit": "µg/m³", "icon": "🔬"},
    "CO":          {"min": 0.0, "max": 20.0,  "default": 1.5,   "unit": "mg/m³",  "icon": "☁️"},
    "SO2":         {"min": 0.0, "max": 100.0, "default": 12.0,  "unit": "µg/m³", "icon": "🏭"},
    "O3":          {"min": 0.0, "max": 250.0, "default": 40.0,  "unit": "µg/m³", "icon": "🌞"},
    "Benzene":     {"min": 0.0, "max": 30.0,  "default": 3.0,   "unit": "µg/m³", "icon": "⚠️"},
    "Toluene":     {"min": 0.0, "max": 50.0,  "default": 8.0,   "unit": "µg/m³", "icon": "🛢️"},
    "Xylene":      {"min": 0.0, "max": 30.0,  "default": 2.0,   "unit": "µg/m³", "icon": "🧫"},
    "Temperature": {"min": -10.0,"max": 50.0, "default": 28.0,  "unit": "°C",     "icon": "🌡️"},
    "Humidity":    {"min": 0.0, "max": 100.0, "default": 55.0,  "unit": "%",      "icon": "💧"},
    "Wind_Speed":  {"min": 0.0, "max": 50.0,  "default": 8.0,   "unit": "km/h",   "icon": "🍃"},
}

FEATURE_NAMES = list(FEATURE_CONFIG.keys())


# ═════════════════════════════════════════════
# PAGE CONFIG
# ═════════════════════════════════════════════
st.set_page_config(
    page_title="🌍 Air Quality Prediction Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═════════════════════════════════════════════
# CUSTOM CSS
# ═════════════════════════════════════════════
st.markdown("""
<style>
/* ── Import Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* ── Root Variables ── */
:root {
    --aqi-good: #009966;
    --aqi-satisfactory: #58bc5e;
    --aqi-moderate: #ffde33;
    --aqi-poor: #ff9933;
    --aqi-verypoor: #cc0033;
    --aqi-severe: #7e0023;
    --gradient-primary: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    --gradient-card: linear-gradient(145deg, rgba(255,255,255,0.06) 0%, rgba(255,255,255,0.02) 100%);
    --glass-bg: rgba(255, 255, 255, 0.04);
    --glass-border: rgba(255, 255, 255, 0.08);
    --text-primary: #f0f2f6;
    --text-muted: #a0a8b8;
    --accent-blue: #667eea;
    --accent-purple: #764ba2;
}

/* ── Global Styles ── */
.stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ── Hero Section ── */
.hero-container {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 40%, #24243e 100%);
    border-radius: 20px;
    padding: 3rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.06);
    box-shadow: 0 25px 60px rgba(0,0,0,0.4);
}
.hero-container::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -30%;
    width: 600px;
    height: 600px;
    background: radial-gradient(circle, rgba(102,126,234,0.15) 0%, transparent 60%);
    pointer-events: none;
}
.hero-container::after {
    content: '';
    position: absolute;
    bottom: -40%;
    left: -20%;
    width: 500px;
    height: 500px;
    background: radial-gradient(circle, rgba(118,75,162,0.1) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
    letter-spacing: -0.02em;
    position: relative;
    z-index: 1;
}
.hero-subtitle {
    font-size: 1.15rem;
    color: #a0a8b8;
    font-weight: 400;
    line-height: 1.7;
    max-width: 700px;
    position: relative;
    z-index: 1;
}
.hero-badges {
    display: flex;
    gap: 0.75rem;
    margin-top: 1.5rem;
    flex-wrap: wrap;
    position: relative;
    z-index: 1;
}
.hero-badge {
    background: rgba(102,126,234,0.15);
    border: 1px solid rgba(102,126,234,0.3);
    color: #a8b8ea;
    padding: 0.4rem 1rem;
    border-radius: 50px;
    font-size: 0.82rem;
    font-weight: 500;
    backdrop-filter: blur(10px);
}

/* ── Glass Card ── */
.glass-card {
    background: linear-gradient(145deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.02) 100%);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.8rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.15);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.25);
}
.glass-card h3 {
    color: #f0f2f6;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

/* ── AQI Result Card ── */
.aqi-result-card {
    background: linear-gradient(145deg, rgba(255,255,255,0.06) 0%, rgba(255,255,255,0.02) 100%);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 20px 50px rgba(0,0,0,0.3);
    position: relative;
    overflow: hidden;
}
.aqi-value {
    font-size: 5rem;
    font-weight: 900;
    letter-spacing: -0.04em;
    line-height: 1;
    margin: 0.5rem 0;
    font-family: 'JetBrains Mono', monospace;
}
.aqi-category-badge {
    display: inline-block;
    padding: 0.6rem 2rem;
    border-radius: 50px;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: white;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    margin-top: 0.5rem;
}
.aqi-advice {
    font-size: 1rem;
    color: #a0a8b8;
    margin-top: 1rem;
    font-style: italic;
    max-width: 500px;
    margin-left: auto;
    margin-right: auto;
    line-height: 1.6;
}

/* ── AQI Legend Table ── */
.aqi-legend {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0 6px;
    margin: 1rem 0;
}
.aqi-legend th {
    color: #a0a8b8;
    font-weight: 600;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 0.75rem 1rem;
    text-align: left;
    border-bottom: 1px solid rgba(255,255,255,0.08);
}
.aqi-legend td {
    padding: 0.7rem 1rem;
    color: #e0e4ea;
    font-size: 0.9rem;
}
.aqi-legend tr.legend-row {
    background: rgba(255,255,255,0.03);
    border-radius: 10px;
}
.aqi-legend tr.legend-row:hover {
    background: rgba(255,255,255,0.06);
}
.aqi-color-dot {
    display: inline-block;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    margin-right: 0.5rem;
    vertical-align: middle;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
}

/* ── Sidebar Styling ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .stMarkdown h2 {
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Stat Cards Row ── */
.stat-card {
    background: linear-gradient(145deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
}
.stat-number {
    font-size: 2rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label {
    font-size: 0.82rem;
    color: #a0a8b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.3rem;
    font-weight: 600;
}

/* ── Tab Styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(255,255,255,0.06);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
    font-size: 0.9rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(102,126,234,0.3), rgba(118,75,162,0.3)) !important;
    border: 1px solid rgba(102,126,234,0.4) !important;
}

/* ── Button Styling ── */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 2rem !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 20px rgba(102,126,234,0.4) !important;
    transition: all 0.3s ease !important;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(102,126,234,0.5) !important;
}

/* ── Download Button ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 20px rgba(17,153,142,0.4) !important;
}

/* ── File Uploader ── */
.stFileUploader {
    border: 2px dashed rgba(102,126,234,0.3) !important;
    border-radius: 16px !important;
    background: rgba(102,126,234,0.05) !important;
}

/* ── Divider ── */
.section-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(102,126,234,0.3), transparent);
    margin: 2rem 0;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #6b7280;
    font-size: 0.8rem;
    padding: 2rem 0 1rem 0;
    border-top: 1px solid rgba(255,255,255,0.05);
    margin-top: 3rem;
}
.footer a {
    color: #667eea;
    text-decoration: none;
}

/* ── Metric override ── */
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 800 !important;
}

/* ── Warning box custom ── */
.model-warning {
    background: linear-gradient(135deg, rgba(255,165,0,0.1), rgba(255,69,0,0.05));
    border: 1px solid rgba(255,165,0,0.3);
    border-left: 4px solid #ff9933;
    border-radius: 12px;
    padding: 1.5rem;
    margin: 1rem 0;
    color: #ffd699;
}
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════
# MODEL LOADING (cached)
# ═════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load model, scaler, and feature names from disk. Returns (model, scaler, feat_names) or Nones."""
    model_path = MODELS_DIR / "best_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    features_path = MODELS_DIR / "feature_names.pkl"

    model, scaler, feat_names = None, None, None

    if model_path.exists():
        try:
            model = joblib.load(model_path)
        except Exception as e:
            st.error(f"Failed to load model: {e}")

    if scaler_path.exists():
        try:
            scaler = joblib.load(scaler_path)
        except Exception as e:
            st.error(f"Failed to load scaler: {e}")

    if features_path.exists():
        try:
            feat_names = joblib.load(features_path)
        except Exception as e:
            st.error(f"Failed to load feature names: {e}")

    return model, scaler, feat_names


# ═════════════════════════════════════════════
# PREDICTION HELPERS
# ═════════════════════════════════════════════
def make_prediction(model, scaler, feature_names, input_dict: dict) -> float:
    """Run a single prediction. Returns the predicted AQI value."""
    # Build DataFrame in model's expected feature order
    ordered_features = feature_names if feature_names else FEATURE_NAMES
    df = pd.DataFrame([input_dict])[ordered_features]

    # Scale if scaler available
    if scaler is not None:
        if _SRC_AVAILABLE:
            df_scaled = scale_features_transform(scaler, df)
        else:
            df_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
    else:
        df_scaled = df

    # Predict. The imported src.predict_aqi helper expects raw input plus
    # scaler metadata, so call the estimator directly after this local prep.
    prediction = model.predict(df_scaled)

    value = float(np.ravel(prediction)[0])
    return max(0.0, round(value, 1))


def classify(value: float) -> dict:
    """Classify AQI value into category dict."""
    if _SRC_AVAILABLE:
        label = classify_aqi(value)
        color = get_aqi_color(label)
        cat = {"label": label, "color": color}
        # Find full info
        for c in AQI_CATEGORIES:
            if c["label"] == label:
                cat.update(c)
                break
        return cat
    return _classify_aqi(value)


# ═════════════════════════════════════════════
# VISUALIZATION HELPERS
# ═════════════════════════════════════════════
def draw_aqi_gauge(value: float, category: dict):
    """Draw a beautiful semi-circular AQI gauge using matplotlib."""
    fig, ax = plt.subplots(figsize=(8, 4.5), subplot_kw={"projection": "polar"})
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    # Gauge spans from 180° (left) to 0° (right) — i.e. pi to 0
    # AQI range: 0 – 500
    segment_colors = ["#009966", "#58bc5e", "#ffde33", "#ff9933", "#cc0033", "#7e0023"]
    segment_bounds = [0, 50, 100, 200, 300, 400, 500]

    # Draw colored arc segments
    for i in range(len(segment_colors)):
        start_frac = segment_bounds[i] / 500
        end_frac = segment_bounds[i + 1] / 500
        theta_start = math.pi * (1 - end_frac)
        theta_end = math.pi * (1 - start_frac)
        n_pts = 50
        thetas = np.linspace(theta_start, theta_end, n_pts)
        inner_r = 0.65
        outer_r = 0.95

        for j in range(len(thetas) - 1):
            ax.fill_between(
                [thetas[j], thetas[j + 1]],
                inner_r, outer_r,
                color=segment_colors[i],
                alpha=0.85,
            )

    # Needle
    clamped = min(max(value, 0), 500)
    needle_angle = math.pi * (1 - clamped / 500)
    ax.plot(
        [needle_angle, needle_angle],
        [0, 0.58],
        color="white",
        linewidth=3,
        solid_capstyle="round",
        zorder=10,
        path_effects=[pe.withStroke(linewidth=5, foreground="#222222")],
    )
    # Needle center dot
    ax.plot(0, 0, "o", color="white", markersize=10, zorder=11,
            path_effects=[pe.withStroke(linewidth=3, foreground="#333")])

    # AQI value text in center
    ax.text(
        0, -0.15,
        f"{value:.0f}" if value == int(value) else f"{value:.1f}",
        ha="center", va="center",
        fontsize=32, fontweight="bold",
        color="white",
        fontfamily="monospace",
        transform=ax.transAxes,
        path_effects=[pe.withStroke(linewidth=3, foreground="#111")],
    )
    # Category label
    ax.text(
        0.5, 0.02,
        category["label"].upper(),
        ha="center", va="center",
        fontsize=14, fontweight="bold",
        color=category["color"],
        transform=ax.transAxes,
        path_effects=[pe.withStroke(linewidth=2, foreground="#111")],
    )

    # Tick labels
    for val in [0, 50, 100, 200, 300, 400, 500]:
        angle = math.pi * (1 - val / 500)
        r_label = 1.08
        ax.text(
            angle, r_label, str(val),
            ha="center", va="center",
            fontsize=8, color="#999",
            fontweight="600",
        )

    # Clean up
    ax.set_ylim(0, 1.2)
    ax.set_thetamin(0)
    ax.set_thetamax(180)
    ax.set_axis_off()
    plt.tight_layout(pad=0)
    return fig


def draw_radar_chart(input_dict: dict):
    """Draw a radar / spider chart of the input features (normalized 0-1)."""
    labels = list(input_dict.keys())
    values = []
    for feat in labels:
        cfg = FEATURE_CONFIG[feat]
        normalized = (input_dict[feat] - cfg["min"]) / (cfg["max"] - cfg["min"] + 1e-9)
        values.append(min(max(normalized, 0), 1))

    N = len(labels)
    angles = np.linspace(0, 2 * math.pi, N, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    # Draw fills
    ax.fill(angles, values, color="#667eea", alpha=0.15)
    ax.plot(angles, values, color="#667eea", linewidth=2.5, alpha=0.9)
    ax.scatter(angles[:-1], values[:-1], color="#764ba2", s=50, zorder=5,
               edgecolors="white", linewidths=1.5)

    # Labels
    ax.set_xticks(angles[:-1])
    shortened = [l.replace("Temperature", "Temp").replace("Humidity", "Humid")
                 .replace("Wind_Speed", "Wind").replace("Benzene", "Benz")
                 .replace("Toluene", "Tol").replace("Xylene", "Xyl") for l in labels]
    ax.set_xticklabels(shortened, fontsize=9, color="#ccc", fontweight="600")

    # Grid styling
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7, color="#666")
    ax.spines["polar"].set_color("#444")
    ax.grid(color="#444", linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    return fig


def draw_category_pie():
    """Draw a donut chart showing the AQI category ranges."""
    labels = [c["label"] for c in AQI_CATEGORIES]
    sizes = [c["range"][1] - c["range"][0] + 1 for c in AQI_CATEGORIES]
    colors = [c["color"] for c in AQI_CATEGORIES]

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct=lambda p: f'{p:.0f}%',
        startangle=90,
        pctdistance=0.78,
        wedgeprops=dict(width=0.45, edgecolor="#1a1a2e", linewidth=2),
        textprops=dict(color="#ddd", fontsize=10, fontweight="600"),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontsize(8)
        t.set_fontweight("bold")

    ax.text(0, 0, "AQI\nScale", ha="center", va="center",
            fontsize=16, fontweight="bold", color="#ccc")
    plt.tight_layout()
    return fig


def draw_feature_importance(model, feature_names_list):
    """Try to extract and plot feature importances from the model."""
    importances = None
    names = feature_names_list if feature_names_list else FEATURE_NAMES

    # Try various attributes
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(np.ravel(model.coef_))
    elif hasattr(model, "named_steps"):
        # Pipeline
        for step_name, step_model in model.named_steps.items():
            if hasattr(step_model, "feature_importances_"):
                importances = step_model.feature_importances_
                break
            elif hasattr(step_model, "coef_"):
                importances = np.abs(np.ravel(step_model.coef_))
                break

    if importances is None:
        return None

    # Ensure lengths match
    if len(importances) != len(names):
        names = [f"Feature {i}" for i in range(len(importances))]

    # Sort
    idx = np.argsort(importances)
    sorted_names = [names[i] for i in idx]
    sorted_imp = importances[idx]

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    # Gradient bar colors
    n = len(sorted_imp)
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, n))

    bars = ax.barh(range(n), sorted_imp, color=colors, edgecolor="none", height=0.7)

    ax.set_yticks(range(n))
    ax.set_yticklabels(sorted_names, fontsize=10, color="#ccc", fontweight="500")
    ax.set_xlabel("Importance", fontsize=11, color="#aaa", fontweight="600")
    ax.set_title("Feature Importance", fontsize=14, color="#eee", fontweight="700", pad=15)
    ax.tick_params(axis="x", colors="#888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#444")
    ax.spines["left"].set_color("#444")
    ax.grid(axis="x", color="#333", linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    return fig


# ═════════════════════════════════════════════
# LOAD ARTIFACTS
# ═════════════════════════════════════════════
model, scaler, feat_names = load_artifacts()
MODEL_LOADED = model is not None


# ═════════════════════════════════════════════
# SIDEBAR — FEATURE INPUTS
# ═════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎛️ Input Parameters")
    st.markdown("---")

    if not MODEL_LOADED:
        st.markdown("""
        <div class="model-warning">
            ⚠️ <strong>Model not found!</strong><br>
            Train the model first by running the training pipeline.
            Model files should be in <code>models/</code> directory.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("##### 🏭 Pollutant Concentrations")
    input_values = {}
    pollutant_features = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
    weather_features = ["Temperature", "Humidity", "Wind_Speed"]

    for feat in pollutant_features:
        cfg = FEATURE_CONFIG[feat]
        step = 0.1 if cfg["max"] <= 30 else (0.5 if cfg["max"] <= 100 else 1.0)
        input_values[feat] = st.slider(
            f"{cfg['icon']} {feat} ({cfg['unit']})",
            min_value=cfg["min"],
            max_value=cfg["max"],
            value=cfg["default"],
            step=step,
            key=f"slider_{feat}",
        )

    st.markdown("---")
    st.markdown("##### 🌤️ Weather Conditions")
    for feat in weather_features:
        cfg = FEATURE_CONFIG[feat]
        step = 0.5 if feat == "Temperature" else (1.0 if feat == "Humidity" else 0.5)
        input_values[feat] = st.slider(
            f"{cfg['icon']} {feat} ({cfg['unit']})",
            min_value=cfg["min"],
            max_value=cfg["max"],
            value=cfg["default"],
            step=step,
            key=f"slider_{feat}",
        )

    st.markdown("---")
    predict_clicked = st.button("🔮  Predict AQI", use_container_width=True, disabled=not MODEL_LOADED)

    st.markdown("---")
    st.markdown(
        f"""<div style="text-align:center; color:#6b7280; font-size:0.75rem; padding:0.5rem 0;">
        Made with ❤️ using Streamlit<br>
        © {datetime.now().year} AQI Prediction
        </div>""",
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════
# MAIN CONTENT AREA
# ═════════════════════════════════════════════

# ── Hero Section ──
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🌍 Air Quality Prediction Dashboard</div>
    <div class="hero-subtitle">
        Leverage machine learning to predict Air Quality Index (AQI) from pollutant concentrations
        and meteorological data. Get instant predictions, batch-process CSV files, and explore
        interactive visualizations — all in one place.
    </div>
    <div class="hero-badges">
        <span class="hero-badge">🤖 ML-Powered</span>
        <span class="hero-badge">📊 15 Features</span>
        <span class="hero-badge">⚡ Real-Time</span>
        <span class="hero-badge">📁 Batch Processing</span>
        <span class="hero-badge">📈 Interactive Charts</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Stats Bar ──
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown("""<div class="stat-card"><div class="stat-number">15</div>
    <div class="stat-label">Input Features</div></div>""", unsafe_allow_html=True)
with s2:
    st.markdown("""<div class="stat-card"><div class="stat-number">6</div>
    <div class="stat-label">AQI Categories</div></div>""", unsafe_allow_html=True)
with s3:
    model_name = type(model).__name__ if model else "N/A"
    st.markdown(f"""<div class="stat-card"><div class="stat-number" style="font-size:1.3rem;">{model_name}</div>
    <div class="stat-label">Model Type</div></div>""", unsafe_allow_html=True)
with s4:
    status_txt = "✅ Ready" if MODEL_LOADED else "❌ Not Loaded"
    st.markdown(f"""<div class="stat-card"><div class="stat-number" style="font-size:1.3rem;">{status_txt}</div>
    <div class="stat-label">Model Status</div></div>""", unsafe_allow_html=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# ═════════════════════════════════════════════
# TABS
# ═════════════════════════════════════════════
tab_home, tab_predict, tab_batch, tab_viz = st.tabs([
    "🏠 Home",
    "🔮 Predict",
    "📁 Batch Predict",
    "📊 Visualizations",
])


# ─────────────────────────────────────────────
# TAB 1: HOME
# ─────────────────────────────────────────────
with tab_home:
    st.markdown("### 📖 About This Project")
    col_about1, col_about2 = st.columns([2, 1])
    with col_about1:
        st.markdown("""
        <div class="glass-card">
            <h3>🎯 Project Overview</h3>
            <p style="color:#a0a8b8; line-height:1.8;">
            This dashboard uses a <strong>machine learning model</strong> trained on historical air quality data
            from monitoring stations across India. The model predicts the <strong>Air Quality Index (AQI)</strong>
            based on concentrations of key pollutants (PM2.5, PM10, NO₂, SO₂, CO, O₃, etc.) and
            meteorological factors (temperature, humidity, wind speed).
            </p>
            <p style="color:#a0a8b8; line-height:1.8;">
            AQI is a standardized indicator that communicates how clean or polluted the air is, and what
            associated health effects might be of concern. Values range from <strong>0 (Good)</strong>
            to <strong>500+ (Severe / Hazardous)</strong>.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="glass-card">
            <h3>🛠️ How to Use</h3>
            <ol style="color:#a0a8b8; line-height:2;">
                <li><strong>🎛️ Sidebar</strong> — Adjust pollutant and weather sliders to your values.</li>
                <li><strong>🔮 Predict Tab</strong> — Click "Predict AQI" to see the result with a gauge meter.</li>
                <li><strong>📁 Batch Tab</strong> — Upload a CSV file for bulk predictions.</li>
                <li><strong>📊 Viz Tab</strong> — Explore feature importance, radar charts, and more.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)

    with col_about2:
        # AQI Category Reference Table
        st.markdown("""
        <div class="glass-card">
            <h3>🏷️ AQI Category Scale</h3>
            <table class="aqi-legend">
                <thead>
                    <tr><th>Category</th><th>Range</th></tr>
                </thead>
                <tbody>
        """, unsafe_allow_html=True)
        rows_html = ""
        for cat in AQI_CATEGORIES:
            rows_html += f"""
            <tr class="legend-row">
                <td><span class="aqi-color-dot" style="background:{cat['color']};"></span>{cat['emoji']} {cat['label']}</td>
                <td>{cat['range'][0]} – {cat['range'][1]}</td>
            </tr>"""
        st.markdown(rows_html + "</tbody></table></div>", unsafe_allow_html=True)

        # Health advisory
        st.markdown("""
        <div class="glass-card" style="margin-top: 1rem;">
            <h3>💡 Did You Know?</h3>
            <p style="color:#a0a8b8; font-size:0.9rem; line-height:1.7;">
            PM2.5 particles are <strong>30× smaller</strong> than a human hair and can penetrate deep into
            the lungs and bloodstream, making them one of the most dangerous pollutants.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TAB 2: PREDICT
# ─────────────────────────────────────────────
with tab_predict:
    if not MODEL_LOADED:
        st.markdown("""
        <div class="model-warning" style="text-align:center; padding:3rem;">
            <h3 style="color:#ffcc80;">⚠️ Model Not Found</h3>
            <p style="color:#ffd699; font-size:1.1rem;">
            Please train the model first by running the training pipeline.<br>
            Expected files in <code>models/</code>: <code>best_model.pkl</code>,
            <code>scaler.pkl</code>, <code>feature_names.pkl</code>
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        if predict_clicked:
            with st.spinner("🔮 Predicting AQI..."):
                try:
                    aqi_value = make_prediction(model, scaler, feat_names, input_values)
                    cat = classify(aqi_value)

                    # Store in session state
                    st.session_state["last_prediction"] = aqi_value
                    st.session_state["last_category"] = cat
                    st.session_state["last_inputs"] = input_values.copy()
                except Exception as e:
                    st.error(f"❌ Prediction failed: {e}")
                    st.exception(e)

        # Show result if available
        if "last_prediction" in st.session_state:
            aqi_val = st.session_state["last_prediction"]
            cat = st.session_state["last_category"]

            col_gauge, col_info = st.columns([1.3, 1])

            with col_gauge:
                st.markdown("#### 📊 AQI Gauge Meter")
                fig_gauge = draw_aqi_gauge(aqi_val, cat)
                st.pyplot(fig_gauge, use_container_width=True)
                plt.close(fig_gauge)

            with col_info:
                st.markdown(f"""
                <div class="aqi-result-card">
                    <div style="font-size:0.9rem; color:#a0a8b8; text-transform:uppercase;
                                letter-spacing:0.1em; font-weight:600;">Predicted Air Quality Index</div>
                    <div class="aqi-value" style="color:{cat['color']};">{aqi_val}</div>
                    <div class="aqi-category-badge" style="background:{cat['color']};">
                        {cat['emoji']} {cat['label']}
                    </div>
                    <div class="aqi-advice">{cat.get('advice', '')}</div>
                </div>
                """, unsafe_allow_html=True)

            # Input summary
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            st.markdown("#### 📋 Input Feature Summary")
            inp = st.session_state.get("last_inputs", input_values)
            summary_cols = st.columns(5)
            for i, (feat, val) in enumerate(inp.items()):
                cfg = FEATURE_CONFIG[feat]
                with summary_cols[i % 5]:
                    st.metric(
                        label=f"{cfg['icon']} {feat}",
                        value=f"{val} {cfg['unit']}",
                    )
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:3rem;">
                <h3 style="color:#a0a8b8;">👈 Adjust sliders & click Predict</h3>
                <p style="color:#6b7280; font-size:1rem;">
                Use the sidebar to set pollutant concentrations and weather conditions,
                then click the <strong>🔮 Predict AQI</strong> button.
                </p>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TAB 3: BATCH PREDICT
# ─────────────────────────────────────────────
with tab_batch:
    st.markdown("### 📁 Batch Prediction from CSV")
    st.markdown("""
    <div class="glass-card">
        <p style="color:#a0a8b8; line-height:1.7;">
        Upload a CSV file containing pollutant and weather data. The file should have columns matching
        the 15 input features. Predictions will be generated for each row.
        </p>
        <p style="color:#6b7280; font-size:0.85rem;">
        <strong>Required columns:</strong> PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3,
        Benzene, Toluene, Xylene, Temperature, Humidity, Wind_Speed
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        help="CSV with columns matching the 15 input features",
        key="batch_upload",
    )

    if uploaded_file is not None:
        if not MODEL_LOADED:
            st.error("⚠️ Model not loaded. Please train the model first.")
        else:
            try:
                df_upload = pd.read_csv(uploaded_file)
                st.markdown(f"**📄 Uploaded:** `{uploaded_file.name}` — **{len(df_upload):,} rows** × **{len(df_upload.columns)} columns**")

                # Show preview
                with st.expander("👀 Preview uploaded data", expanded=False):
                    st.dataframe(df_upload.head(10), use_container_width=True)

                # Check columns
                ordered_features = feat_names if feat_names else FEATURE_NAMES
                missing_cols = [c for c in ordered_features if c not in df_upload.columns]

                if missing_cols:
                    st.error(f"❌ Missing columns: **{', '.join(missing_cols)}**")
                else:
                    if st.button("🚀 Run Batch Prediction", key="batch_run"):
                        with st.spinner(f"⏳ Processing {len(df_upload):,} rows..."):
                            try:
                                df_features = df_upload[ordered_features].copy()

                                # Scale
                                if scaler is not None:
                                    df_scaled = pd.DataFrame(
                                        scaler.transform(df_features),
                                        columns=df_features.columns,
                                    )
                                else:
                                    df_scaled = df_features

                                # Predict
                                predictions = model.predict(df_scaled)
                                df_upload["Predicted_AQI"] = np.round(predictions, 1)
                                df_upload["AQI_Category"] = df_upload["Predicted_AQI"].apply(
                                    lambda v: _classify_aqi(max(0, v))["label"]
                                )

                                st.session_state["batch_results"] = df_upload
                                st.success(f"✅ Successfully predicted AQI for **{len(df_upload):,} rows**!")
                            except Exception as e:
                                st.error(f"❌ Batch prediction failed: {e}")
                                st.exception(e)

                    # Show results
                    if "batch_results" in st.session_state:
                        df_results = st.session_state["batch_results"]

                        # Summary stats
                        st.markdown("#### 📊 Prediction Summary")
                        mc1, mc2, mc3, mc4 = st.columns(4)
                        mc1.metric("📈 Mean AQI", f"{df_results['Predicted_AQI'].mean():.1f}")
                        mc2.metric("📉 Min AQI", f"{df_results['Predicted_AQI'].min():.1f}")
                        mc3.metric("📈 Max AQI", f"{df_results['Predicted_AQI'].max():.1f}")
                        mc4.metric("📊 Std Dev", f"{df_results['Predicted_AQI'].std():.1f}")

                        # Category distribution
                        st.markdown("#### 🏷️ Category Distribution")
                        cat_counts = df_results["AQI_Category"].value_counts()
                        dist_cols = st.columns(min(len(cat_counts), 6))
                        for i, (cat_name, count) in enumerate(cat_counts.items()):
                            c_info = next((c for c in AQI_CATEGORIES if c["label"] == cat_name), None)
                            color = c_info["color"] if c_info else "#999"
                            emoji = c_info["emoji"] if c_info else "⚪"
                            with dist_cols[i % len(dist_cols)]:
                                pct = count / len(df_results) * 100
                                st.markdown(f"""
                                <div class="stat-card" style="border-left: 3px solid {color};">
                                    <div class="stat-number" style="color:{color}; font-size:1.5rem;">{count}</div>
                                    <div class="stat-label">{emoji} {cat_name} ({pct:.0f}%)</div>
                                </div>
                                """, unsafe_allow_html=True)

                        # Results table
                        st.markdown("#### 📋 Full Results")
                        st.dataframe(
                            df_results.style.applymap(
                                lambda _: "", subset=pd.IndexSlice[:, :]
                            ),
                            use_container_width=True,
                            height=400,
                        )

                        # Download button
                        csv_buffer = df_results.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Predictions as CSV",
                            data=csv_buffer,
                            file_name=f"aqi_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            key="download_batch",
                        )

            except Exception as e:
                st.error(f"❌ Failed to read CSV: {e}")


# ─────────────────────────────────────────────
# TAB 4: VISUALIZATIONS
# ─────────────────────────────────────────────
with tab_viz:
    st.markdown("### 📊 Interactive Visualizations")

    viz_col1, viz_col2 = st.columns(2)

    # ── Feature Importance ──
    with viz_col1:
        st.markdown("""
        <div class="glass-card">
            <h3>🏆 Feature Importance</h3>
        </div>
        """, unsafe_allow_html=True)
        if MODEL_LOADED:
            fig_imp = draw_feature_importance(model, feat_names)
            if fig_imp:
                st.pyplot(fig_imp, use_container_width=True)
                plt.close(fig_imp)
            else:
                st.info("ℹ️ Feature importance not available for this model type. "
                        "Try a tree-based model (Random Forest, XGBoost, etc.).")
        else:
            st.warning("⚠️ Load a model to view feature importances.")

    # ── AQI Category Donut ──
    with viz_col2:
        st.markdown("""
        <div class="glass-card">
            <h3>🎨 AQI Category Distribution</h3>
        </div>
        """, unsafe_allow_html=True)
        fig_pie = draw_category_pie()
        st.pyplot(fig_pie, use_container_width=True)
        plt.close(fig_pie)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Radar Chart ──
    st.markdown("""
    <div class="glass-card">
        <h3>🕸️ Input Feature Radar Chart</h3>
        <p style="color:#a0a8b8; font-size:0.9rem;">
        Visualize the current slider values normalized to their respective ranges (0% – 100%).
        </p>
    </div>
    """, unsafe_allow_html=True)

    radar_col1, radar_col2, radar_col3 = st.columns([1, 2, 1])
    with radar_col2:
        fig_radar = draw_radar_chart(input_values)
        st.pyplot(fig_radar, use_container_width=True)
        plt.close(fig_radar)

    # ── AQI Reference Table (full) ──
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown("### 📚 AQI Category Reference")
    ref_html = """
    <div class="glass-card">
    <table class="aqi-legend" style="width:100%;">
        <thead>
            <tr>
                <th>Category</th>
                <th>AQI Range</th>
                <th>Color</th>
                <th>Health Advisory</th>
            </tr>
        </thead>
        <tbody>
    """
    for cat in AQI_CATEGORIES:
        ref_html += f"""
        <tr class="legend-row">
            <td><strong>{cat['emoji']} {cat['label']}</strong></td>
            <td>{cat['range'][0]} – {cat['range'][1]}</td>
            <td><span class="aqi-color-dot" style="background:{cat['color']};"></span>
                <code style="color:{cat['color']};">{cat['color']}</code></td>
            <td style="font-size:0.85rem;">{cat['advice']}</td>
        </tr>"""
    ref_html += "</tbody></table></div>"
    st.markdown(ref_html, unsafe_allow_html=True)


# ═════════════════════════════════════════════
# FOOTER
# ═════════════════════════════════════════════
st.markdown(f"""
<div class="footer">
    <p>🌍 <strong>Air Quality Prediction Dashboard</strong> — Built with
    <a href="https://streamlit.io" target="_blank">Streamlit</a> &
    <a href="https://scikit-learn.org" target="_blank">Scikit-Learn</a></p>
    <p>© {datetime.now().year} AQI Prediction Project &nbsp;|&nbsp; Made with ❤️ for cleaner air</p>
</div>
""", unsafe_allow_html=True)
