from __future__ import annotations

import json
import sys
import base64
import subprocess
from pathlib import Path
from datetime import datetime

# Hook for Numpy 1.x / 2.x pickle compatibility (run immediately)
try:
    import numpy._core
except ModuleNotFoundError:
    try:
        import numpy.core as _core
        sys.modules['numpy._core'] = _core
        
        # Populate submodules of numpy.core
        for name in dir(_core):
            attr = getattr(_core, name)
            if isinstance(attr, type(sys)):
                sys.modules[f'numpy._core.{name}'] = attr
                
        # Explicitly map key submodules
        try:
            import numpy.core.numeric as num
            sys.modules['numpy._core.numeric'] = num
        except ImportError:
            pass
        try:
            import numpy.core.multiarray as mul
            sys.modules['numpy._core.multiarray'] = mul
        except ImportError:
            pass
    except ImportError:
        pass

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st

from src.predict import predict_sentiment, predict_sentiment_with_confidence
from src.aspect_analysis import analyze_aspects
from src.wordclouds import generate_wordcloud
from src.explainability import load_model_and_vectorizer, explain_with_shap
from src.fake_detection import predict_unsupervised_fake

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    px = None
    go = None
    PLOTLY_AVAILABLE = False

# Paths setup
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data" / "processed"
VIS_DIR = ROOT_DIR / "visualizations"

MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
METRICS_PATH = REPORTS_DIR / "metrics.json"
TRAIN_PATH = DATA_DIR / "cleaned_train.csv"
TEST_PATH = DATA_DIR / "cleaned_test.csv"

# Load background image dynamically as base64 (always fetches the latest upload)
encoded_bg = ""
try:
    user_uploaded_dir = Path(r"C:\Users\umesh\.gemini\antigravity\brain\d88eef7d-8d2f-427c-b2f1-487ed8c5c18a\.user_uploaded")
    img_files = sorted(
        [p for p in user_uploaded_dir.glob("media__*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
        key=lambda x: x.name
    )
    if img_files:
        bg_image_path = img_files[-1]
        with bg_image_path.open("rb") as f:
            encoded_bg = base64.b64encode(f.read()).decode()
except Exception:
    encoded_bg = ""

# Configuration
st.set_page_config(
    page_title="E-Commerce Sentiment Intelligence Hub",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphism Theme CSS Injection using User's Background Image
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {{
        font-family: 'Outfit', sans-serif;
    }}
    
    /* Set custom background image */
    .stApp {{
        background-image: url("data:image/png;base64,{encoded_bg}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #1F2937 !important;
    }}
    
    /* Dark semi-transparent sidebar for high contrast */
    [data-testid="stSidebar"] {{
        background-color: rgba(15, 10, 30, 0.75) !important;
        backdrop-filter: blur(24px) !important;
        color: #ffffff !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }}
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {{
        color: #ffffff !important;
    }}
    
    /* Segmented selector tabs overrides */
    div[data-baseweb="tab-list"] {{
        background-color: rgba(255, 255, 255, 0.6) !important;
        backdrop-filter: blur(12px) !important;
        border-radius: 12px !important;
        padding: 6px !important;
        border: 1px solid rgba(255, 255, 255, 0.4) !important;
        margin-bottom: 24px !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.02) !important;
    }}
    button[data-baseweb="tab"] {{
        color: #334155 !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        padding: 10px 20px !important;
        border-radius: 8px !important;
        border: none !important;
        background-color: transparent !important;
        transition: all 0.2s ease !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background: #4C1D95 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.2) !important;
    }}
    
    /* Premium Glassmorphism Cards */
    div[data-testid="stVerticalBlockBorderDiv"],
    div[class*="stVerticalBlockBorderDiv"],
    div[class*="stBorder"],
    div[class*="border"],
    div[style*="border"],
    .kpi-card {{
        background-color: rgba(255, 255, 255, 0.90) !important;
        backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(255, 255, 255, 0.6) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.06) !important;
        transition: all 0.3s ease !important;
        margin-bottom: 20px !important;
    }}
    div[data-testid="stVerticalBlockBorderDiv"]:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.08) !important;
        border-color: rgba(255, 255, 255, 0.7) !important;
    }}
    
    .kpi-card {{
        background-color: rgba(255, 255, 255, 0.90) !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.5) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.04) !important;
        transition: all 0.3s ease !important;
        margin-bottom: 20px;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.08) !important;
        border-color: rgba(255, 255, 255, 0.7) !important;
    }}
    
    .kpi-title {{
        font-size: 11px !important;
        color: #1F2937 !important;
        text-transform: uppercase !important;
        letter-spacing: 1.5px !important;
        margin-bottom: 6px !important;
        font-weight: 600 !important;
    }}
    .kpi-value {{
        font-size: 32px !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        line-height: 1.1;
    }}
    
    .growth-badge {{
        font-size: 11px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 20px;
        display: inline-block;
        margin-top: 8px;
    }}
    .info-badge {{
        background-color: rgba(99, 102, 241, 0.08) !important;
        color: #6366f1 !important;
        border: 1px solid rgba(99, 102, 241, 0.15) !important;
    }}
    
    /* CTA Gradient Card matching background pink-purple */
    .cta-card {{
        background: linear-gradient(135deg, #4C1D95 0%, #6d28d9 100%) !important;
        color: #ffffff !important;
        border-radius: 16px !important;
        padding: 28px 24px !important;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 280px;
        box-shadow: 0 10px 25px rgba(99, 102, 241, 0.2) !important;
        margin-bottom: 20px;
    }}
    .cta-title {{
        font-size: 24px !important;
        font-weight: 700 !important;
        line-height: 1.2 !important;
        color: #ffffff !important;
        margin-bottom: 8px !important;
    }}
    .cta-desc {{
        font-size: 13px !important;
        color: #e0e7ff !important;
        margin-bottom: 24px !important;
        line-height: 1.4;
        opacity: 0.95;
    }}
    
    .quote-box {{
        background: rgba(255,255,255,0.4);
        border-left: 4px solid #4C1D95;
        border-radius: 6px;
        padding: 18px;
        font-style: italic;
        color: #1e293b;
        margin: 16px 0;
        line-height: 1.5;
        font-size: 14px;
        border: 1px solid rgba(255,255,255,0.5);
        border-left: 4px solid #4C1D95;
    }}
    
    .hl-success {{
        color: #4C1D95;
        font-weight: 600;
        background: rgba(76, 29, 149, 0.1);
        padding: 2px 6px;
        border-radius: 4px;
    }}
    
    .hl-danger {{
        color: #4C1D95;
        font-weight: 600;
        background: rgba(76, 29, 149, 0.1);
        padding: 2px 6px;
        border-radius: 4px;
    }}
    
    /* Text headings */
    h1, h2, h3, h4, h5, h6 {{
        color: #0F172A !important;
    }}

    /* --- GLASSMORPHISM CONTROLS OVERRIDES (REMOVES BLACK RECTANGLES) --- */
    
    /* Button overrides */
    div.stButton > button {{
        background-color: rgba(255, 255, 255, 0.85) !important;
        color: #1F2937 !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02) !important;
        transition: all 0.2s ease !important;
        padding: 10px 20px !important;
    }}
    div.stButton > button:hover {{
        background: #4C1D95 !important;
        color: #ffffff !important;
        border-color: transparent !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.2) !important;
        transform: translateY(-1px) !important;
    }}
    
    /* Text area overrides */
    div[data-testid="stTextArea"] textarea {{
        background-color: rgba(255, 255, 255, 0.85) !important;
        color: #0F172A !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 12px !important;
        box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.02) !important;
    }}
    div[data-testid="stTextArea"] textarea:focus {{
        border-color: #4C1D95 !important;
        box-shadow: 0 0 0 3px rgba(76, 29, 149, 0.1) !important;
    }}
    
    /* Dropdown / Selectbox overrides */
    div[data-baseweb="select"] > div {{
        background-color: rgba(255, 255, 255, 0.85) !important;
        color: #0F172A !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 12px !important;
    }}
    
    /* Inline code/model pill overrides */
    code {{
        background-color: rgba(99, 102, 241, 0.1) !important;
        color: #6366f1 !important;
        border: 1px solid rgba(99, 102, 241, 0.2) !important;
        padding: 3px 8px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    
    /* File uploader overrides */
    div[data-testid="stFileUploader"] {{
        background-color: rgba(255, 255, 255, 0.75) !important;
        border: 1px dashed rgba(139, 92, 246, 0.2) !important;
        border-radius: 12px !important;
    }}
    
    /* Radio override */
    div[data-testid="stRadio"] label {{
        color: #1F2937 !important;
        font-weight: 500 !important;
    }}
    
    </style>
    """,
    unsafe_allow_html=True
)

# Helper functions
def load_metrics(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None

def load_dataframe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None

# Load cached data
metrics = load_metrics(METRICS_PATH)
train_df = load_dataframe(TRAIN_PATH)
test_df = load_dataframe(TEST_PATH)

# HTML Builders for dynamic rendering
def clean_html(html_str: str) -> str:
    return " ".join([line.strip() for line in html_str.splitlines() if line.strip()])

def render_sentiment_card(label: str, confidence: float):
    if label == "positive":
        color = "#0284c7"
        bg_light = "rgba(2, 132, 199, 0.08)"
        icon = '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><path d="M8 14s1.5 2 4 2 4-2 4-2"></path><line x1="9" y1="9" x2="9.01" y2="9"></line><line x1="15" y1="9" x2="15.01" y2="9"></line></svg>'
        desc = "Highly positive consumer review patterns detected."
    elif label == "negative":
        color = "#be123c"
        bg_light = "rgba(190, 18, 60, 0.08)"
        icon = '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><path d="M16 16s-1.5-2-4-2-4 2-4 2"></path><line x1="9" y1="9" x2="9.01" y2="9"></line><line x1="15" y1="9" x2="15.01" y2="9"></line></svg>'
        desc = "Critical dissatisfaction signals flagged in content."
    else: # neutral
        color = "#7c3aed"
        bg_light = "rgba(124, 58, 237, 0.08)"
        icon = '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="8" y1="12" x2="16" y2="12"></line><line x1="9" y1="9" x2="9.01" y2="9"></line><line x1="15" y1="9" x2="15.01" y2="9"></line></svg>'
        desc = "Mixed or neutral sentiment patterns detected."
        
    html = f"""
    <div style="background-color: rgba(255, 255, 255, 0.78); border: 1px solid rgba(255, 255, 255, 0.5); border-radius: 16px; padding: 22px; display: flex; align-items: center; gap: 16px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.02); width: 100%;">
        <div style="color: {color}; background-color: {bg_light}; border-radius: 50%; padding: 12px; display: flex; align-items: center; justify-content: center;">
            {icon}
        </div>
        <div style="flex-grow: 1;">
            <div style="font-size: 11px; color: #475569; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; margin-bottom: 3px;">Classifier Verdict</div>
            <div style="font-size: 22px; font-weight: 700; color: #0f172a; margin-bottom: 2px;">{label.upper()} <span style="font-size: 15px; font-weight: 500; color: #475569;">({confidence:.1%} confidence)</span></div>
            <div style="font-size: 13px; color: #1e293b;">{desc}</div>
        </div>
    </div>
    """
    return clean_html(html)

def render_fraud_card(score: float, label: int):
    if score < 0.25:
        color = "#0284c7"
        bg_light = "rgba(2, 132, 199, 0.08)"
        risk_lvl = "LOW RISK"
        desc = "Review matches genuine buyer behavior distributions."
        icon_path = '<circle cx="12" cy="12" r="10"></circle><polyline points="12 6 12 12 16 14"></polyline>'
    elif score < 0.6:
        color = "#ea580c"
        bg_light = "rgba(234, 88, 12, 0.08)"
        risk_lvl = "MODERATE RISK"
        desc = "Minor anomalous structure patterns detected."
        icon_path = '<circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line>'
    else:
        color = "#be123c"
        bg_light = "rgba(190, 18, 60, 0.08)"
        risk_lvl = "HIGH FRAUD RISK"
        desc = "Repetitive or artificial language patterns match bot anomalies."
        icon_path = '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line>'
        
    icon = f'<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">{icon_path}</svg>'
    
    html = f"""
    <div style="background-color: rgba(255, 255, 255, 0.78); border: 1px solid rgba(255, 255, 255, 0.5); border-radius: 16px; padding: 22px; display: flex; align-items: center; gap: 16px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.02); width: 100%;">
        <div style="color: {color}; background-color: {bg_light}; border-radius: 50%; padding: 12px; display: flex; align-items: center; justify-content: center;">
            {icon}
        </div>
        <div style="flex-grow: 1;">
            <div style="font-size: 11px; color: #475569; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; margin-bottom: 3px;">Fraud risk Profiler</div>
            <div style="font-size: 22px; font-weight: 700; color: #0f172a; margin-bottom: 2px;">{risk_lvl} <span style="font-size: 15px; font-weight: 500; color: #475569;">({score:.1%})</span></div>
            <div style="font-size: 13px; color: #1e293b;">{desc}</div>
        </div>
    </div>
    """
    return clean_html(html)

def render_aspect_grid(aspects_out: dict):
    cards_html = ""
    for asp, info in aspects_out.items():
        asp_lbl = info["label"]
        asp_conf = info["confidence"]
        asp_sents = " | ".join(info["sentences"])
        
        color = "#0284c7" if asp_lbl == "positive" else "#be123c"
        bg_light = "rgba(2, 132, 199, 0.08)" if asp_lbl == "positive" else "rgba(190, 18, 60, 0.08)"
        icon = '👍' if asp_lbl == "positive" else '👎'
        
        cards_html += f"""
        <div style="background-color: rgba(255, 255, 255, 0.5); border: 1px solid rgba(255, 255, 255, 0.6); border-radius: 12px; padding: 16px; margin-bottom: 12px; box-shadow: 0 2px 4px rgba(0,0,0,0.01);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-size: 14px; font-weight: 600; color: #1e293b; text-transform: uppercase; letter-spacing: 0.5px;">🏷️ {asp}</span>
                <span style="background-color: {bg_light}; color: {color}; font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 20px;">
                    {icon} {asp_lbl.upper()} ({asp_conf:.0%})
                </span>
            </div>
            <div style="font-size: 12px; color: #1e293b; font-style: italic; border-left: 2px solid {color}; padding-left: 8px; line-height: 1.4;">
                "{asp_sents}"
            </div>
        </div>
        """
    return clean_html(f'<div style="display: flex; flex-direction: column; gap: 4px;">{cards_html}</div>')

def render_status_tracker():
    items = [
        {"title": "Data Preprocessing Engine", "desc": "Cleaned datasets (40k total reviews) standardizing casing & stemming.", "status": "Active", "color": "#0284c7"},
        {"title": "TF-IDF Feature Extractor", "desc": "5,000 top n-gram word features resolved and saved.", "status": "Active", "color": "#0284c7"},
        {"title": "Sentiment Classifiers", "desc": "Logistic Regression, Naive Bayes, Linear SVC, Random Forest fully trained.", "status": "Active", "color": "#0284c7"},
        {"title": "Anomaly Fraud Detector", "desc": "Isolation Forest model calibrated against training score distribution.", "status": "Active", "color": "#0284c7"},
        {"title": "SHAP Explainability Core", "desc": "Linear & Kernel Explainer modules mapped for word attribution.", "status": "Active", "color": "#0284c7"}
    ]
    
    html = ""
    for item in items:
        html += f"""
        <div style="display: flex; align-items: center; justify-content: space-between; padding: 10px 14px; background-color: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.08); border-radius: 8px; margin-bottom: 6px;">
            <div>
                <div style="font-weight: 600; color: #ffffff; font-size: 13px;">{item['title']}</div>
                <div style="font-size: 11px; color: #cbd5e1; margin-top: 1px;">{item['desc']}</div>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: {item['color']}; box-shadow: 0 0 8px {item['color']};"></span>
                <span style="font-size: 11px; font-weight: 600; color: {item['color']}; text-transform: uppercase;">{item['status']}</span>
            </div>
        </div>
        """
    return clean_html(html)

# -----------------
# SIDEBAR NAVIGATION
# -----------------
with st.sidebar:
    # Logo / Header
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-top: 10px; margin-bottom: 28px;">
            <div style="background: linear-gradient(135deg, #4C1D95 0%, #6d28d9 100%); color: #ffffff; font-weight: 900; width: 28px; height: 28px; border-radius: 6px; display: flex; align-items: center; justify-content: center; font-size: 16px;">S</div>
            <div style="font-size: 18px; font-weight: 700; color: #ffffff; letter-spacing: 0.5px;">Sentiment Hub</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Global Classifier Model Selector in Sidebar
    model_paths = list(MODELS_DIR.glob("*.pkl"))
    excluded_names = {"tfidf_vectorizer.pkl", "fake_detector.pkl", "fake_detector_unsupervised.pkl"}
    valid_models = [p.name for p in model_paths if p.name not in excluded_names]
    if not valid_models:
        valid_models = ["best_model.pkl"]
    
    st.markdown("<div style='font-size: 11px; text-transform: uppercase; color: #cbd5e1; letter-spacing: 1.5px; font-weight: 600; margin-bottom: 8px; padding-left: 4px;'>Active Model Settings</div>", unsafe_allow_html=True)
    selected_model_name = st.selectbox("🎯 Target Classifier Model", valid_models, index=0, label_visibility="collapsed")
    selected_model_path = MODELS_DIR / selected_model_name
    
    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="font-size: 11px; text-transform: uppercase; color: #cbd5e1; letter-spacing: 1.5px; font-weight: 600; margin-bottom: 12px; padding-left: 4px;'>Engine Subsystems</div>
        """,
        unsafe_allow_html=True
    )
    st.markdown(render_status_tracker(), unsafe_allow_html=True)
    
    # retrain models card
    st.markdown("<div style='margin-top: 36px;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 18px; text-align: center;">
            <div style="font-size: 22px; margin-bottom: 6px;">⚙️</div>
            <div style="font-size: 13px; font-weight: 600; color: #ffffff; margin-bottom: 2px;">Retrain Engines</div>
            <div style="font-size: 11px; color: #cbd5e1; margin-bottom: 14px;">Re-run training pipeline</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    if st.button("🚀 Retrain Pipeline", key="retrain_pipeline_btn", use_container_width=True):
        with st.spinner("Executing pipeline training (running main.py)..."):
            try:
                res = subprocess.run([sys.executable, str(ROOT_DIR / "main.py")], capture_output=True, text=True, check=True)
                st.success("🎉 Retraining completed successfully!")
                st.cache_data.clear()
                st.rerun()
            except Exception as e:
                st.error(f"Retraining failed: {e}")

# -----------------
# MAIN PANEL HEADER
# -----------------
st.markdown(
    """
    <div style="padding-top: 10px; margin-bottom: 12px;">
        <h1 style="font-size: 32px; font-weight: 700; color: #0f172a; margin-bottom: 2px;">Overview</h1>
        <p style="font-size: 14px; color: #475569; margin: 0;">System diagnostics and e-commerce review monitoring portal.</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)

# Dashboard Tabs (Segmented Control style)
tab_home, tab_predict, tab_visuals, tab_models = st.tabs([
    "🏠 Dashboard", 
    "🔮 Playground", 
    "📊 Diagnostics", 
    "📁 Dataset Explorer"
])

# Compute KPI stats
total_reviews = 0
if train_df is not None:
    total_reviews += len(train_df)
if test_df is not None:
    total_reviews += len(test_df)
    
pos_rate = 0.0
if train_df is not None and "label" in train_df.columns:
    pos_rate = train_df["label"].mean()
    
best_acc = 0.0
best_name = "None"
if metrics:
    best_name = max(metrics.keys(), key=lambda k: metrics[k].get("accuracy", 0.0))
    best_acc = metrics[best_name].get("accuracy", 0.0)

# Calculate fake flagged ratio dynamically on home tab
fake_rate = 0.0
if test_df is not None:
    try:
        sample_txts = test_df["clean_review"].dropna().astype(str).sample(min(150, len(test_df)), random_state=42).tolist()
        fake_res = predict_unsupervised_fake(sample_txts)
        if fake_res:
            fake_rate = sum(1 for item in fake_res if item.get("label") == 1) / len(fake_res)
    except Exception:
        fake_rate = 0.0

# -----------------
# 1. HOME TAB
# -----------------
with tab_home:
    # Row of 4 cards
    kpi_cols = st.columns(4)
    
    # KPI 1: Reviews Processed
    with kpi_cols[0]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Reviews Processed</div>
                <div class="kpi-value">{total_reviews:,}</div>
                <div class="growth-badge info-badge">40k loaded</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    # KPI 2: Positive Sentiment Ratio
    with kpi_cols[1]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Positive Ratio</div>
                <div class="kpi-value">{pos_rate:.1%}</div>
                <div class="growth-badge info-badge">{(1.0 - pos_rate):.1%} critical</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    # KPI 3: Best Model Accuracy
    with kpi_cols[2]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Model Accuracy</div>
                <div class="kpi-value">{best_acc:.1%}</div>
                <div class="growth-badge info-badge">{best_name.replace('_', ' ')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    # KPI 4: Fake / Anomalous Ratio
    with kpi_cols[3]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Anomalous / Fake</div>
                <div class="kpi-value">{fake_rate:.1%}</div>
                <div class="growth-badge info-badge">isolation forest</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    # Second Row: Donut Chart, Area Chart, and CTA card
    chart_cols = st.columns([1.2, 1.2, 0.9])
    
    with chart_cols[0]:
        with st.container(key="card_donut", border=True):
            st.subheader("Review Sentiments Distribution")
            if train_df is not None and PLOTLY_AVAILABLE:
                train_cnt = train_df["label"].map({0: "Negative Sentiment", 1: "Positive Sentiment"}).value_counts().reset_index()
                train_cnt.columns = ["Class Label", "Count"]
                
                fig_donut = go.Figure(data=[go.Pie(
                    labels=train_cnt["Class Label"], 
                    values=train_cnt["Count"], 
                    hole=0.6,
                    marker=dict(colors=["#1565C0", "#C62828"])
                )])
                fig_donut.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5, font=dict(color='#333333')),
                    template="plotly_white",
                    showlegend=True
                )
                st.plotly_chart(fig_donut, theme=None, use_container_width=True)
            else:
                st.info("Donut chart distribution unavailable.")
        
    with chart_cols[1]:
        with st.container(key="card_area", border=True):
            st.subheader("Model Accuracies comparison")
            if metrics and PLOTLY_AVAILABLE:
                model_names = list(metrics.keys())
                accuracies = [metrics[name].get("accuracy", 0.0) for name in model_names]
                
                fig_area = go.Figure()
                fig_area.add_trace(go.Scatter(
                    x=[name.replace('_', ' ') for name in model_names],
                    y=accuracies,
                    fill='tozeroy',
                    name="Accuracy",
                    line=dict(color='#6A1B9A', width=3),
                    fillcolor='rgba(106, 27, 154, 0.1)'
                ))
                fig_area.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=10, r=10, t=20, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5, font=dict(color='#333333')),
                    yaxis_tickformat="%",
                    template="plotly_white",
                    xaxis=dict(showgrid=True, gridcolor='#D0D0D0', tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                    yaxis=dict(showgrid=True, gridcolor='#D0D0D0', tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333')))
                )
                st.plotly_chart(fig_area, theme=None, use_container_width=True)
            else:
                st.info("Area trend comparison unavailable.")
        
    with chart_cols[2]:
        st.markdown(
            """
            <div class="cta-card">
                <div>
                    <div class="cta-title">Interactive Predictions</div>
                    <div class="cta-desc">Navigate to the <b>Playground</b> tab to test review content, highlights, aspect extraction, and local attributions.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# -----------------
# 2. PREDICT TAB
# -----------------
with tab_predict:
    st.subheader("🔮 Interactive Predictor Playground")
    
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        st.error("⚠️ Pipeline model files are missing from `models/`. Please execute `python main.py` first.")
    else:
        with st.container(key="card_predict_input", border=True):
            col_sel_model, col_sample = st.columns([1, 1])
            with col_sel_model:
                st.write(f"🎯 **Globally Selected Model:** `{selected_model_name.replace('.pkl', '')}`")
            
            with col_sample:
                # Predefined sample reviews for quick validation
                sample_choices = [
                    {"label": "✨ Excellent Quality", "text": "Excellent product! High quality, fits perfectly, and fast shipping."},
                    {"label": "💔 Cheap Quality", "text": "Terrible customer service and the product quality is cheap for this high price."},
                    {"label": "📦 Fast but Broken", "text": "The delivery was extremely fast, but the item broke on the first day of use."},
                    {"label": "🚨 Bot Review Pattern", "text": "Amazing buy! cheap cheap cheap cheap cheap cheap cheap replica free click money buy now"}
                ]
                st.markdown("<div style='font-size:14px; font-weight:500; margin-bottom: 5px; color:#475569;'>📂 Load Interactive Sample Presets</div>", unsafe_allow_html=True)
                
                # Column pills
                cols_pills = st.columns(len(sample_choices))
                if "review_input" not in st.session_state:
                    st.session_state["review_input"] = "This product is amazing! I loved it, the quality is top-notch."
                    
                for idx, sample in enumerate(sample_choices):
                    if cols_pills[idx].button(sample["label"], key=f"pill_sample_{idx}", use_container_width=True):
                        st.session_state["review_input"] = sample["text"]
                        st.session_state["auto_analyze"] = True

            # Review Text Area Input bound to session state key
            user_input_review = st.text_area("✍️ Review Content", key="review_input", height=120)
            
            # Check trigger
            analyze_triggered = st.button("🚀 Analyze Sentiment Patterns", use_container_width=True)
            if st.session_state.get("auto_analyze"):
                st.session_state["auto_analyze"] = False  # Reset
                analyze_triggered = True
        
        if analyze_triggered:
            if not user_input_review.strip():
                st.warning("Please enter some review content first.")
            else:
                with st.spinner("Decoding sentiment signals..."):
                    # 1. Overall sentiment
                    sentiment_out = predict_sentiment_with_confidence([user_input_review], selected_model_path, VECTORIZER_PATH)[0]
                    label = sentiment_out["label"]
                    conf = sentiment_out["confidence"]
                    
                    # 2. Aspects extraction
                    aspects_out = {}
                    try:
                        aspects_out = analyze_aspects(user_input_review, selected_model_path, VECTORIZER_PATH)
                    except Exception as e:
                        st.write(f"Aspect analysis skipped: {e}")
                        
                    # 3. Word cloud
                    wc_img_path = VIS_DIR / "wordcloud_from_input.png"
                    try:
                        generate_wordcloud([user_input_review], wc_img_path)
                    except Exception:
                        wc_img_path = None
                        
                    # 4. SHAP Explanation
                    shap_data = None
                    try:
                        shap_model, shap_vectorizer = load_model_and_vectorizer(selected_model_path)
                        if shap_model is not None and shap_vectorizer is not None:
                            shap_data = explain_with_shap(shap_model, shap_vectorizer, [user_input_review])
                    except Exception:
                        shap_data = None
                        
                    # 5. Fake review score
                    fake_score_out = None
                    try:
                        fake_score_out = predict_unsupervised_fake([user_input_review])[0]
                    except Exception:
                        fake_score_out = None

                # ---- DISPLAY RESULTS ----
                st.subheader("📊 Sentiment Analysis Results")
                
                col_left, col_right = st.columns([1.1, 0.9])
                
                with col_left:
                    # Verdict Card
                    st.markdown(render_sentiment_card(label, conf), unsafe_allow_html=True)
                    
                    # Highlight words in quote box
                    with st.container(key="card_highlights", border=True):
                        st.markdown("### 🔍 Highlighted Terms")
                        display_text = user_input_review.replace("fast", '<span class="hl-success" style="color: #4C1D95; background: rgba(76, 29, 149, 0.1);">fast</span>') \
                                                        .replace("cheap", '<span class="hl-danger" style="color: #4C1D95; background: rgba(76, 29, 149, 0.1);">cheap</span>') \
                                                        .replace("amazing", '<span class="hl-success" style="color: #4C1D95; background: rgba(76, 29, 149, 0.1);">amazing</span>') \
                                                        .replace("excellent", '<span class="hl-success" style="color: #4C1D95; background: rgba(76, 29, 149, 0.1);">excellent</span>') \
                                                        .replace("broken", '<span class="hl-danger" style="color: #4C1D95; background: rgba(76, 29, 149, 0.1);">broken</span>') \
                                                        .replace("terrible", '<span class="hl-danger" style="color: #4C1D95; background: rgba(76, 29, 149, 0.1);">terrible</span>')
                        st.markdown(f'<div class="quote-box">"{display_text}"</div>', unsafe_allow_html=True)
                    
                    # Aspects
                    with st.container(key="card_aspects", border=True):
                        st.markdown("### 📍 Feature Aspect Sentiments")
                        if not aspects_out:
                            st.info("No target aspect terms (e.g. quality, price, delivery) detected in review context.")
                        else:
                            st.markdown(render_aspect_grid(aspects_out), unsafe_allow_html=True)

                with col_right:
                    # Fake Review Scoring
                    if fake_score_out is not None:
                        st.markdown(render_fraud_card(fake_score_out["score"], fake_score_out["label"]), unsafe_allow_html=True)
                    
                    # Word Cloud
                    with st.container(key="card_wordcloud", border=True):
                        st.markdown("### ☁️ Review Word Cloud")
                        if wc_img_path and wc_img_path.exists():
                            st.image(str(wc_img_path), use_container_width=True)
                        else:
                            st.info("Word cloud generation is unavailable.")

                # SHAP Explainability Chart
                with st.container(key="card_shap", border=True):
                    st.markdown("### 🧩 SHAP Explainability: Local Feature Attributions")
                    if shap_data is None or shap_data.get("shap_values") is None or not PLOTLY_AVAILABLE:
                        st.info("SHAP explanation or Plotly drawing is unavailable.")
                    else:
                        shap_vals = shap_data["shap_values"]
                        feature_names = shap_data["feature_names"]
                        
                        if isinstance(shap_vals, list):
                            cls_idx = 1 if label == "positive" else 0
                            arr = np.array(shap_vals[cls_idx])
                        else:
                            arr = np.array(shap_vals)
                        
                        vals = arr[0] if arr.ndim == 2 else arr
                        top_idx = np.argsort(np.abs(vals))[::-1][:10]
                        top_words = [feature_names[i] for i in top_idx if i < len(feature_names)]
                        top_scores = [vals[i] for i in top_idx if i < len(feature_names)]
                        
                        if not top_words:
                            st.info("No matching TF-IDF features were found to explain.")
                        else:
                            df_shap = pd.DataFrame({
                                "Word Feature": top_words,
                                "Impact Score": top_scores,
                                "Attribution": ["Positive Attribution 🟢" if x > 0 else "Negative Attribution 🔴" for x in top_scores]
                            })
                            df_shap = df_shap.iloc[::-1]  # Reverse for chart
                            
                            fig_shap = px.bar(
                                df_shap, x="Impact Score", y="Word Feature", color="Attribution",
                                orientation="h",
                                color_discrete_map={"Positive Attribution 🟢": "#1565C0", "Negative Attribution 🔴": "#C62828"},
                                template="plotly_white"
                            )
                            fig_shap.update_layout(
                                paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)',
                                margin=dict(l=10, r=10, t=10, b=10),
                                xaxis_title="Impact Score (Positive values push towards POSITIVE sentiment)",
                                yaxis_title="",
                                legend_title="",
                                xaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                                yaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                                legend=dict(font=dict(color='#333333'))
                            )
                            st.plotly_chart(fig_shap, theme=None, use_container_width=True)

                # Feedback Panel
                with st.container(key="card_feedback", border=True):
                    st.markdown("### 💬 Provide Model Assessment Feedback")
                    
                    feedback_cols = st.columns([1, 2])
                    with feedback_cols[0]:
                        feedback_assessment = st.radio(
                            "Rate prediction accuracy:",
                            ["😍 Perfect & Accurate", "👍 Mostly Correct", "😐 Neutral / Unsure", "👎 Incorrect"],
                            index=0
                        )
                    with feedback_cols[1]:
                        feedback_comment = st.text_area("Optional feedback comment:", "", height=85)
                        
                    if st.button("Submit Assessment & Save Review"):
                        try:
                            fb_path = REPORTS_DIR / "feedbacks.csv"
                            row = {
                                "timestamp": datetime.utcnow().isoformat(),
                                "product_review": user_input_review,
                                "pred_label_product": label,
                                "pred_confidence_product": conf,
                                "fake_score_product": fake_score_out["score"] if fake_score_out else None,
                                "feedback_rating": feedback_assessment,
                                "feedback_comment": feedback_comment if feedback_comment.strip() else None
                            }
                            if fb_path.exists():
                                df_fb = pd.read_csv(fb_path)
                                df_fb = pd.concat([df_fb, pd.DataFrame([row])], ignore_index=True)
                            else:
                                df_fb = pd.DataFrame([row])
                            fb_path.parent.mkdir(parents=True, exist_ok=True)
                            df_fb.to_csv(fb_path, index=False)
                            st.success("🎉 Thank you! Feedback recorded successfully.")
                        except Exception as e:
                            st.error(f"Failed to record feedback: {e}")


# -----------------
# 3. PERFORMANCE VISUALS
# -----------------
with tab_visuals:
    st.subheader("📊 Interactive Statistical Diagnostics")
    
    if not PLOTLY_AVAILABLE:
        st.warning("⚠️ Plotly is not installed. Displaying static report image fallbacks.")
        
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            acc_img = VIS_DIR / "model_accuracy.png"
            if acc_img.exists():
                st.image(str(acc_img), caption="Model Accuracy Comparison")
        with col_img2:
            dist_img = VIS_DIR / "label_distribution.png"
            if dist_img.exists():
                st.image(str(dist_img), caption="Dataset Label Distribution")
                
        cm_img = VIS_DIR / "confusion_matrix_logistic_regression.png"
        if cm_img.exists():
            st.image(str(cm_img), caption="Confusion Matrix Heatmap", width=600)
    else:
        col_vis1, col_vis2 = st.columns(2)
        
        with col_vis1:
            with st.container(key="card_class_balance", border=True):
                st.subheader("📊 Dataset Class Balance")
                if train_df is not None:
                    train_cnt = train_df["label"].map({0: "Negative Sentiment", 1: "Positive Sentiment"}).value_counts().reset_index()
                    train_cnt.columns = ["Class Label", "Count"]
                    fig_dist = px.bar(train_cnt, x="Class Label", y="Count", color="Class Label", 
                                      color_discrete_map={"Positive Sentiment": "#1565C0", "Negative Sentiment": "#C62828"}, 
                                      template="plotly_white", title="Training Labels Distribution")
                    fig_dist.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        margin=dict(l=10, r=10, t=40, b=10),
                        xaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                        yaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                        legend=dict(font=dict(color='#333333'))
                    )
                    st.plotly_chart(fig_dist, theme=None, use_container_width=True)
                else:
                    dist_img = VIS_DIR / "label_distribution.png"
                    if dist_img.exists():
                        st.image(str(dist_img), use_container_width=True)
                    else:
                        st.info("Label distribution plot unavailable.")

        with col_vis2:
            with st.container(key="card_accuracies", border=True):
                st.subheader("🎯 Classifier Accuracies")
                if metrics:
                    model_names = list(metrics.keys())
                    accuracies = [metrics[name].get("accuracy", 0.0) for name in model_names]
                    df_acc = pd.DataFrame({"Model": model_names, "Accuracy": accuracies}).sort_values("Accuracy", ascending=True)
                    
                    fig_acc = px.bar(df_acc, x="Accuracy", y="Model", orientation="h", color="Accuracy",
                                     color_continuous_scale=["#C62828", "#6A1B9A", "#1565C0"],
                                     template="plotly_white", title="Model Accuracy Comparison")
                    fig_acc.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        xaxis_tickformat="%",
                        margin=dict(l=10, r=10, t=40, b=10),
                        xaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                        yaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333')))
                    )
                    st.plotly_chart(fig_acc, theme=None, use_container_width=True)
                else:
                    acc_img = VIS_DIR / "model_accuracy.png"
                    if acc_img.exists():
                        st.image(str(acc_img), use_container_width=True)
                    else:
                        st.info("Model accuracy plot unavailable.")

        # Confusion Matrix Heatmap
        with st.container(key="card_confusion_matrix", border=True):
            st.subheader("🔥 Confusion Matrix")
            if metrics:
                sel_cm_model = st.selectbox("Select model for Confusion Matrix Heatmap", sorted(metrics.keys()))
                matrix = metrics.get(sel_cm_model, {}).get("confusion_matrix")
                if matrix:
                    z = [[int(val) for val in row] for row in matrix]
                    x = ["Predicted Negative", "Predicted Positive"]
                    y = ["Actual Negative", "Actual Positive"]
                    
                    fig_cm = go.Figure(data=go.Heatmap(z=z, x=x, y=y, 
                                                       colorscale=[[0, '#ffffff'], [0.5, '#6A1B9A'], [1, '#1565C0']],
                                                       text=z, texttemplate="%{text}", textfont={"size": 15, "color": "#333333"}))
                    fig_cm.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        template="plotly_white",
                        title=f"Confusion Matrix ({sel_cm_model})",
                        margin=dict(l=10, r=10, t=40, b=10),
                        xaxis=dict(tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                        yaxis=dict(tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333')))
                    )
                    st.plotly_chart(fig_cm, theme=None, use_container_width=True)
                else:
                    st.info("No confusion matrix available in metrics.")
            else:
                cm_img = VIS_DIR / "confusion_matrix_logistic_regression.png"
                if cm_img.exists():
                    st.image(str(cm_img), width=600)
                else:
                    st.info("Confusion matrix image unavailable.")


# -----------------
# 4. DATA EXPLORER & BATCH
# -----------------
with tab_models:
    st.subheader("📁 Data Diagnostics & File Batches")
    
    # 4.1 Model Metrics Summary
    with st.container(key="card_metrics_summary", border=True):
        st.subheader("🎯 Performance Reports Summary")
        if metrics:
            comp_rows = []
            for name, m in metrics.items():
                comp_rows.append({"Model": name, "Accuracy": m.get("accuracy", None)})
            comp_df = pd.DataFrame(comp_rows).set_index("Model")
            st.dataframe(comp_df.style.format({"Accuracy": "{:.2%}"}), use_container_width=True)
            
            # Classification report selector
            st.markdown("---")
            report_model = st.selectbox("Select model to inspect detailed metrics:", sorted(metrics.keys()))
            report = metrics[report_model].get("classification_report", {})
            if report:
                report_df = pd.DataFrame(report).transpose().rename_axis("Metric Category").reset_index()
                report_df["support"] = report_df["support"].astype(int, errors="ignore")
                st.dataframe(report_df.style.format({
                    "precision": "{:.2%}", "recall": "{:.2%}", "f1-score": "{:.2%}"
                }, subset=["precision", "recall", "f1-score"]), use_container_width=True)
        else:
            st.warning("Metrics file reports are missing. Run `python main.py` first.")
    
    # 4.2 Global SHAP Feature Importance
    with st.container(key="card_global_shap", border=True):
        st.subheader("🌍 Global Feature Word Contributions (Model-wide)")
        try:
            g_model, g_vectorizer = load_model_and_vectorizer(MODEL_PATH)
            if g_model is None or g_vectorizer is None or train_df is None:
                st.info("Global SHAP calculation requires a saved best_model, tfidf_vectorizer, and processed train dataset.")
            else:
                sample_texts = train_df["clean_review"].dropna().astype(str).tolist()[:200]
                if not sample_texts:
                    st.info("Not enough data to calculate global SHAP values.")
                else:
                    with st.spinner("Computing global SHAP feature impact..."):
                        expl = explain_with_shap(g_model, g_vectorizer, sample_texts)
                        shap_vals = expl.get("shap_values")
                        feature_names = expl.get("feature_names", [])
                        
                    if shap_vals is None:
                        st.info("SHAP values are not available for this model type.")
                    elif not PLOTLY_AVAILABLE:
                        arr = np.array(shap_vals[0] if isinstance(shap_vals, list) else shap_vals)
                        mean_abs = np.mean(np.abs(arr), axis=0)
                        idx = np.argsort(mean_abs)[::-1][:20]
                        rows = [(feature_names[i] if i < len(feature_names) else str(i), float(mean_abs[i])) for i in idx]
                        imp_df = pd.DataFrame(rows, columns=["Word Feature", "Mean Absolute SHAP"]).set_index("Word Feature")
                        st.dataframe(imp_df, use_container_width=True)
                    else:
                        arr = np.array(shap_vals[0] if isinstance(shap_vals, list) else shap_vals)
                        mean_abs = np.mean(np.abs(arr), axis=0)
                        idx = np.argsort(mean_abs)[::-1][:15]
                        top_words = [feature_names[i] for i in idx if i < len(feature_names)]
                        top_vals = [float(mean_abs[i]) for i in idx if i < len(feature_names)]
                        
                        df_global = pd.DataFrame({"Word": top_words, "Impact": top_vals}).sort_values("Impact", ascending=True)
                        
                        fig_global = px.bar(df_global, x="Impact", y="Word", orientation="h",
                                            color="Impact", color_continuous_scale=["#6A1B9A", "#1565C0", "#2E7D32"],
                                            template="plotly_white", title="Global SHAP Top 15 Feature Importances")
                        fig_global.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            margin=dict(l=10, r=10, t=40, b=10),
                            xaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333'))),
                            yaxis=dict(gridcolor='#D0D0D0', showgrid=True, tickfont=dict(color='#333333'), title=dict(font=dict(color='#333333')))
                        )
                        st.plotly_chart(fig_global, theme=None, use_container_width=True)
        except Exception as e:
            st.error(f"Global SHAP execution failed: {e}")

    # 4.3 Database preview
    with st.container(key="card_db_explorer", border=True):
        st.subheader("🔍 Database Explorer Preview")
        if train_df is not None:
            st.markdown(f"Displaying a random sample of {min(200, len(train_df))} reviews from the database:")
            # Display indicator
            df_preview = train_df.sample(min(200, len(train_df)), random_state=42).copy()
            if "label" in df_preview.columns:
                df_preview["sentiment_indicator"] = df_preview["label"].map({0: "🔴 Negative", 1: "🟢 Positive"})
            st.dataframe(df_preview, use_container_width=True)
        else:
            st.info("Processed training dataset is not available.")

    # 4.4 Batch Predictions
    with st.container(key="card_batch", border=True):
        st.subheader("📤 Batch Prediction Workspace")
        uploaded_file = st.file_uploader("Upload CSV containing reviews (must have a `review` or `clean_review` column)", type=["csv"], key="batch_uploader")
        
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
            except Exception:
                st.error("Failed to parse uploaded CSV. Ensure it is a valid comma-separated values file.")
                batch_df = None
                
            if batch_df is not None:
                text_col = None
                if "clean_review" in batch_df.columns:
                    text_col = "clean_review"
                elif "review" in batch_df.columns:
                    text_col = "review"
                    
                if not text_col:
                    st.error("Uploaded CSV must contain either a `review` or `clean_review` column.")
                else:
                    st.success(f"Successfully loaded CSV. Found {len(batch_df)} reviews.")
                    
                    # Model selection for batch
                    batch_model_files = [p.name for p in MODELS_DIR.glob("*.pkl") if p.name not in excluded_names]
                    batch_model_name = st.selectbox("Select model for batch predictions", batch_model_files, key="batch_model_selectbox_p")
                    batch_model_path = MODELS_DIR / batch_model_name
                    
                    if st.button("🚀 Execute Batch Predictions", use_container_width=True, key="batch_predict_btn"):
                        with st.spinner("Processing batch predictions..."):
                            texts = batch_df[text_col].astype(str).tolist()
                            
                            # Predictions in batch
                            preds = [predict_sentiment_with_confidence([t], batch_model_path, VECTORIZER_PATH)[0] for t in texts]
                            
                            # Fake scores
                            try:
                                fake_scores = [predict_unsupervised_fake([t])[0] for t in texts]
                            except Exception:
                                fake_scores = [{"label": 0, "score": 0.0} for _ in texts]
                                
                            # Build output DataFrame
                            out_df = batch_df.copy()
                            out_df["pred_label"] = [p["label"] for p in preds]
                            out_df["pred_confidence"] = [p["confidence"] for p in preds]
                            out_df["sentiment_indicator"] = out_df["pred_label"].map({
                                "positive": "🟢 Positive", 
                                "negative": "🔴 Negative", 
                                "neutral": "🟡 Neutral"
                            })
                            out_df["fake_label"] = [f["label"] for f in fake_scores]
                            out_df["fake_score"] = [f["score"] for f in fake_scores]
                            
                            st.subheader("🔍 Prediction Results (First 150 rows preview)")
                            st.dataframe(out_df.head(150), use_container_width=True)
                            
                            # CSV Download button
                            csv_data = out_df.to_csv(index=False).encode("utf-8")
                            st.download_button("📥 Download Predictions CSV", data=csv_data, file_name="predictions.csv", mime="text/csv", key="download_batch_csv")

st.markdown("---")
st.caption("🛍️ E-Commerce Review Sentiment Intelligence Hub • Built with Streamlit, scikit-learn, SHAP, and Plotly.")
