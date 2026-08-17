from __future__ import annotations

from pathlib import Path
from typing import Iterable, Dict, Any

import pickle
import numpy as np

try:
    import shap  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    shap = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def load_model_and_vectorizer(path: Path | str | None = None):
    if path is None:
        path = MODELS_DIR / "best_model.pkl"
    with open(path, "rb") as handle:
        model = pickle.load(handle)
    # try to locate a vectorizer in models dir
    vec_path = MODELS_DIR / "tfidf_vectorizer.pkl"
    vectorizer = None
    if vec_path.exists():
        with vec_path.open("rb") as handle:
            vectorizer = pickle.load(handle)
    return model, vectorizer


def explain_with_shap(model, vectorizer, texts: Iterable[str]) -> Dict[str, Any]:
    """Return SHAP values and feature names for given texts.

    This function uses a LinearExplainer for linear models, otherwise KernelExplainer.
    If SHAP is unavailable, it returns an empty result so the dashboard remains usable.
    """
    if shap is None:
        return {"shap_values": None, "feature_names": []}

    X = vectorizer.transform(list(texts)) if vectorizer is not None else None

    if hasattr(model, "coef_") and X is not None:
        explainer = shap.LinearExplainer(model, X, feature_perturbation="interventional")
    else:
        # fallback to KernelExplainer on small sample (slow)
        background = X[:50].toarray() if X is not None else None
        explainer = shap.KernelExplainer(lambda v: model.predict_proba(v) if hasattr(model, "predict_proba") else model.decision_function(v), background)

    shap_values = explainer.shap_values(X)
    feature_names = getattr(vectorizer, "get_feature_names_out", lambda: [])()

    return {"shap_values": shap_values, "feature_names": list(feature_names)}
