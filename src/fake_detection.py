from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import IsolationForest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


from .preprocessing import clean_text


def train_fake_detector(texts: Iterable[str], labels: Iterable[int], save_path: Path | None = None):
    """Train a simple TF-IDF + LogisticRegression fake-review detector.

    labels: 1 => fake, 0 => genuine
    """
    texts = [clean_text(t) for t in list(texts)]
    labels = np.array(list(labels))
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)

    X_train, X_val, y_train, y_val = train_test_split(X, labels, test_size=0.2, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_val)
    acc = accuracy_score(y_val, preds)
    report = classification_report(y_val, preds, output_dict=True)

    if save_path is None:
        save_path = MODELS_DIR / "fake_detector.pkl"
    with open(save_path, "wb") as handle:
        pickle.dump({"model": clf, "vectorizer": vec}, handle)

    return {"accuracy": acc, "report": report, "model_path": str(save_path)}


def load_fake_detector(path: Path | str | None = None):
    if path is None:
        path = MODELS_DIR / "fake_detector.pkl"
    path = Path(path)
    with path.open("rb") as handle:
        obj = pickle.load(handle)
    return obj["model"], obj["vectorizer"]


def predict_fake(texts: Iterable[str], path: Path | str | None = None):
    model, vectorizer = load_fake_detector(path)
    texts = [clean_text(t) for t in list(texts)]
    X = vectorizer.transform(texts)
    probs = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)
    preds = model.predict(X)
    return [{"label": int(p), "score": float(s)} for p, s in zip(preds, probs)]


def train_unsupervised_fake_detector(texts: Iterable[str], save_path: Path | None = None, contamination: float = 0.01):
    """Train an unsupervised IsolationForest on TF-IDF features to score anomalous (possible fake) reviews.

    Returns a dict with model_path and contamination used.
    """
    texts = [clean_text(t) for t in list(texts)]
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)

    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    iso.fit(X.toarray())

    train_scores = iso.score_samples(X.toarray())
    train_min = float(train_scores.min())
    train_max = float(train_scores.max())

    if save_path is None:
        save_path = MODELS_DIR / "fake_detector_unsupervised.pkl"
    with open(save_path, "wb") as handle:
        pickle.dump({
            "model": iso, 
            "vectorizer": vec,
            "train_min": train_min,
            "train_max": train_max
        }, handle)

    return {"model_path": str(save_path), "contamination": contamination, "train_min": train_min, "train_max": train_max}


def predict_unsupervised_fake(texts: Iterable[str], path: Path | str | None = None):
    """Return anomaly scores calibrated against training distribution bounds (0 to 1 scale)."""
    if path is None:
        path = MODELS_DIR / "fake_detector_unsupervised.pkl"
    with open(path, "rb") as handle:
        obj = pickle.load(handle)
    model = obj["model"]
    vectorizer = obj["vectorizer"]
    train_min = obj.get("train_min", -1.0)
    train_max = obj.get("train_max", 0.0)

    texts = [clean_text(t) for t in list(texts)]
    X = vectorizer.transform(texts)
    
    scores = model.score_samples(X.toarray())
    preds = model.predict(X.toarray())
    
    # Calculate anomaly score (suspicion score) scaled relative to the training distribution min/max
    norm = (train_max - train_min) if train_max != train_min else 1.0
    return [
        {
            "label": int(int(p) == -1), 
            "score": float(np.clip((train_max - float(s)) / norm, 0.0, 1.0))
        } 
        for p, s in zip(preds, scores)
    ]
