from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import re
import nltk

from .predict import predict_sentiment_with_confidence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def ensure_nltk() -> None:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")


def load_aspect_list(path: Path | None = None) -> List[str]:
    default_aspects = [
        "product", "item", "quality", "material", "price", "cost", "value", 
        "shipping", "delivery", "service", "support", "fit", "size", "design"
    ]
    
    if path is None:
        path = DATA_DIR / "aspect_summary.csv"
        
    aspects = []
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as handle:
                # expect header 'aspect,count'
                next(handle, None)
                for line in handle:
                    parts = line.strip().split(",")
                    if parts and parts[0].strip():
                        aspects.append(parts[0].strip().lower())
        except Exception:
            pass
            
    # Merge lists while preserving uniqueness and order
    seen = set()
    merged_aspects = []
    for asp in aspects + default_aspects:
        if asp not in seen:
            seen.add(asp)
            merged_aspects.append(asp)
            
    return merged_aspects


def extract_aspects_from_text(text: str, aspects: List[str]) -> Dict[str, List[str]]:
    """Return mapping aspect -> list of sentences mentioning it."""
    ensure_nltk()
    sentences = nltk.tokenize.sent_tokenize(str(text))
    aspect_matches: Dict[str, List[str]] = {a: [] for a in aspects}
    for sent in sentences:
        lower = sent.lower()
        for aspect in aspects:
            # simple word boundary match
            if re.search(rf"\b{re.escape(aspect.lower())}\b", lower):
                aspect_matches.setdefault(aspect, []).append(sent)
    # prune empty lists
    return {k: v for k, v in aspect_matches.items() if v}


def analyze_aspects(text: str, model_path: str | Path | None = None, vectorizer_path: str | Path | None = None) -> Dict[str, Dict]:
    """Analyze sentiment per aspect found in text.

    Returns mapping aspect -> {label: 'positive'|'negative', confidence: float, sentences: [...]}
    """
    aspects = load_aspect_list()
    if not aspects:
        return {}

    matches = extract_aspects_from_text(text, aspects)
    results: Dict[str, Dict] = {}
    for aspect, sents in matches.items():
        # predict sentiment per sentence and aggregate
        preds = predict_sentiment_with_confidence(sents, model_path, vectorizer_path)
        # aggregate by averaging confidence and majority label weighted by confidence
        label_scores = {"positive": 0.0, "negative": 0.0}
        for p in preds:
            label_scores[p["label"]] += p["confidence"]
        chosen = max(label_scores.items(), key=lambda x: x[1])[0]
        total_conf = sum([p["confidence"] for p in preds]) / len(preds) if preds else 0.0
        results[aspect] = {"label": chosen, "confidence": float(total_conf), "sentences": sents}

    return results
