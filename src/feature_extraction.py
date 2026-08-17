from __future__ import annotations

import pickle
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(train_df: pd.DataFrame, test_df: pd.DataFrame, features_path: str | Path) -> Tuple[TfidfVectorizer, object, object, object, object]:
    features_path = Path(features_path)
    features_path.parent.mkdir(parents=True, exist_ok=True)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_df["clean_review"])
    X_test = vectorizer.transform(test_df["clean_review"])

    y_train = train_df["label"].astype(int)
    y_test = test_df["label"].astype(int)

    with features_path.open("wb") as handle:
        pickle.dump((vectorizer, X_train, X_test, y_train, y_test), handle)

    vectorizer_path = Path("models") / "tfidf_vectorizer.pkl"
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    with vectorizer_path.open("wb") as handle:
        pickle.dump(vectorizer, handle)

    return vectorizer, X_train, X_test, y_train, y_test
