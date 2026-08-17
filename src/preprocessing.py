from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Tuple

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


def ensure_nltk_resources() -> None:
    import nltk

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


def clean_text(text: str, stop_words: set[str] | None = None, stemmer: PorterStemmer | None = None) -> str:
    if stop_words is None or stemmer is None:
        ensure_nltk_resources()
        stop_words = set(stopwords.words("english"))
        stemmer = PorterStemmer()

    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [word for word in text.split() if word not in stop_words]
    words = [stemmer.stem(word) for word in words]
    return " ".join(words)


def load_reviews(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            label, review = parts
            rows.append((label, review))
            if max_rows is not None and len(rows) >= max_rows:
                break
    return pd.DataFrame(rows, columns=["label", "review"])


def preprocess_data(raw_dir: str | Path, processed_dir: str | Path, max_rows: int | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_nltk_resources()

    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_reviews(raw_dir / "train.ft.csv", max_rows=max_rows)
    test_df = load_reviews(raw_dir / "test.ft.csv", max_rows=max_rows)

    train_df["label"] = train_df["label"].replace({"__label__1": 0, "__label__2": 1})
    test_df["label"] = test_df["label"].replace({"__label__1": 0, "__label__2": 1})

    train_df["review"] = train_df["review"].fillna("")
    test_df["review"] = test_df["review"].fillna("")
    train_df.dropna(inplace=True)
    test_df.dropna(inplace=True)
    train_df.drop_duplicates(inplace=True)
    test_df.drop_duplicates(inplace=True)

    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    train_df["clean_review"] = train_df["review"].apply(lambda text: clean_text(text, stop_words, stemmer))
    test_df["clean_review"] = test_df["review"].apply(lambda text: clean_text(text, stop_words, stemmer))

    train_df = train_df[train_df["clean_review"].astype(str).str.strip() != ""]
    test_df = test_df[test_df["clean_review"].astype(str).str.strip() != ""]

    train_df.to_csv(processed_dir / "cleaned_train.csv", index=False)
    test_df.to_csv(processed_dir / "cleaned_test.csv", index=False)

    return train_df, test_df
