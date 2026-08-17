from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def train_models(X_train, y_train, models_dir: str | Path) -> Dict[str, object]:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "svm": LinearSVC(random_state=42),
        "naive_bayes": MultinomialNB(),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        path = models_dir / f"{name}.pkl"
        with path.open("wb") as handle:
            pickle.dump(model, handle)
        trained[name] = model

    best_model = trained["logistic_regression"]
    with (models_dir / "best_model.pkl").open("wb") as handle:
        pickle.dump(best_model, handle)

    return trained


def evaluate_models(models: Dict[str, object], X_test, y_test) -> Dict[str, Dict[str, float]]:
    results = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "classification_report": classification_report(y_test, preds, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        }
    return results
