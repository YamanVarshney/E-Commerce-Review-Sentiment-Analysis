from __future__ import annotations

from pathlib import Path

from src.feature_extraction import build_tfidf_features
from src.preprocessing import preprocess_data
from src.train_model import train_models, evaluate_models
from src.evaluate_model import save_metrics
from src.utils import ensure_project_structure


def run_pipeline(base_dir: str | Path | None = None, max_samples: int = 20000) -> None:
    base_dir = ensure_project_structure(base_dir)
    raw_dir = base_dir / "data" / "Raw"
    processed_dir = base_dir / "data" / "processed"
    models_dir = base_dir / "models"
    reports_dir = base_dir / "reports"

    train_df, test_df = preprocess_data(raw_dir, processed_dir, max_rows=max_samples)

    _, X_train, X_test, y_train, y_test = build_tfidf_features(
        train_df, test_df, processed_dir / "tfidf_features.pkl"
    )
    from src.fake_detection import train_unsupervised_fake_detector
    train_unsupervised_fake_detector(train_df["clean_review"], models_dir / "fake_detector_unsupervised.pkl")

    models = train_models(X_train, y_train, models_dir)
    results = evaluate_models(models, X_test, y_test)
    save_metrics(results, reports_dir / "metrics.json")

    print("Pipeline completed successfully.")
    print(f"Processed data saved to: {processed_dir}")
    print(f"Models saved to: {models_dir}")
    print(f"Metrics saved to: {reports_dir / 'metrics.json'}")


if __name__ == "__main__":
    run_pipeline()
