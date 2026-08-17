from __future__ import annotations

from pathlib import Path


def ensure_project_structure(base_dir: str | Path | None = None) -> Path:
    base_dir = Path(base_dir or Path(__file__).resolve().parent.parent)
    for folder in ["data/Raw", "data/processed", "models", "visualizations", "reports", "notebooks", "dashboard", "src"]:
        (base_dir / folder).mkdir(parents=True, exist_ok=True)
    return base_dir
