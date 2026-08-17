from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict


def save_metrics(results: Dict[str, Any], report_path: str | Path) -> None:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
