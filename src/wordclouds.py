from __future__ import annotations

from pathlib import Path
from typing import Iterable

try:
    from wordcloud import WordCloud  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    WordCloud = None

try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    plt = None


def generate_wordcloud(texts: Iterable[str], output_path: str | Path, max_words: int = 100) -> None:
    if WordCloud is None or plt is None:
        raise ImportError("wordcloud and matplotlib are required for word cloud generation")

    text = " ".join([str(t) for t in texts if t])
    wc = WordCloud(width=800, height=400, max_words=max_words, background_color="white").generate(text)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
