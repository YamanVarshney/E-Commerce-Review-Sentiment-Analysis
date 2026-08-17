from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    px = None
    go = None
    PLOTLY_AVAILABLE = False

ROOT_DIR = Path(__file__).resolve().parents[1]
VIS_DIR = ROOT_DIR / "visualizations"
METRICS_PATH = ROOT_DIR / "reports" / "metrics.json"
TRAIN_PATH = ROOT_DIR / "data" / "processed" / "cleaned_train.csv"
TEST_PATH = ROOT_DIR / "data" / "processed" / "cleaned_test.csv"

VIS_DIR.mkdir(parents=True, exist_ok=True)


def load_metrics(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_dataframe(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_figure(fig: plt.Figure, filename: str) -> Path:
    output_path = VIS_DIR / filename
    # Apply a dark theme to figures so they match dark Streamlit themes.
    bg_color = "#0f1115"
    text_color = "#ffffff"
    fig.patch.set_facecolor(bg_color)
    for ax in fig.get_axes():
        ax.set_facecolor(bg_color)
        # axis spines and labels
        for spine in ax.spines.values():
            spine.set_color(text_color)
        ax.xaxis.label.set_color(text_color)
        ax.yaxis.label.set_color(text_color)
        ax.title.set_color(text_color)
        ax.tick_params(colors=text_color)
        # if there's a legend, update text color
        leg = ax.get_legend()
        if leg is not None:
            for text in leg.get_texts():
                text.set_color(text_color)

    fig.tight_layout(pad=1.0)
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def save_plotly(fig, filename: str) -> Path | None:
    if not PLOTLY_AVAILABLE:
        return None
    output_path = VIS_DIR / filename
    fig.write_html(output_path, include_plotlyjs='cdn')
    return output_path


def plot_model_accuracy(metrics: dict) -> Path:
    model_names = list(metrics.keys())
    accuracies = [metrics[name].get("accuracy", 0.0) for name in model_names]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(model_names, accuracies, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"][: len(model_names)])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accuracy")
    ax.set_title("Model accuracy comparison")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    for i, value in enumerate(accuracies):
        ax.text(value + 0.01, i, f"{value:.2%}", va="center")
    png = save_figure(fig, "model_accuracy.png")
    if PLOTLY_AVAILABLE:
        df_acc = pd.DataFrame({"model": model_names, "accuracy": accuracies})
        figly = px.bar(df_acc, x="accuracy", y="model", orientation="h", color="accuracy", color_continuous_scale=["#c44e52","#f6c85f","#55a868"], template="plotly_dark", title="Model accuracy")
        figly.update_layout(xaxis_tickformat="%")
        save_plotly(figly, "model_accuracy.html")
    return png


def plot_label_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Path:
    train_counts = train_df["label"].map({0: "negative", 1: "positive"}).value_counts().reindex(["positive", "negative"])
    test_counts = test_df["label"].map({0: "negative", 1: "positive"}).value_counts().reindex(["positive", "negative"])

    labels = ["positive", "negative"]
    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([pos - width / 2 for pos in x], train_counts[labels], width, label="Train", color="#4c72b0")
    ax.bar([pos + width / 2 for pos in x], test_counts[labels], width, label="Test", color="#55a868")

    ax.set_ylabel("Count")
    ax.set_title("Label distribution for training and test data")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    for pos, count in zip([pos - width / 2 for pos in x], train_counts[labels]):
        ax.text(pos, count + max(train_counts[labels].max(), test_counts[labels].max()) * 0.01, f"{int(count)}", ha="center")
    for pos, count in zip([pos + width / 2 for pos in x], test_counts[labels]):
        ax.text(pos, count + max(train_counts[labels].max(), test_counts[labels].max()) * 0.01, f"{int(count)}", ha="center")

    png = save_figure(fig, "label_distribution.png")
    if PLOTLY_AVAILABLE:
        df_plot = pd.DataFrame({"label": labels, "train": train_counts[labels].values, "test": test_counts[labels].values})
        df_m = df_plot.melt(id_vars=["label"], value_vars=["train", "test"], var_name="set", value_name="count")
        figly = px.bar(df_m, x="label", y="count", color="set", barmode="group", template="plotly_dark", color_discrete_map={"train":"#4c72b0","test":"#55a868"}, title="Label distribution")
        save_plotly(figly, "label_distribution.html")
    return png


def plot_confusion_matrix(metrics: dict, model_name: str = "logistic_regression") -> Path:
    matrix = metrics.get(model_name, {}).get("confusion_matrix")
    if not matrix:
        raise ValueError(f"No confusion matrix found for model '{model_name}'.")

    fig, ax = plt.subplots(figsize=(6, 5))
    matrix_data = [[int(value) for value in row] for row in matrix]
    heatmap = ax.imshow(matrix_data, interpolation="nearest", cmap="Blues")
    ax.set_title(f"Confusion matrix ({model_name})")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["negative", "positive"])
    ax.set_yticklabels(["negative", "positive"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix_data[i][j], ha="center", va="center", color="white" if matrix_data[i][j] > max(max(matrix_data)) * 0.5 else "black")

    cbar = fig.colorbar(heatmap, ax=ax)
    cbar.ax.set_ylabel("Count", rotation=-90, va="bottom")
    png = save_figure(fig, "confusion_matrix_logistic_regression.png")
    if PLOTLY_AVAILABLE:
        z = matrix_data
        x = ["Predicted negative", "Predicted positive"]
        y = ["Actual negative", "Actual positive"]
        figly = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale=[[0,'#0f1720'],[0.5,'#f6c85f'],[1,'#28c76f']]))
        figly.update_layout(template="plotly_dark", title=f"Confusion matrix ({model_name})")
        save_plotly(figly, "confusion_matrix_logistic_regression.html")
    return png


def main() -> None:
    metrics = load_metrics(METRICS_PATH)
    train_df = load_dataframe(TRAIN_PATH)
    test_df = load_dataframe(TEST_PATH)

    print("Generating visualizations in:", VIS_DIR)
    print(plot_model_accuracy(metrics))
    print(plot_label_distribution(train_df, test_df))
    print(plot_confusion_matrix(metrics, model_name="logistic_regression"))
    print("Visualizations generated successfully.")


if __name__ == "__main__":
    main()
