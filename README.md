# E-Commerce Review Sentiment Analysis

This project trains a sentiment classifier for Amazon-style product reviews.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the full pipeline:
   ```bash
   python main.py
   ```

## Project structure

- data/Raw contains the original review files.
- data/Processed stores cleaned train/test CSV files.
- models stores trained classifiers.
- reports stores evaluation metrics.

## Dashboard Features

The Streamlit dashboard (dashboard/app.py) includes:

- Aspect-based sentiment analysis: extracts known aspects from a review and shows per-aspect sentiment and confidence.
- Model comparison table: quick view of saved models and accuracies from `reports/metrics.json`.
- Interactive charts: label distribution and other interactive plots sourced from processed data.
- Confidence score: overall prediction includes a progress bar showing model confidence.
- Word clouds: generate a quick word cloud from input text or datasets for visual inspection.

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

Notes:
- If you see sklearn version warnings when loading saved models, re-save models using your current scikit-learn version to avoid compatibility issues.
- Add or update `data/processed/aspect_summary.csv` to control which aspects are detected.
