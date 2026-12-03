"""
app.py — WeLoveReviews Sentiment Analysis (Production)

Loads the nlptown BERT model once, runs inference over all reviews in
data/raw/reviews.csv, and writes the enriched output to
data/processed/reviews_with_sentiment.csv.

Usage:
    python src/app.py
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd
from transformers import pipeline

# ---------------------------------------------------------------------------
# Config — model is pinned, never relying on "latest"
# ---------------------------------------------------------------------------
MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "data" / "raw" / "reviews.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "reviews_with_sentiment.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def map_to_band(label: str) -> str:
    """
    Map model label ('1 star' … '5 stars') to sentiment band.

    1–2 stars → negative
    3 stars   → neutral
    4–5 stars → positive
    """
    stars = int(re.search(r"\d", label).group())
    if stars <= 2:
        return "negative"
    elif stars == 3:
        return "neutral"
    else:
        return "positive"


# ---------------------------------------------------------------------------
# Main inference pipeline
# ---------------------------------------------------------------------------

def run(input_path: Path = INPUT_PATH, output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    # 1. Load data
    print(f"Loading reviews from {input_path} …")
    df = pd.read_csv(input_path)
    print(f"  {len(df)} reviews loaded.")

    # 2. Load model ONCE — never inside the loop
    print(f"\nLoading model: {MODEL_NAME} …")
    sentiment = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        truncation=True,
        max_length=512,
    )
    print("  Model ready.")

    # 3. Batch inference
    print("\nRunning inference …")
    texts = df["review_text"].tolist()
    results = sentiment(texts, batch_size=32)

    df["predicted_stars"] = [int(re.search(r"\d", r["label"]).group()) for r in results]
    df["predicted_score"] = [round(r["score"], 4) for r in results]
    df["sentiment_band"] = [map_to_band(r["label"]) for r in results]
    print("  Done.")

    # 4. Summary
    band_counts = df["sentiment_band"].value_counts()
    total = len(df)
    print("\n=== Sentiment distribution ===")
    for band in ["positive", "neutral", "negative"]:
        n = band_counts.get(band, 0)
        print(f"  {band.capitalize():10s}: {n:4d}  ({n / total * 100:.1f}%)")
    print(f"\n  Human avg rating   : {df['rating'].mean():.2f} / 5")
    print(f"  Model avg predicted: {df['predicted_stars'].mean():.2f} / 5")

    # 5. Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_cols = ["review_id", "rating", "review_text", "predicted_stars", "predicted_score", "sentiment_band"]
    df[out_cols].to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")

    return df


if __name__ == "__main__":
    run()
