from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


class FakeNewsDetector:
    """Small, explainable classifier trained from the local labeled dataset."""

    def __init__(self, dataset_path: Path):
        self.dataset_path = dataset_path
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=6000,
                        stop_words="english",
                    ),
                ),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )
        self.is_trained = False

    def train(self) -> None:
        data = pd.read_csv(self.dataset_path).dropna(subset=["text", "label"])
        self.pipeline.fit(data["text"].astype(str), data["label"].astype(int))
        self.is_trained = True

    def risk_scores(self, texts: pd.Series) -> pd.Series:
        if not self.is_trained:
            self.train()
        probabilities = self.pipeline.predict_proba(texts.fillna("").astype(str))[:, 1]
        return pd.Series((probabilities * 100).round(1), index=texts.index)
