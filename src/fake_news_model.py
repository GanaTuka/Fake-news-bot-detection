from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


LIAR_COLUMNS = [
    "id",
    "label_text",
    "statement",
    "subject",
    "speaker",
    "job_title",
    "state",
    "party",
    "barely_true_count",
    "false_count",
    "half_true_count",
    "mostly_true_count",
    "pants_fire_count",
    "context",
]

FALSE_LABELS = {"false", "barely-true", "pants-fire"}


class FakeNewsDetector:
    """Explainable fake-news classifier trained from benchmark and local data."""

    def __init__(self, dataset_path: Path):
        self.dataset_path = dataset_path
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 3),
                        min_df=1,
                        sublinear_tf=True,
                        max_features=30000,
                        stop_words="english",
                    ),
                ),
                ("model", CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000), cv=3)),
            ]
        )
        self.is_trained = False
        self.metrics = {}

    def train(self) -> None:
        data = self._load_training_data().dropna(subset=["text", "label"])
        data = data[data["text"].astype(str).str.len() > 5]
        self.pipeline.fit(data["text"].astype(str), data["label"].astype(int))
        self.is_trained = True
        predictions = self.pipeline.predict(data["text"].astype(str))
        self.metrics = {
            "training_rows": int(len(data)),
            "accuracy": round(float(accuracy_score(data["label"].astype(int), predictions)), 3),
            "f1": round(float(f1_score(data["label"].astype(int), predictions)), 3),
        }

    def risk_scores(self, texts: pd.Series) -> pd.Series:
        if not self.is_trained:
            self.train()
        probabilities = self.pipeline.predict_proba(texts.fillna("").astype(str))[:, 1]
        return pd.Series((probabilities * 100).round(1), index=texts.index)

    def top_model_terms(self, text: str, limit: int = 5) -> list[str]:
        if not self.is_trained:
            self.train()
        vectorizer = self.pipeline.named_steps["tfidf"]
        model = self.pipeline.named_steps["model"].calibrated_classifiers_[0].estimator
        vector = vectorizer.transform([text])
        if vector.nnz == 0:
            return []
        feature_names = vectorizer.get_feature_names_out()
        coefs = model.coef_[0]
        scores = vector.multiply(coefs).tocoo()
        ranked = sorted(zip(scores.col, scores.data), key=lambda item: item[1], reverse=True)
        return [feature_names[column] for column, score in ranked[:limit] if score > 0]

    def _load_training_data(self) -> pd.DataFrame:
        frames = []
        liar_dir = self.dataset_path.parent / "liar"
        for name in ["train.tsv", "valid.tsv", "test.tsv"]:
            path = liar_dir / name
            if path.exists():
                liar = pd.read_csv(path, sep="\t", names=LIAR_COLUMNS, quoting=3)
                frames.append(
                    pd.DataFrame(
                        {
                            "text": liar["statement"].astype(str),
                            "label": liar["label_text"].isin(FALSE_LABELS).astype(int),
                        }
                    )
                )

        if self.dataset_path.exists():
            local = pd.read_csv(self.dataset_path)
            if {"text", "label"}.issubset(local.columns):
                frames.append(local[["text", "label"]])

        if not frames:
            raise FileNotFoundError("No fake-news training dataset found.")
        return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])
