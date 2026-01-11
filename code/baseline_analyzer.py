"""Baseline comparator required for Track B robustness scoring."""

from __future__ import annotations

from typing import List, Optional, Tuple

import logging

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class BaselineAnalyzer:
    """Baseline consistency detector using TF-IDF + Logistic Regression."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.model = LogisticRegression(max_iter=1000)
        self.is_trained = False

    def train(self, backstories: List[str], narratives: List[str], labels: Optional[List[int]] = None) -> None:
        """Train baseline model.

        If labels are provided, trains supervised LR; otherwise the analyzer falls back
        to a simple lexical overlap heuristic at inference time.
        """
        logger.info("Training baseline model...")

        combined_texts = [f"{b} {n}" for b, n in zip(backstories, narratives)]
        features = self.vectorizer.fit_transform(combined_texts)

        if labels is not None:
            self.model.fit(features, labels)
            self.is_trained = True
            logger.info("✓ Baseline model trained (supervised)")
        else:
            self.is_trained = False
            logger.info("No labels available; baseline will use overlap heuristic")

    def predict(self, backstory: str, narrative: str) -> Tuple[float, int]:
        """Predict consistency using baseline.

        Returns:
            (score: 0-1, prediction: 0 or 1)
        """
        if not self.is_trained:
            backstory_words = set(backstory.lower().split())
            narrative_words = set(narrative.lower().split())
            denom = max(1, len(backstory_words | narrative_words))
            overlap = len(backstory_words & narrative_words) / denom
            score = float(overlap)
            return score, 1 if score > 0.3 else 0

        combined = f"{backstory} {narrative}"
        features = self.vectorizer.transform([combined])

        try:
            score = float(self.model.predict_proba(features)[0, 1])
        except Exception:
            score = 0.5

        prediction = 1 if score > 0.5 else 0
        return float(np.clip(score, 0.0, 1.0)), prediction
