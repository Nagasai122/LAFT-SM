"""TF-IDF baseline for SQL-injection detection.

TfidfLinearBaseline: character n-gram TF-IDF features and a linear classifier (logistic regression, or a linear SVM
with Platt scaling). Interface: .fit(train_queries, train_labels); .predict_proba(queries) returns P(malicious).
laftsm.models.classical_cells builds the classical cells of the experiments on it.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ── Base class ─────────────────────────────────────────────────────────────────

class BaseBaseline(ABC):
    """Abstract interface for classical SQLi baselines."""

    name: str = "base"

    @abstractmethod
    def fit(self, queries: list[str] | pd.Series, labels: np.ndarray) -> None:
        """Train the baseline (no-op for rule-based detectors)."""

    @abstractmethod
    def predict_proba(self, queries: list[str] | pd.Series) -> np.ndarray:
        """Return P(malicious) for each query, shape (n,)."""


# ── 2. TF-IDF + Linear classifier ─────────────────────────────────────────────

class TfidfLinearBaseline(BaseBaseline):
    """TF-IDF character n-gram features + linear classifier.

    Default: LogisticRegression. Set ``use_svc=True`` for LinearSVC
    with Platt scaling (CalibratedClassifierCV).
    """

    name = "tfidf_logreg"

    def __init__(
        self,
        analyzer: str = "char_wb",
        ngram_range: tuple[int, int] = (2, 5),
        max_features: int = 50_000,
        use_svc: bool = False,
    ):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
        )
        self.use_svc = use_svc
        self.clf = None
        if use_svc:
            self.name = "tfidf_svc"

    def fit(self, queries: list[str] | pd.Series, labels: np.ndarray) -> None:
        """Fit TF-IDF vectorizer and linear classifier."""
        queries_list = [str(q) for q in queries]
        X = self.vectorizer.fit_transform(queries_list)
        y = np.asarray(labels, dtype=int)

        if self.use_svc:
            from sklearn.svm import LinearSVC
            from sklearn.calibration import CalibratedClassifierCV
            base = LinearSVC(max_iter=2000, dual="auto")
            self.clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
        else:
            from sklearn.linear_model import LogisticRegression
            self.clf = LogisticRegression(max_iter=1000, solver="lbfgs")

        self.clf.fit(X, y)
        log.info("[%s] Trained on %d samples, %d features",
                 self.name, X.shape[0], X.shape[1])

    def predict_proba(self, queries: list[str] | pd.Series) -> np.ndarray:
        """Return P(malicious) from the fitted classifier."""
        if self.clf is None:
            raise RuntimeError("Call fit() before predict_proba()")
        queries_list = [str(q) for q in queries]
        X = self.vectorizer.transform(queries_list)
        # predict_proba returns (n, 2) — we want P(class=1)
        return self.clf.predict_proba(X)[:, 1]
