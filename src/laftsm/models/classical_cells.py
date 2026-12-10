"""Classical comparison cells: marker-only models, TF-IDF baselines, libinjection and the labelling rules.

Fitted cells are stored with skops (a zip of JSON and arrays). Loading refuses every type outside TRUSTED_TYPES, which
limits what a stored cell can reference; it is meant for cells written by these runs. Cells without fitted parameters
(libinjection, labelling rules) are rebuilt, not stored.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from laftsm.models.classical import TfidfLinearBaseline
from laftsm.models.marker_features import extract_marker_features

MARKER_CELLS = ["markers_lr", "markers_mlp", "markers_gbt"]
TFIDF_CELLS = ["tfidf_lr", "tfidf_svm", "tfidf_lr_m"]
FIXED_CELLS = ["libinjection", "labelling_rules"]          # no training; seed-free; written once per unit with seed 0


class MarkerModel:
    """A scikit-learn classifier on the eight marker features of the frozen extractor."""

    def __init__(self, kind, seed):
        self.clf = {"markers_lr": lambda: LogisticRegression(max_iter=1000),
                    "markers_mlp": lambda: MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=seed),
                    "markers_gbt": lambda: GradientBoostingClassifier(random_state=seed)}[kind]()

    def fit(self, q, y):
        self.clf.fit(extract_marker_features([str(x) for x in q]), np.asarray(y, dtype=int))

    def predict_proba(self, q):
        return self.clf.predict_proba(extract_marker_features([str(x) for x in q]))[:, 1]


class TfidfLrMarkers:
    """tfidf_lr of the frozen code (same vectoriser and classifier settings) with the eight marker columns appended."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=50_000, sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=1000, solver="lbfgs")

    def _x(self, q, fit=False):
        t = [str(x) for x in q]
        X = self.vectorizer.fit_transform(t) if fit else self.vectorizer.transform(t)
        return hstack([X, csr_matrix(extract_marker_features(t))]).tocsr()

    def fit(self, q, y):
        self.clf.fit(self._x(q, True), np.asarray(y, dtype=int))

    def predict_proba(self, q):
        return self.clf.predict_proba(self._x(q))[:, 1]


class Libinjection:
    def __init__(self):
        import libinjection
        self.fn = libinjection.is_sql_injection

    def predict_proba(self, q):
        return np.array([1.0 if self.fn(str(x))["is_sqli"] else 0.0 for x in q], dtype=np.float64)


class LabellingRules:
    """Reference only (circular by construction): 1.0 if the primary labeller assigns a technique family other than Residual."""

    def __init__(self):
        from laftsm.labelling import corrected_labeller
        self.mod = corrected_labeller
        self.fn = getattr(corrected_labeller, "label_family", None) or getattr(corrected_labeller, "assign_family", None) or getattr(corrected_labeller, "label")

    def predict_proba(self, q):
        return np.array([0.0 if self.fn(str(x)) in ("Residual", "Benign", None) else 1.0 for x in q], dtype=np.float64)


def build(cell, seed):
    base = cell.replace("_aug", "")
    if base in MARKER_CELLS:
        return MarkerModel(base, seed)
    if base == "tfidf_lr":
        return TfidfLinearBaseline(use_svc=False)
    if base == "tfidf_svm":
        return TfidfLinearBaseline(use_svc=True)
    if base == "tfidf_lr_m":
        return TfidfLrMarkers()
    return {"libinjection": Libinjection, "labelling_rules": LabellingRules}[base]()


# types a stored cell may contain; a file naming any other type is refused
TRUSTED_TYPES = sorted({
    f"{__name__}.MarkerModel", f"{__name__}.TfidfLrMarkers", "laftsm.models.classical.TfidfLinearBaseline",
    # scikit-learn internals of the fitted cells that skops does not trust by default
    "sklearn.neural_network._stochastic_optimizers.AdamOptimizer", "sklearn.tree._tree.Tree",
    "sklearn.calibration._CalibratedClassifier", "sklearn.calibration._SigmoidCalibration",
})


def save(model, path: str | Path) -> None:
    """Store a fitted cell with skops."""
    import skops.io as sio
    sio.dump(model, str(path))


def load(path: str | Path):
    """Load a cell stored by save(); refuse a file that names a type outside TRUSTED_TYPES and skops' defaults."""
    import skops.io as sio
    untrusted = sio.get_untrusted_types(file=str(path))
    refused = sorted(set(untrusted) - set(TRUSTED_TYPES))
    if refused:
        raise ValueError(f"{path}: refused types {refused}")
    return sio.load(str(path), trusted=untrusted)
