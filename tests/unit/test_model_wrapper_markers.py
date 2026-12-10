"""ModelWrapper and the marker features (laftsm.models.mlp_classifier).

A marker-fused wrapper is detected from the input width of its MLP and requires the marker array of the raw query
text; the tokenised text cannot replace it, because the tokeniser removes the substrings the marker rules match.
"""
import numpy as np
import pytest

from laftsm.config import FASTTEXT_DIM
from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.marker_features import MARKER_DIM, extract_marker_features
from laftsm.models.mlp_classifier import MLPClassifier, ModelWrapper


def _marker_fused_wrapper():
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM + MARKER_DIM)
    return ModelWrapper(pooler, mlp, device="cpu")


def test_uses_markers_detected_from_mlp_shape():
    plain = ModelWrapper(AttentionPooling(embed_dim=FASTTEXT_DIM), MLPClassifier(), device="cpu")
    fused = _marker_fused_wrapper()
    assert plain.uses_markers is False
    assert fused.uses_markers is True


def test_predict_proba_requires_markers_when_fused():
    wrapper = _marker_fused_wrapper()
    X = np.random.randn(2, 5, FASTTEXT_DIM).astype(np.float32)
    mask = np.ones((2, 5), dtype=bool)
    with pytest.raises(ValueError):
        wrapper.predict_proba(X, mask)


def test_tokenized_rejoin_loses_marker_signal():
    """Documents why markers can't be recomputed from tokenized text: the
    tokeniser destroys the substrings the marker regexes look for."""
    from laftsm.models.tokeniser import tokenize_sql

    query = "' OR 1=1 --"
    tokens = tokenize_sql(query)
    rejoined = " ".join(tokens)

    m_raw = extract_marker_features([query])[0]
    m_rejoined = extract_marker_features([rejoined])[0]

    assert m_raw.sum() > m_rejoined.sum()
