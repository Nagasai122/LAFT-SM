"""The OOD trigger of the escalation gate.

`ZeroDayGate` escalates an out-of-distribution query only when the fast-path verdict is benign (`p < 0.5`), unless
`ood_restrict_benign=False`. These tests pin the default, both settings and their independence from the other two
triggers.
"""
from __future__ import annotations

import numpy as np
import torch

from laftsm.gate.escalation import ZeroDayGate


class _FakePooler(torch.nn.Module):
    def forward(self, x, m):
        return torch.zeros(x.shape[0], 100), None


class _FakeWrapper:
    def __init__(self, probs):
        self.pooler = _FakePooler()
        self._probs = np.asarray(probs, dtype=np.float32)

    def predict_proba(self, X, M, markers_np=None):
        return self._probs


class _FakeMahal:
    def __init__(self, scores):
        self._scores = np.asarray(scores, dtype=np.float64)

    def score(self, features):
        return self._scores[: features.shape[0]]


def _gate(probs, mahal_scores, *, restrict, threshold=-10.0):
    g = ZeroDayGate(_FakeWrapper(probs), codebert_wrapper=None,
                    uncertain_lo=0.3, uncertain_hi=0.7, marker_k=2,
                    ood_restrict_benign=restrict)
    g.mahal = _FakeMahal(mahal_scores)
    g.ood_threshold = threshold
    return g


def _inputs(n, marker_count=0):
    X = np.zeros((n, 5, 100), dtype=np.float32)
    M = np.ones((n, 5), dtype=bool)
    markers = np.zeros((n, 8), dtype=np.float32)
    if marker_count:
        markers[:, :marker_count] = 1.0
    return X, M, markers


def test_flag_defaults_to_the_published_restriction():
    g = ZeroDayGate(_FakeWrapper([0.9]))
    assert g.ood_restrict_benign is True


def test_restricted_does_not_escalate_a_confident_malicious_verdict():
    """p=0.95 and OOD: the published rule leaves the block alone."""
    probs = [0.95]
    g = _gate(probs, [-999.0], restrict=True)   # score < threshold => OOD
    X, M, markers = _inputs(1)
    d = g.decide_batch(["x"], X, M, markers)[0]
    assert d.is_ood is True
    assert d.ood_escalate is False
    assert d.escalated is False


def test_unrestricted_escalates_the_same_confident_malicious_verdict():
    probs = [0.95]
    g = _gate(probs, [-999.0], restrict=False)
    X, M, markers = _inputs(1)
    d = g.decide_batch(["x"], X, M, markers)[0]
    assert d.is_ood is True
    assert d.ood_escalate is True
    assert d.escalated is True
    assert "ood_distance" in (d.escalate_reason or "")


def test_both_settings_agree_on_a_benign_ood_verdict():
    """The flag must change nothing for the case the restriction permits."""
    probs = [0.05]
    X, M, markers = _inputs(1)
    out = {}
    for restrict in (True, False):
        g = _gate(probs, [-999.0], restrict=restrict)
        d = g.decide_batch(["x"], X, M, markers)[0]
        out[restrict] = (d.is_ood, d.ood_escalate, d.escalated)
    assert out[True] == out[False]
    assert out[True][1] is True


def test_flag_does_not_disturb_the_other_two_triggers():
    """Uncertain band and marker contradiction are unaffected either way."""
    X, M, markers = _inputs(1, marker_count=3)
    for restrict in (True, False):
        g = _gate([0.5], [0.0], restrict=restrict)   # in band, not OOD
        d = g.decide_batch(["x"], X, M, markers)[0]
        assert d.is_uncertain is True
        assert d.is_ood is False
        assert d.escalated is True
