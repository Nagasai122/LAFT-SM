"""Unit tests for the three-way escalation gate (laftsm.gate.escalation).

Exercises the decision logic directly with fake wrapper/mahal/codebert
stand-ins -- no real checkpoints or embeddings needed, since the logic under
test is "given these signals, what decision comes out," not the model
internals (those are already covered by test_marker_features.py and
test_model_wrapper_markers.py).
"""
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
    """Returns a fixed score per row, controllable per test."""
    def __init__(self, scores):
        self._scores = np.asarray(scores, dtype=np.float64)

    def score(self, features):
        return self._scores[: features.shape[0]]


class _FakeCodeBERT:
    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=np.float32)
        self.calls = []

    def predict_proba(self, queries):
        self.calls.append(list(queries))
        return self._probs


def _make_gate(probs, mahal_scores, ood_threshold=-10.0, codebert=None,
               uncertain_lo=0.3, uncertain_hi=0.7, marker_k=2):
    gate = ZeroDayGate(_FakeWrapper(probs), codebert_wrapper=codebert,
                        uncertain_lo=uncertain_lo, uncertain_hi=uncertain_hi,
                        marker_k=marker_k)
    gate.mahal = _FakeMahal(mahal_scores)
    gate.ood_threshold = ood_threshold
    return gate


def _dummy_inputs(n):
    X = np.zeros((n, 5, 100), dtype=np.float32)
    M = np.ones((n, 5), dtype=bool)
    return X, M


def test_confident_benign_no_escalation():
    gate = _make_gate(probs=[0.02], mahal_scores=[0.0])
    X, M = _dummy_inputs(1)
    markers = np.zeros((1, 8), dtype=np.float32)
    out = gate.decide_batch(["select * from users"], X, M, markers)[0]
    assert not out.escalated
    assert out.decision == "benign"


def test_confident_malicious_no_escalation():
    gate = _make_gate(probs=[0.98], mahal_scores=[0.0])
    X, M = _dummy_inputs(1)
    markers = np.zeros((1, 8), dtype=np.float32)
    out = gate.decide_batch(["' OR 1=1 --"], X, M, markers)[0]
    assert not out.escalated
    assert out.decision == "malicious"


def test_uncertain_band_escalates_and_codebert_overrides():
    codebert = _FakeCodeBERT(probs=[0.9])
    gate = _make_gate(probs=[0.5], mahal_scores=[0.0], codebert=codebert)
    X, M = _dummy_inputs(1)
    markers = np.zeros((1, 8), dtype=np.float32)
    out = gate.decide_batch(["ambiguous query"], X, M, markers)[0]
    assert out.escalated
    assert out.is_uncertain
    assert out.escalate_reason == "uncertain_band"
    assert abs(out.codebert_prob - 0.9) < 1e-5
    assert out.decision == "malicious"  # codebert's verdict, not the fast prob's


def test_marker_contradiction_escalates_when_fast_says_benign():
    codebert = _FakeCodeBERT(probs=[0.8])
    gate = _make_gate(probs=[0.1], mahal_scores=[0.0], codebert=codebert, marker_k=2)
    X, M = _dummy_inputs(1)
    markers = np.array([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.float32)  # 2 markers fire
    out = gate.decide_batch(["char(111)||char(77)"], X, M, markers)[0]
    assert out.escalated
    assert out.is_marker_escalate
    assert out.marker_count == 2


def test_marker_contradiction_does_not_fire_below_threshold():
    gate = _make_gate(probs=[0.1], mahal_scores=[0.0], marker_k=2)
    X, M = _dummy_inputs(1)
    markers = np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)  # only 1 marker
    out = gate.decide_batch(["mostly benign"], X, M, markers)[0]
    assert not out.escalated


def test_marker_contradiction_does_not_fire_when_fast_says_malicious():
    # markers firing alongside an already-malicious verdict is not a
    # contradiction -- the fast path already agrees, no need to escalate
    # on this signal alone (uncertain_band/ood could still fire independently)
    gate = _make_gate(probs=[0.9], mahal_scores=[0.0], marker_k=2)
    X, M = _dummy_inputs(1)
    markers = np.array([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.float32)
    out = gate.decide_batch(["' OR 1=1 --"], X, M, markers)[0]
    assert not out.is_marker_escalate
    assert not out.escalated


def test_ood_distance_escalates():
    codebert = _FakeCodeBERT(probs=[0.05])
    gate = _make_gate(probs=[0.05], mahal_scores=[-100.0], ood_threshold=-10.0, codebert=codebert)
    X, M = _dummy_inputs(1)
    markers = np.zeros((1, 8), dtype=np.float32)
    out = gate.decide_batch(["structurally unusual but low-prob query"], X, M, markers)[0]
    assert out.escalated
    assert out.is_ood
    assert out.escalate_reason == "ood_distance"


def test_ood_does_not_escalate_a_confident_malicious_verdict():
    # OOD-distance must not second-guess an already-correct, confident block --
    # escalating it can only make the outcome worse since CodeBERT has no
    # special immunity to genuinely novel techniques
    codebert = _FakeCodeBERT(probs=[0.05])  # would wrongly overturn if consulted
    gate = _make_gate(probs=[0.99], mahal_scores=[-100.0], ood_threshold=-10.0, codebert=codebert)
    X, M = _dummy_inputs(1)
    markers = np.zeros((1, 8), dtype=np.float32)
    out = gate.decide_batch(["confident and correct malicious verdict"], X, M, markers)[0]
    assert not out.escalated
    assert out.is_ood  # raw novelty signal still recorded as a diagnostic
    assert out.decision == "malicious"  # fast path's correct verdict stands, untouched
    assert codebert.calls == []


def test_escalated_without_codebert_falls_back_to_fast_prob():
    # no tiebreaker available -- decision must still be well-defined, not crash
    gate = _make_gate(probs=[0.5], mahal_scores=[0.0], codebert=None)
    X, M = _dummy_inputs(1)
    markers = np.zeros((1, 8), dtype=np.float32)
    out = gate.decide_batch(["ambiguous"], X, M, markers)[0]
    assert out.escalated
    assert out.codebert_prob is None
    assert out.decision == "malicious"  # falls back to fast_prob's own >=0.5 rule


def test_batch_only_escalated_rows_call_codebert():
    codebert = _FakeCodeBERT(probs=[0.9])
    gate = _make_gate(probs=[0.02, 0.5], mahal_scores=[0.0, 0.0], codebert=codebert)
    X, M = _dummy_inputs(2)
    markers = np.zeros((2, 8), dtype=np.float32)
    out = gate.decide_batch(["clearly benign", "ambiguous"], X, M, markers)
    assert not out[0].escalated
    assert out[1].escalated
    assert codebert.calls == [["ambiguous"]]  # only the escalated query was sent


def test_ood_escalate_field_matches_is_ood_and_benign_leaning():
    # ood_escalate must record the ACTUAL benign-only-restricted trigger,
    # not just the raw novelty flag is_ood -- a confident malicious verdict
    # can be OOD without ood_escalate being true (see
    # test_ood_does_not_escalate_a_confident_malicious_verdict above).
    gate = _make_gate(probs=[0.99], mahal_scores=[-100.0], ood_threshold=-10.0)
    X, M = _dummy_inputs(1)
    markers = np.zeros((1, 8), dtype=np.float32)
    out = gate.decide_batch(["confident malicious, but OOD"], X, M, markers)[0]
    assert out.is_ood
    assert not out.ood_escalate


def test_fit_stores_val_scores_for_downstream_coverage_sweeps():
    rng = np.random.default_rng(0)
    n_train, n_val = 40, 20
    X_train = rng.normal(size=(n_train, 5, 100)).astype(np.float32)
    M_train = np.ones((n_train, 5), dtype=bool)
    markers_train = rng.integers(0, 2, size=(n_train, 8)).astype(np.float32)
    y_train = rng.integers(0, 2, size=n_train)

    X_val = rng.normal(size=(n_val, 5, 100)).astype(np.float32)
    M_val = np.ones((n_val, 5), dtype=bool)
    markers_val = rng.integers(0, 2, size=(n_val, 8)).astype(np.float32)

    gate = ZeroDayGate(_FakeWrapper(np.zeros(n_train)))
    gate.fit(X_train, M_train, markers_train, y_train, X_val, M_val, markers_val,
             ood_coverage=0.95)

    assert gate.val_scores_ is not None
    assert len(gate.val_scores_) == n_val
    assert np.isclose(gate.ood_threshold, np.percentile(gate.val_scores_, 5.0))

    # Re-thresholding at a different coverage from the SAME cached scores
    # must reproduce what a fresh fit() at that coverage would compute --
    # this is the exact operation the OOD-coverage sensitivity sweep relies on.
    alt_threshold = np.percentile(gate.val_scores_, (1.0 - 0.99) * 100)
    gate_alt = ZeroDayGate(_FakeWrapper(np.zeros(n_train)))
    gate_alt.fit(X_train, M_train, markers_train, y_train, X_val, M_val, markers_val,
                 ood_coverage=0.99)
    assert np.isclose(alt_threshold, gate_alt.ood_threshold)
