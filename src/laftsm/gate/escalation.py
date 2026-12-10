"""Three-way escalation gate for LAFT-SM Config C: allow / block / escalate,
instead of a single 0.5 probability cutoff.

Motivation: a binary threshold forces a choice between missing zero-day
attacks (raising the cutoff) and blocking genuine users (lowering it). This
gate adds a third path for the narrow band of genuinely ambiguous traffic --
routed to CodeBERT (far stronger zero-day generalisation per V3, at ~44x the
latency cost) for a final call -- so the fast path's cost/latency profile is
kept for the vast majority of unambiguous traffic, and neither failure mode
is paid for by the other.

A query is escalated when the fast Config C decision is contradicted or
undermined by one of three independent, cheap signals:
  1. Uncertain band    -- fast probability falls in [uncertain_lo, uncertain_hi]
  2. OOD distance       -- pooled+marker representation is far from BOTH known
                            classes (Mahalanobis, "doesn't look like anything
                            we've trained on" -- same mechanism as the CSIC
                            domain-shift gate in ood_detector.py, refit on
                            Config C's marker-fused representation)
  3. Marker contradiction -- fast probability says benign but 2+ structural
                            markers fire (comment/quote-break/tautology/...) --
                            catches Obfuscated-style zero-day attacks the
                            fused classifier under-scores but whose raw
                            structural evidence is still partly present
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from laftsm.gate.ood import MahalanobisEstimator
from laftsm.models.attention_pool import numpy_to_tensors
from laftsm.models.marker_features import extract_marker_features


@dataclass
class GateDecision:
    query: str
    fast_prob: float
    marker_count: int
    mahal_score: float
    is_uncertain: bool
    is_ood: bool
    ood_escalate: bool
    is_marker_escalate: bool
    escalated: bool
    escalate_reason: str | None
    codebert_prob: float | None
    decision: str  # "malicious" | "benign"


class ZeroDayGate:
    """Wraps a marker-fused Config C ModelWrapper plus an optional CodeBERT
    TransformerWrapper as the escalation-tier tiebreaker."""

    def __init__(self, wrapper, codebert_wrapper=None, device: str = "cpu",
                 uncertain_lo: float = 0.3, uncertain_hi: float = 0.7,
                 marker_k: int = 2, ood_restrict_benign: bool = True):
        self.wrapper = wrapper
        self.codebert = codebert_wrapper
        self.device = device
        self.uncertain_lo = uncertain_lo
        self.uncertain_hi = uncertain_hi
        self.marker_k = marker_k
        # True (default, published behaviour): an OOD distance only escalates a
        # fast-path BENIGN verdict. False: OOD escalates either verdict. The
        # restriction exists because escalating a confident malicious call can
        # only lose -- CodeBERT overturned several correct high-confidence
        # blocks on out-of-taxonomy techniques it was never fine-tuned on. The
        # unrestricted variant is a measurable alternative, not dead code, so
        # it is a constructor flag rather than an edit to the decision rule.
        self.ood_restrict_benign = bool(ood_restrict_benign)
        self.mahal: MahalanobisEstimator | None = None
        self.ood_threshold: float | None = None
        # Cached validation Mahalanobis scores from the most recent fit(),
        # stashed so a downstream OOD-coverage sensitivity sweep can
        # re-threshold via np.percentile() without re-fitting the estimator
        # or re-embedding the validation split.
        self.val_scores_: np.ndarray | None = None

    def _fused_features(self, X: np.ndarray, M: np.ndarray, markers: np.ndarray) -> np.ndarray:
        """Pooled 100-d attention representation concatenated with the 8-d
        marker vector -- the same space the MLP head classifies on, used
        here as the Mahalanobis feature space instead."""
        x_t, m_t = numpy_to_tensors(X, M, device=self.device)
        self.wrapper.pooler.eval()
        with torch.no_grad():
            z, _ = self.wrapper.pooler(x_t, m_t)
        return np.concatenate([z.cpu().numpy(), markers], axis=1)

    def fit(self, X_train: np.ndarray, M_train: np.ndarray, markers_train: np.ndarray,
            y_train: np.ndarray, X_val: np.ndarray, M_val: np.ndarray,
            markers_val: np.ndarray, ood_coverage: float = 0.95) -> "ZeroDayGate":
        """Fit the Mahalanobis novelty detector on training representations
        and calibrate its rejection threshold on held-out validation data
        (percentile-based, mirroring ood_detector.py's CSIC gate)."""
        feat_train = self._fused_features(X_train, M_train, markers_train)
        self.mahal = MahalanobisEstimator(reg=1e-4).fit(feat_train, y_train)

        feat_val = self._fused_features(X_val, M_val, markers_val)
        val_scores = self.mahal.score(feat_val)
        self.val_scores_ = val_scores
        pct = (1.0 - ood_coverage) * 100
        self.ood_threshold = float(np.percentile(val_scores, pct))
        return self

    def decide_batch(self, queries: list[str], X: np.ndarray, M: np.ndarray,
                      markers: np.ndarray | None = None) -> list[GateDecision]:
        assert self.mahal is not None, "Call fit() before decide_batch()"
        if markers is None:
            markers = extract_marker_features(queries)

        fast_probs = self.wrapper.predict_proba(X, M, markers_np=markers)
        mahal_scores = self.mahal.score(self._fused_features(X, M, markers))

        results: list[GateDecision] = []
        escalate_idx: list[int] = []
        for i, q in enumerate(queries):
            p = float(fast_probs[i])
            mk_count = int(markers[i].sum())
            is_uncertain = self.uncertain_lo <= p <= self.uncertain_hi
            is_ood = bool(mahal_scores[i] < self.ood_threshold)
            is_marker_escalate = (p < 0.5) and (mk_count >= self.marker_k)
            # OOD-distance only escalates a fast-path BENIGN verdict (a
            # potential missed attack, worth CodeBERT's second opinion).
            # Escalating an already-confident MALICIOUS verdict can only
            # make the outcome worse -- CodeBERT shares no special immunity
            # to genuinely novel techniques (data/novel_zero_day_eval.py
            # found it overturning several correct, high-confidence blocks
            # on out-of-band and stored-payload techniques it was never
            # fine-tuned on either) -- so there is no upside to asking it to
            # reconsider a call the fast path already got right.
            ood_escalate = is_ood and (p < 0.5 or not self.ood_restrict_benign)
            escalate = is_uncertain or ood_escalate or is_marker_escalate

            reason = None
            if escalate:
                reasons = []
                if is_uncertain:
                    reasons.append("uncertain_band")
                if ood_escalate:
                    reasons.append("ood_distance")
                if is_marker_escalate:
                    reasons.append("marker_contradiction")
                reason = "+".join(reasons)

            results.append(GateDecision(
                query=q, fast_prob=p, marker_count=mk_count,
                mahal_score=float(mahal_scores[i]),
                is_uncertain=is_uncertain, is_ood=is_ood,
                ood_escalate=ood_escalate,
                is_marker_escalate=is_marker_escalate,
                escalated=escalate, escalate_reason=reason, codebert_prob=None,
                decision="malicious" if p >= 0.5 else "benign",
            ))
            if escalate:
                escalate_idx.append(i)

        if escalate_idx and self.codebert is not None:
            esc_queries = [queries[i] for i in escalate_idx]
            cb_probs = self.codebert.predict_proba(esc_queries)
            for j, i in enumerate(escalate_idx):
                cb_p = float(cb_probs[j])
                results[i].codebert_prob = cb_p
                results[i].decision = "malicious" if cb_p >= 0.5 else "benign"

        return results
