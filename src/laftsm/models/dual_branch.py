"""
ResidualContextModel: V2 dual-branch architecture.

Forward pass:
  z_A       = pooler(payload_tokens, mask)         # frozen Branch A, 100-d
  logit_v1  = v1_mlp(z_A)                          # frozen V1 head, scalar
  h_B       = context_enc(ctx)                      # trainable Branch B, 64-d
  delta     = alpha * tanh(correction([z_A | h_B])) # trainable, bounded scalar
  logit_out = logit_v1 + context_available * delta  # residual gate

When context_available=0: logit_out == logit_v1 exactly (mathematical identity).

Loading Branch A from a checkpoint:
  model = ResidualContextModel.from_checkpoint(path, device)
  # Branch A is frozen automatically by from_checkpoint().

from_checkpoint() accepts a pooling-only checkpoint and a marker-fused checkpoint, detected from the checkpoint's
saved USE_MARKERS setting as in trainer.load_checkpoint(). A marker-fused Branch A sets model.uses_markers=True, and
forward() and predict_proba() then require a `markers` argument.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.mlp_classifier import MLPClassifier
from laftsm.models.context_encoder import ContextEncoder
from laftsm.models.correction_mlp import CORRECTION_INPUT_DIM, CorrectionMLP
from laftsm.models.marker_features import MARKER_DIM
from laftsm.config import FASTTEXT_DIM, MLP_HIDDEN_1, MLP_HIDDEN_2
from laftsm.data.csic import CONTEXT_AVAILABLE_INDEX


class ResidualContextModel(nn.Module):
    """
    Parameters
    ----------
    pooler          : AttentionPooling — Branch A encoder (frozen)
    v1_mlp          : MLPClassifier   — Branch A head (frozen)
    context_enc     : ContextEncoder  — Branch B encoder (trainable)
    correction      : CorrectionMLP   — correction head (trainable)
    context_dropout : float           — probability of zeroing h_B during training
                                        (robustifies against brittle context shortcuts)
    """

    def __init__(
        self,
        pooler: AttentionPooling,
        v1_mlp: MLPClassifier,
        context_enc: ContextEncoder,
        correction: CorrectionMLP,
        context_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pooler       = pooler
        self.v1_mlp       = v1_mlp
        self.context_enc  = context_enc
        self.correction   = correction
        self.ctx_dropout  = context_dropout
        # Set correctly by from_checkpoint() when Branch A is marker-fused
        # (Config C); direct construction defaults to False (Config B,
        # today's only in-use path), matching every existing call site's
        # behaviour byte-for-byte.
        self.uses_markers = False

        # Freeze Branch A immediately and permanently
        self._freeze_branch_a()

    # ── Branch A freeze helpers ────────────────────────────────────────────────

    def _freeze_branch_a(self) -> None:
        for p in self.pooler.parameters():
            p.requires_grad = False
        for p in self.v1_mlp.parameters():
            p.requires_grad = False

    def assert_branch_a_unchanged(self) -> None:
        """Raise AssertionError if any Branch A parameter has requires_grad=True."""
        for name, p in self.pooler.named_parameters():
            assert not p.requires_grad, f"Branch A pooler param {name} was unfrozen"
        for name, p in self.v1_mlp.named_parameters():
            assert not p.requires_grad, f"Branch A v1_mlp param {name} was unfrozen"

    def unfreeze_attention_only(self, lr_scale: float = 0.1) -> list[dict]:
        """
        Unfreeze only the AttentionPooling weights (100 params) for Phase 3
        fine-tuning. Returns parameter groups ready for Adam.

        Note: after calling this, assert_branch_a_unchanged() will fail because
        pooler parameters now have requires_grad=True. Only use for Config E ablation.
        """
        for p in self.pooler.parameters():
            p.requires_grad = True
        # Re-freeze the V1 MLP head — only attention unfreezes
        for p in self.v1_mlp.parameters():
            p.requires_grad = False
        return [
            {"params": self.pooler.parameters(),      "lr_scale": lr_scale},
            {"params": self.context_enc.parameters(), "lr_scale": 1.0},
            {"params": self.correction.parameters(),  "lr_scale": 1.0},
        ]

    # ── Forward pass ───────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,        # (B, T, D) token embeddings
        mask: torch.Tensor,     # (B, T) long mask
        ctx: torch.Tensor,      # (B, 20) context features
        markers: torch.Tensor | None = None,   # (B, 8) markers (six structural, two lexical), marker cells only
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        logit_out : (B,)  final logit  = logit_v1 + gate * delta
        logit_v1  : (B,)  frozen V1 logit (for monitoring / residual baseline)
        delta     : (B,)  bounded correction  (for delta magnitude monitoring)

        markers: required (non-None) iff self.uses_markers (i.e. Branch A was
        loaded from a marker-fused Config C checkpoint via from_checkpoint());
        omitting it is a no-op for a Config B model -- see
        tests/unit/test_dual_branch_markers.py for the byte-identical-when-
        omitted guarantee this relies on.
        """
        # Branch A — always eval mode, no gradient
        self.pooler.eval()
        self.v1_mlp.eval()
        with torch.no_grad():
            z_A, _ = self.pooler(x, mask)    # (B, 100)
            z_A_in = torch.cat([z_A, markers], dim=-1) if markers is not None else z_A
            logit_v1 = self.v1_mlp(z_A_in)   # (B,)

        context_available = ctx[:, CONTEXT_AVAILABLE_INDEX]   # (B,) — binary gate

        # Context dropout: randomly zero h_B during training to prevent
        # the correction head from learning brittle context shortcuts
        h_B = self.context_enc(ctx)              # (B, 64)
        if self.training and self.ctx_dropout > 0.0:
            drop_mask = (torch.rand(h_B.shape[0], device=h_B.device) > self.ctx_dropout)
            h_B = h_B * drop_mask.unsqueeze(1).float()

        # Correction -- (B, 164) for Config B, (B, 172) for marker-fused Config C
        fusion    = torch.cat([z_A_in.detach(), h_B], dim=-1)
        delta     = self.correction(fusion)                  # (B,) bounded

        # Residual gate — when context_available=0, delta is zeroed exactly
        logit_out = logit_v1 + context_available * delta     # (B,)

        return logit_out, logit_v1, delta

    # ── Numpy-friendly inference ───────────────────────────────────────────────

    @torch.no_grad()
    def predict_proba(
        self,
        X_np: np.ndarray,       # (N, T, D) float32
        mask_np: np.ndarray,    # (N, T) bool
        ctx_np: np.ndarray,     # (N, 20) float32
        markers_np: np.ndarray | None = None,   # (N, 8), Config C only
        batch_size: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns
        -------
        probs     : (N,) sigmoid(logit_out)
        probs_v1  : (N,) sigmoid(logit_v1)
        delta_np  : (N,) raw delta values (for diagnostics)
        """
        from laftsm.models.attention_pool import numpy_to_tensors

        self.eval()
        probs_out, probs_v1_out, delta_out = [], [], []
        device = next(self.context_enc.parameters()).device
        N = X_np.shape[0]

        for start in range(0, N, batch_size):
            end   = min(N, start + batch_size)
            x_t, m_t = numpy_to_tensors(X_np[start:end], mask_np[start:end], device)
            ctx_t = torch.from_numpy(ctx_np[start:end]).float().to(device)
            mk_t = (torch.from_numpy(markers_np[start:end]).float().to(device)
                    if markers_np is not None else None)

            logit_out, logit_v1, delta = self(x_t, m_t, ctx_t, markers=mk_t)
            probs_out.append(torch.sigmoid(logit_out).cpu().numpy())
            probs_v1_out.append(torch.sigmoid(logit_v1).cpu().numpy())
            delta_out.append(delta.cpu().numpy())

        return (
            np.concatenate(probs_out),
            np.concatenate(probs_v1_out),
            np.concatenate(delta_out),
        )

    # ── Checkpoint I/O ─────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        v1_checkpoint: str | Path,
        device: str | torch.device = "cpu",
        context_dropout: float = 0.15,
    ) -> "ResidualContextModel":
        """
        Construct model by loading Branch A from a V1 checkpoint.
        Branch A is frozen automatically.

        Parameters
        ----------
        v1_checkpoint : path to a checkpoint saved by trainer.py
                        (keys: pooler_state, mlp_state, config)

        Branch A's shape (marker-fused Config C vs plain Config B) is read
        from the checkpoint's own saved config dict via USE_MARKERS -- the
        same defaulting discipline as trainer.py::load_checkpoint(), so a
        checkpoint saved before markers existed reconstructs identically to
        before this parameter was added. When USE_MARKERS is true, the
        resulting model.uses_markers=True and forward()/predict_proba()
        require a `markers` argument; the CorrectionMLP's input width is
        widened by MARKER_DIM to match.
        """
        ck = torch.load(v1_checkpoint, map_location="cpu", weights_only=True)
        cfg = ck.get("config", {})
        uses_markers = bool(cfg.get("USE_MARKERS", False))

        pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
        pooler.load_state_dict(ck["pooler_state"])

        mlp_input_dim = FASTTEXT_DIM + MARKER_DIM if uses_markers else FASTTEXT_DIM
        mlp = MLPClassifier(
            input_dim=mlp_input_dim,
            hidden1=int(cfg.get("MLP_HIDDEN_1", MLP_HIDDEN_1)),
            hidden2=int(cfg.get("MLP_HIDDEN_2", MLP_HIDDEN_2)),
            dropout=float(cfg.get("MLP_DROPOUT", 0.3)),
        )
        mlp.load_state_dict(ck["mlp_state"])

        context_enc = ContextEncoder()
        correction_input_dim = CORRECTION_INPUT_DIM + (MARKER_DIM if uses_markers else 0)
        correction = CorrectionMLP(input_dim=correction_input_dim)

        model = cls(
            pooler=pooler,
            v1_mlp=mlp,
            context_enc=context_enc,
            correction=correction,
            context_dropout=context_dropout,
        )
        model.uses_markers = uses_markers
        return model.to(device)

    def save_v2_checkpoint(self, path: str | Path, extra: Optional[dict] = None) -> None:
        """Save only the trainable Branch B + correction weights."""
        state = {
            "context_enc_state": self.context_enc.state_dict(),
            "correction_state":  self.correction.state_dict(),
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    def load_v2_checkpoint(self, path: str | Path) -> None:
        """Load Branch B + correction weights."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.context_enc.load_state_dict(state["context_enc_state"])
        self.correction.load_state_dict(state["correction_state"])
