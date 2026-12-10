"""Stage 4 — Latent Mixup Augmentation.

Same-class convex interpolation in the attended 100-d representation space.
Augmentation is training-time only — never applied to validation or test data.

Design contract (per PIPELINE_DESIGN.md):
  - lambda ~ Beta(alpha, alpha), drawn once per batch (not per sample)
  - Only same-class pairs: z_mix = λ*z_i + (1-λ)*z_j, y_i == y_j
  - n_synth = round(MIXUP_RATIO * batch_size)
  - Operates AFTER the attention layer so interpolation is in 100-d space
"""

from __future__ import annotations

import numpy as np
import torch


def mixup_features(
    features,
    labels,
    alpha: float = 0.4,
    ratio: float = 1.0,
    device: str | torch.device = "cpu",
    groups: np.ndarray | None = None,
    pairing: str = "same_class",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return augmented (features, labels) via Mixup.

    Parameters
    ----------
    features : (B, D) numpy array or torch.Tensor of attended representations
    labels   : (B,) numpy array or torch.Tensor, binary 0/1
    alpha    : Beta distribution concentration parameter (MIXUP_ALPHA)
    ratio    : n_synth = round(ratio * B); 1.0 doubles the batch
    device   : target torch device
    groups   : (B,) integer array of group IDs (e.g. attack family codes).
               Only used when pairing="same_class". When provided, pairs are
               drawn from the same group rather than the same binary class.
               This prevents cross-family interpolation during LOAO training,
               where held-out family latent regions must not be populated by
               synthetic samples from other families. Falls back to
               same-class pairing when None.
    pairing  : "same_class" (default) — anchor/partner share a class or group
               (per `groups`); synthetic label is the (necessarily shared)
               hard anchor label. Byte-for-byte identical to the pre-existing
               behaviour.
               "random" — anchor/partner are drawn uniformly at random from
               the whole batch, ignoring class/group entirely. The synthetic
               label is the canonical soft Mixup mix
               `y_synth = lam * y[anchor] + (1 - lam) * y[partner]`, which
               collapses to a hard 0/1 label when anchor and partner happen
               to share a class.

    Returns
    -------
    features_aug : (B + n_synth, D) torch.Tensor
    labels_aug   : (B + n_synth,)   torch.Tensor
    """
    if isinstance(features, np.ndarray):
        x = torch.from_numpy(features).to(dtype=torch.float32, device=device)
    else:
        x = features.to(device=device, dtype=torch.float32)

    if isinstance(labels, np.ndarray):
        y = torch.from_numpy(labels).to(dtype=torch.float32, device=device)
    else:
        y = labels.to(device=device, dtype=torch.float32)

    B = x.shape[0]
    n_synth = int(round(ratio * B))
    if n_synth <= 0:
        return x, y

    if pairing == "random":
        # Uniform random pairing across the whole batch — ignores class/group.
        if B < 2:
            return x, y
        anchor_idx = np.random.choice(B, size=n_synth, replace=True)
        partner_idx = np.empty(n_synth, dtype=np.int64)
        for k in range(n_synth):
            # Reject self-pairing (max 20 tries)
            for _ in range(20):
                p = int(np.random.choice(B))
                if p != anchor_idx[k]:
                    partner_idx[k] = p
                    break
            else:
                other_cands = [c for c in range(B) if c != anchor_idx[k]]
                partner_idx[k] = int(other_cands[0]) if len(other_cands) > 0 else anchor_idx[k]
    else:
        if groups is not None:
            # Within-family pairing: use group IDs (integer-encoded attack families).
            membership = np.asarray(groups, dtype=np.int64)
            group_ids = np.unique(membership)
            class_indices = {int(gid): np.where(membership == gid)[0] for gid in group_ids}
            valid_classes = [int(gid) for gid in group_ids if len(class_indices[int(gid)]) >= 2]
        else:
            membership = (y.detach().cpu().numpy() > 0.5).astype(np.int64)
            class_indices = {
                0: np.where(membership == 0)[0],
                1: np.where(membership == 1)[0],
            }
            valid_classes = [c for c in [0, 1] if len(class_indices.get(c, [])) >= 2]

        if len(valid_classes) == 0:
            return x, y

        # Only sample anchors from valid classes/groups
        candidate_anchors = np.concatenate([class_indices[c] for c in valid_classes])
        anchor_idx = np.random.choice(candidate_anchors, size=n_synth, replace=True)
        anchor_cls = membership[anchor_idx]
        partner_idx = np.empty(n_synth, dtype=np.int64)

        for k in range(n_synth):
            cls = anchor_cls[k]
            cands = class_indices[cls]
            # Reject self-pairing (max 20 tries)
            for _ in range(20):
                p = int(np.random.choice(cands))
                if p != anchor_idx[k]:
                    partner_idx[k] = p
                    break
            else:
                # Fall back to any candidate that isn't the anchor if possible, otherwise first
                other_cands = [c for c in cands if c != anchor_idx[k]]
                partner_idx[k] = int(other_cands[0]) if len(other_cands) > 0 else anchor_idx[k]

    # Sample lambda per-sample (decoupled) and clip to [0.15, 0.85] to prevent near-copies
    if alpha > 0.0:
        lam_np = np.random.beta(alpha, alpha, size=(n_synth, 1)).astype(np.float32)
        lam_np = np.clip(lam_np, 0.15, 0.85)
    else:
        lam_np = np.ones((n_synth, 1), dtype=np.float32)

    lam = torch.from_numpy(lam_np).to(device=device, dtype=torch.float32)

    anc_t = torch.tensor(anchor_idx, device=device)
    par_t = torch.tensor(partner_idx, device=device)

    z_anch = x[anc_t]  # (n_synth, D)
    z_part = x[par_t]  # (n_synth, D)
    z_mix = lam * z_anch + (1.0 - lam) * z_part  # (n_synth, D)
    if pairing == "random":
        # Canonical soft-label Mixup; collapses to a hard label when
        # anchor and partner happen to share a class.
        y_synth = lam.squeeze(1) * y[anc_t] + (1.0 - lam.squeeze(1)) * y[par_t]
    else:
        y_synth = y[anc_t]  # (n_synth,) -- valid only because partner shares anchor's class/group

    x_aug = torch.cat([x, z_mix], dim=0)  # (B + n_synth, D)
    y_aug = torch.cat([y, y_synth], dim=0)  # (B + n_synth,)
    return x_aug, y_aug


# ── Gate criteria (Stage 4 Check 1) ───────────────────────────────────────────

