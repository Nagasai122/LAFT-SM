"""Settings of the continual-learning experiment (laftsm.experiments.continual)."""
from __future__ import annotations

WINDOW_BENIGN        = 200   # benign events per window
WINDOW_ATTACK        = 100   # known-family attack events per window
NEW_FAMILY           = "Union-Based"

# ── Adaptation loop ───────────────────────────────────────────────────────────
CONTINUAL_EPOCHS     = 5     # fine-tuning epochs per update step
CONTINUAL_LR         = 1e-4  # 10× smaller than initial training LR
CONTINUAL_BATCH      = 64
CONTINUAL_GRAD_CLIP  = 1.0
ADAPT_LEVEL          = "head"   # "head" | "head_attn"
MIXUP_ALPHA          = 0.2

# ── Replay buffer ─────────────────────────────────────────────────────────────
BUFFER_CAPACITY      = 2000
BUFFER_BENIGN_FRAC   = 0.50
BUFFER_STRATEGY      = "family_balanced"   # "reservoir" | "family_balanced"

# ── OOD / drift trigger ───────────────────────────────────────────────────────
OOD_RATE_THRESHOLD   = 0.15   # rolling OOD rate: trigger if > 15 %
ABST_RATE_THRESHOLD  = 0.20   # rolling abstention rate: trigger if > 20 %


