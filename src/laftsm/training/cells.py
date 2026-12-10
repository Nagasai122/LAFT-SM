"""Cell registry: the model variants ("cells") of the experiments and their training configuration.

A base cell states pooling, marker fusion, the two training augmentations and Mixup explicitly (configs: cells);
none of these follows from another. A derived cell is a base cell with a marker mask: the rule-disjoint cells
(mask chosen per fold) and the leave-one-marker-out and five-marker cells of the marker ablation.
"""
from __future__ import annotations

from laftsm.config import SETTINGS, build_train_config

BASE: dict[str, dict] = SETTINGS["cells"]
CORE_SEEDS: list[int] = list(SETTINGS["seeds"]["core"])
EXTRA_SEEDS: list[int] = list(SETTINGS["seeds"]["extra"])
MARKERS: list[str] = list(SETTINGS["markers"]["all"])
M5: list[str] = list(SETTINGS["markers"]["m5"])
PRIMARY: list[str] = list(SETTINGS["cell_sets"]["primary"])
FACTORIAL: list[str] = list(SETTINGS["cell_sets"]["factorial"])
NESTED_CANDIDATES: list[str] = list(SETTINGS["cell_sets"]["nested_selection_candidates"])
MIXUP: list[str] = [c for c in FACTORIAL if BASE[c]["mixup"] is not None and not c.endswith("_aug")]

# derived cell -> (base cell, retained markers; None = set per fold by the caller)
DERIVED: dict[str, tuple[str, list[str] | None]] = {
    "attn_m_ruledisjoint": ("attn_m", None),
    "attn_m_ruledisjoint_aug": ("attn_m_aug", None),
}
for _k in MARKERS:
    DERIVED[f"attn_m_aug_loo_{_k}"] = ("attn_m_aug", [m for m in MARKERS if m != _k])
DERIVED["attn_m5_aug"] = ("attn_m_aug", M5)
MARKER_ABLATION: list[str] = [f"attn_m_aug_loo_{_k}" for _k in MARKERS] + ["attn_m5_aug"]


def definition(cell: str) -> dict:
    """The explicit definition of a base or derived cell."""
    base = DERIVED[cell][0] if cell in DERIVED else cell
    b = BASE[base]
    mix = b["mixup"]
    return {"cell_id": cell, "base": base, "pool_type": b["pooling"], "use_markers": b["markers"],
            "aug_obfuscation": b["aug_obfuscation"], "aug_prefix": b["aug_prefix"],
            "mixup": None if mix is None else {"pairing": mix[0], "detach": mix[1]}}


def build_config(cell: str, seed: int, device: str, marker_feature_mask=None, model_subdir: str | None = None,
                 **overrides) -> dict:
    """The trainer configuration of `cell` (laftsm.config.build_train_config), checked against the definition.

    `overrides` are build_train_config keywords that a capacity variant changes (mlp_dropout, mlp_hidden1,
    mlp_hidden2); every other setting comes from the cell definition and the scientific configuration.
    """
    d = definition(cell)
    kw = dict(pool_type=d["pool_type"], use_mixup=d["mixup"] is not None,
              model_subdir=model_subdir or f"v3_{cell}", device=device, seed=seed, use_markers=d["use_markers"],
              aug_obfuscation=d["aug_obfuscation"], aug_prefix=d["aug_prefix"], marker_feature_mask=marker_feature_mask,
              **overrides)
    if d["mixup"]:
        kw.update(mixup_pairing=d["mixup"]["pairing"], mixup_detach=d["mixup"]["detach"])
    cfg = build_train_config(**kw)
    assert cfg["USE_MARKERS"] == d["use_markers"] and cfg["AUG_OBFUSCATION"] == d["aug_obfuscation"] \
        and cfg["AUG_PREFIX"] == d["aug_prefix"] and cfg["SEED"] == seed and cfg["POOL_TYPE"] == d["pool_type"]
    assert (cfg["MIXUP_RATIO"] > 0) == (d["mixup"] is not None)
    return cfg
