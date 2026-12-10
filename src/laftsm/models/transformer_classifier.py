"""
Stage 8 — Transformer baselines for the cost-robustness comparison.

Supports CodeBERT, MiniLM, DistilBERT (and any HuggingFace AutoModel).
Fine-tunes with AUC-based early stopping, WeightedRandomSampler, and
pos_weight to handle the 1:44 class imbalance in the SQLi dataset.

Checkpoint format: {model_state, model_id, best_val_auc, epoch}
— self-contained; no model_id required at reload time.

Requires: pip install transformers
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from laftsm.data.download import pretrained_revision

try:
    from transformers import AutoModel, AutoTokenizer
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False
    AutoModel = None       # type: ignore[assignment]
    AutoTokenizer = None   # type: ignore[assignment]

TRANSFORMER_MAX_LEN = 128

_SUPPORTED_MODELS: dict[str, str] = {
    "codebert":   "microsoft/codebert-base",
    "minilm":     "sentence-transformers/all-MiniLM-L6-v2",
    "distilbert": "distilbert-base-uncased",
}


def resolve_model_name(alias_or_id: str) -> str:
    """Map short alias to HuggingFace model ID; pass full IDs through unchanged."""
    return _SUPPORTED_MODELS.get(alias_or_id.lower(), alias_or_id)


# ── Dataset ────────────────────────────────────────────────────────────────────

class _SQLiTextDataset(Dataset):
    """Pre-tokenises the full query list at construction time (batch tokenization).

    Storing tensors avoids per-item Python overhead in the DataLoader loop.
    """

    def __init__(
        self,
        queries: list[str],
        labels:  np.ndarray,
        tokenizer,
        max_len: int,
    ) -> None:
        self.encodings = tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.from_numpy(labels.astype(np.float32))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {k: v[idx] for k, v in self.encodings.items()}, self.labels[idx]


# ── Model ──────────────────────────────────────────────────────────────────────

class TransformerSQLiClassifier(nn.Module):
    """HuggingFace encoder + Dropout + linear binary head on the [CLS] token.

    Returns raw logits (no sigmoid); caller applies BCEWithLogitsLoss.
    Works with any AutoModel-compatible checkpoint (BERT, RoBERTa, DistilBERT).
    """

    def __init__(self, model_id: str, dropout: float = 0.1) -> None:
        if not _HF_AVAILABLE:
            raise ImportError("pip install transformers")
        super().__init__()
        self.model_id = model_id
        self.encoder  = AutoModel.from_pretrained(model_id, revision=pretrained_revision(model_id))
        self.dropout  = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, **kwargs) -> torch.Tensor:
        kwargs.pop("labels", None)
        out = self.encoder(**kwargs)
        cls = out.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls)).squeeze(-1)

    def save_checkpoint(self, path: Path, metadata: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict = {"model_state": self.state_dict(), "model_id": self.model_id}
        if metadata:
            payload.update(metadata)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str = "cpu",
    ) -> "TransformerSQLiClassifier":
        ckpt  = torch.load(path, map_location=device, weights_only=True)
        model = cls(ckpt["model_id"])
        model.load_state_dict(ckpt["model_state"])
        return model.to(device)


# ── Inference wrapper ──────────────────────────────────────────────────────────

class TransformerWrapper:
    """Inference wrapper: string(s) in, probability array out.

    Provides the same predict_proba / predict_single interface used by
    the latency benchmark, accepting raw query strings.
    """

    def __init__(
        self,
        model:      TransformerSQLiClassifier,
        tokenizer,
        device:     str = "cpu",
        max_len:    int = TRANSFORMER_MAX_LEN,
        model_name: str = "",
    ) -> None:
        self.model      = model.to(device)
        self.tokenizer  = tokenizer
        self.device     = torch.device(device)
        self.max_len    = max_len
        self.model_name = model_name or getattr(model, "model_id", "")

    def predict_proba(
        self,
        queries:    list[str] | str,
        batch_size: int = 64,
    ) -> np.ndarray:
        """Return float32 probability array of shape (N,)."""
        if isinstance(queries, str):
            queries = [queries]
        self.model.eval()
        probs_out: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(queries), batch_size):
                batch = queries[i : i + batch_size]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                )
                enc    = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc)
                probs_out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs_out, axis=0)

    def predict_single(self, query: str) -> float:
        """Single-query inference used by latency benchmarking (batch_size=1)."""
        return float(self.predict_proba([query])[0])


# ── Fine-tuning ────────────────────────────────────────────────────────────────

def fine_tune_transformer(
    model_name:     str,
    train_df,               # DataFrame with 'query', 'label' columns
    val_df,                 # DataFrame with 'query', 'label' columns
    checkpoint_dir: str | Path | None = None,
    device:         str = "cpu",
    lr:             float = 2e-5,
    max_epochs:     int = 5,
    batch_size:     int = 16,
    patience:       int = 3,
    max_len:        int = TRANSFORMER_MAX_LEN,
    seed:           int = 42,
    save_name:      str = "best_transformer.pt",
) -> dict:
    """Fine-tune a transformer for binary SQLi classification.

    Protocol:
    - AdamW lr=2e-5, weight_decay=1e-4; BCEWithLogitsLoss with pos_weight
    - WeightedRandomSampler oversamples minority class in each batch
    - ReduceLROnPlateau (mode=max, factor=0.5, patience=2) on val AUC
    - Gradient clipping max_norm=1.0
    - AUC-based early stopping; checkpoint at best val AUC

    Returns a metadata dict:
        model_id, best_val_auc, best_epoch, save_path, model, tokenizer
    """
    if not _HF_AVAILABLE:
        raise ImportError("pip install transformers")

    if checkpoint_dir is None:
        # Resolved lazily so LAFTSM_OUTPUT_ROOT applies at call time, not import
        # time, and so the default never hard-codes the published output tree.
        from laftsm.config import MODEL_DIR

        checkpoint_dir = MODEL_DIR / "transformer_tmp"

    from laftsm.utils import set_seeds
    set_seeds(seed)

    model_id  = resolve_model_name(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=pretrained_revision(model_id))
    model     = TransformerSQLiClassifier(model_id).to(device)

    train_labels = train_df["label"].values.astype(np.float32)
    val_labels   = val_df["label"].values.astype(np.float32)

    n_pos = int(train_labels.sum())
    n_neg = len(train_labels) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)

    # WeightedRandomSampler: oversample malicious (minority) class
    sample_weights = np.where(train_labels == 1, float(n_neg) / max(n_pos, 1), 1.0)
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights).double(),
        len(train_labels),
        replacement=True,
    )

    train_ds     = _SQLiTextDataset(train_df["query"].tolist(), train_labels, tokenizer, max_len)
    val_ds       = _SQLiTextDataset(val_df["query"].tolist(),   val_labels,   tokenizer, max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size * 2, shuffle=False)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    checkpoint_dir  = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_path = checkpoint_dir / save_name

    best_val_auc = -1.0
    best_epoch   = 0
    no_improve   = 0

    # Training resource tracking
    _on_gpu = device.startswith("cuda") and torch.cuda.is_available()
    if _on_gpu:
        torch.cuda.reset_peak_memory_stats()
    t_train_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_enc, batch_y in train_loader:
            batch_enc = {k: v.to(device) for k, v in batch_enc.items()}
            batch_y   = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(**batch_enc)
            loss   = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_probs_list: list[float] = []
        val_ys_list:    list[float] = []
        with torch.no_grad():
            for batch_enc, batch_y in val_loader:
                batch_enc = {k: v.to(device) for k, v in batch_enc.items()}
                logits    = model(**batch_enc)
                val_probs_list.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_ys_list.extend(batch_y.numpy().tolist())

        from sklearn.metrics import roc_auc_score
        try:
            val_auc = float(roc_auc_score(val_ys_list, val_probs_list))
        except Exception:
            val_auc = 0.0

        scheduler.step(val_auc)
        tag = model_id.split("/")[-1]
        print(
            f"  [{tag}] epoch {epoch:2d}/{max_epochs}"
            f"  loss={total_loss / max(len(train_loader), 1):.4f}"
            f"  val_AUC={val_auc:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch   = epoch
            no_improve   = 0
            model.save_checkpoint(
                save_path,
                metadata={"best_val_auc": best_val_auc, "epoch": epoch},
            )
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"  [{tag}] Early stop at epoch {epoch} (patience={patience})")
            break

    training_time_s = round(time.perf_counter() - t_train_start, 2)
    training_peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
        if _on_gpu else float("nan")
    )

    return {
        "model_id":               model_id,
        "best_val_auc":           best_val_auc,
        "best_epoch":             best_epoch,
        "save_path":              str(save_path),
        "model":                  model,
        "tokenizer":              tokenizer,
        "training_time_s":        training_time_s,
        "training_peak_vram_mb":  training_peak_vram_mb,
    }


def load_transformer(
    checkpoint_path: str | Path,
    device:  str = "cpu",
    max_len: int = TRANSFORMER_MAX_LEN,
) -> TransformerWrapper:
    """Reload a fine-tuned classifier from a self-contained checkpoint.

    The checkpoint must have been saved by TransformerSQLiClassifier.save_checkpoint()
    or fine_tune_transformer() so that model_id is stored inside the file.
    """
    if not _HF_AVAILABLE:
        raise ImportError("pip install transformers")
    ckpt      = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_id  = ckpt["model_id"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=pretrained_revision(model_id))
    model     = TransformerSQLiClassifier(model_id)
    model.load_state_dict(ckpt["model_state"])
    return TransformerWrapper(model, tokenizer, device=device, max_len=max_len)
