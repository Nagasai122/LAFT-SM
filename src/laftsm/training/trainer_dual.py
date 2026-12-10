"""
Phase 1 training loop for the dual-branch residual context model.

Trains only Branch B (ContextEncoder) + CorrectionMLP on CSIC data.
Branch A (AttentionPooling and its MLP head) is frozen throughout.

Protocol:
  - BCEWithLogitsLoss with pos_weight for 1:44 class imbalance
  - No Mixup in Phase 1 — context contribution isolated cleanly
  - Context dropout applied inside the model (p=0.15)
  - Early stopping on val AUC-PR (not AUC-ROC — more meaningful at 1:44 imbalance)
  - LR halved on plateau; gradient clipping
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from laftsm.models.dual_branch import ResidualContextModel
from laftsm.utils import set_seeds


def _make_weighted_sampler(y: np.ndarray) -> WeightedRandomSampler:
    """Over-sample the minority class so each batch sees ~50% positives."""
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    weights = np.where(y == 1, n_neg / max(n_pos, 1), 1.0)
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(y),
        replacement=True,
    )


def _make_loader(
    X: np.ndarray,
    mask: np.ndarray,
    ctx: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    markers: np.ndarray | None = None,
    shuffle: bool = True,
    use_sampler: bool = False,
) -> DataLoader:
    tensors = [
        torch.from_numpy(X).float(),
        torch.from_numpy(mask.astype(np.int64)).long(),
        torch.from_numpy(ctx).float(),
    ]
    if markers is not None:
        tensors.append(torch.from_numpy(markers).float())
    tensors.append(torch.from_numpy(y.astype(np.float32)).float())
    # markers=None (default) yields the same 4-tensor (X, mask, ctx, y)
    # dataset as before this parameter existed -- train_dual()'s batch
    # unpacking below branches on the same condition, so the two stay in
    # sync by construction.
    ds = TensorDataset(*tensors)
    sampler = _make_weighted_sampler(y) if use_sampler else None
    # drop_last=True unconditionally would silently yield zero batches (no
    # gradient update, ever) whenever len(ds) < batch_size. Guard the same way update_strategies.py does.
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        drop_last=len(ds) >= batch_size,
    )


def _eval_split(
    model: ResidualContextModel,
    X: np.ndarray,
    mask: np.ndarray,
    ctx: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    markers: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return (AUC-ROC, AUC-PR) on a numpy split."""
    probs, _, _ = model.predict_proba(X, mask, ctx, markers_np=markers)
    auc_roc = float(roc_auc_score(y, probs))
    auc_pr  = float(average_precision_score(y, probs))
    return auc_roc, auc_pr


# ── Main training function ─────────────────────────────────────────────────────

def train_dual(
    model: ResidualContextModel,
    train_data: dict,
    val_data: dict,
    config: dict,
    save_dir: str | Path,
) -> dict:
    """
    Train Branch B + CorrectionMLP on CSIC data.

    Parameters
    ----------
    model       : ResidualContextModel with Branch A already frozen
    train_data  : {'X': (N,T,D), 'mask': (N,T) bool, 'ctx': (N,20), 'y': (N,) int,
                   'markers': optional (N,8) -- present iff model.uses_markers}
    val_data    : same structure
    config      : dict with training hyperparameters (keys as read below)
    save_dir    : directory to save best V2 checkpoint

    Returns
    -------
    dict with: best_val_auc_pr, best_val_auc_roc, train_losses, val_auc_prs,
               val_auc_rocs, best_epoch, elapsed_s
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    seed       = int(config.get("SEED", 42))
    device     = torch.device(config.get("device", "cpu"))
    batch_size = int(config.get("BATCH_SIZE", 128))
    lr         = float(config.get("LR", 3e-4))
    wd         = float(config.get("WEIGHT_DECAY", 1e-4))
    max_epochs = int(config.get("MAX_EPOCHS", 100))
    patience   = int(config.get("PATIENCE", 10))
    lr_patience= int(config.get("LR_PATIENCE", 5))
    grad_clip  = float(config.get("GRAD_CLIP", 1.0))
    pos_weight = float(config.get("POS_WEIGHT", 44.7))   # 16000/358

    set_seeds(seed)
    model = model.to(device)

    # Verify Branch A is frozen
    for name, p in model.named_parameters():
        if ("pooler" in name or "v1_mlp" in name) and p.requires_grad:
            raise RuntimeError(f"Branch A param is trainable: {name}")

    # Trainable params only
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer  = Adam(trainable, lr=lr, weight_decay=wd)
    scheduler  = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=lr_patience
    )

    # Use BCEWithLogitsLoss with pos_weight instead of WeightedRandomSampler.
    # This correctly weights the gradients for the minority class without
    # double-correcting or distorting the batch distribution.
    criterion = BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    use_markers = train_data.get("markers") is not None
    if use_markers != getattr(model, "uses_markers", False):
        raise ValueError(
            f"train_data {'has' if use_markers else 'lacks'} a 'markers' key but "
            f"model.uses_markers={getattr(model, 'uses_markers', False)} -- these "
            "must agree, or Branch A's MLP input width won't match what's fed to it."
        )
    train_loader = _make_loader(
        train_data["X"], train_data["mask"], train_data["ctx"], train_data["y"],
        markers=train_data.get("markers"),
        batch_size=batch_size, use_sampler=False,
    )

    best_auc_pr   = -1.0
    best_auc_roc  = -1.0
    best_epoch    = 0
    no_improve    = 0
    train_losses  = []
    val_auc_prs   = []
    val_auc_rocs  = []
    t0            = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0

        for batch in train_loader:
            if use_markers:
                x_b, m_b, ctx_b, mk_b, y_b = batch
                mk_b = mk_b.to(device)
            else:
                x_b, m_b, ctx_b, y_b = batch
                mk_b = None
            x_b, m_b   = x_b.to(device), m_b.to(device)
            ctx_b, y_b = ctx_b.to(device), y_b.to(device)

            optimizer.zero_grad()
            logit_out, _, _ = model(x_b, m_b, ctx_b, markers=mk_b)
            loss = criterion(logit_out, y_b)
            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)

            optimizer.step()
            epoch_loss += loss.item()
            n_batches  += 1

        # Branch A hash check every 10 epochs
        if epoch % 10 == 0:
            model.assert_branch_a_unchanged()

        avg_loss = epoch_loss / max(n_batches, 1)
        train_losses.append(avg_loss)

        # Validation
        val_roc, val_pr = _eval_split(
            model,
            val_data["X"], val_data["mask"], val_data["ctx"], val_data["y"],
            device, markers=val_data.get("markers"),
        )
        val_auc_rocs.append(val_roc)
        val_auc_prs.append(val_pr)
        scheduler.step(val_pr)

        if val_pr > best_auc_pr:
            best_auc_pr  = val_pr
            best_auc_roc = val_roc
            best_epoch   = epoch
            no_improve   = 0
            model.save_v2_checkpoint(
                save_dir / "best_v2_checkpoint.pt",
                extra={"epoch": epoch, "val_auc_pr": val_pr, "val_auc_roc": val_roc},
            )
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}  loss={avg_loss:.4f}  "
                f"val_AUC-PR={val_pr:.4f}  val_AUC-ROC={val_roc:.4f}  "
                f"(best PR={best_auc_pr:.4f} @ ep {best_epoch})"
            )

        if no_improve >= patience:
            print(f"  Early stop at epoch {epoch} (no val AUC-PR improvement for {patience} epochs)")
            break

    elapsed = time.time() - t0
    print(f"  Training complete: {epoch} epochs, {elapsed:.1f}s")
    print(f"  Best val AUC-PR={best_auc_pr:.4f}  AUC-ROC={best_auc_roc:.4f}  (epoch {best_epoch})")

    return {
        "best_val_auc_pr":  best_auc_pr,
        "best_val_auc_roc": best_auc_roc,
        "best_epoch":       best_epoch,
        "train_losses":     train_losses,
        "val_auc_prs":      val_auc_prs,
        "val_auc_rocs":     val_auc_rocs,
        "elapsed_s":        elapsed,
        "save_dir":         str(save_dir),
    }


def train_attention_fine_tune(
    model: ResidualContextModel,
    train_data: dict, val_data: dict,
    device: str, seed: int, save_dir: Path,
) -> dict:
    """Fine-tune the attention pooler with the context branch, the reported context-fusion step (historical "Config E").
    Branch A's V1 MLP stays frozen; only AttentionPooling unfreezes at 0.1× LR.

    train_data/val_data may carry an optional 'markers' key (N,8), required
    iff model.uses_markers -- same convention as trainer_dual.py::train_dual().
    """
    use_markers = train_data.get("markers") is not None
    if use_markers != getattr(model, "uses_markers", False):
        raise ValueError(
            f"train_data {'has' if use_markers else 'lacks'} a 'markers' key but "
            f"model.uses_markers={getattr(model, 'uses_markers', False)} -- these must agree."
        )

    set_seeds(seed)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    # Unfreeze attention (V1 MLP stays frozen); hash is refreshed inside the call
    model.unfreeze_attention_only(lr_scale=0.1)

    # Build flat LR groups for Adam
    opt_groups = [
        {"params": list(model.pooler.parameters()),      "lr": 1e-4},
        {"params": list(model.context_enc.parameters()), "lr": 1e-3},
        {"params": list(model.correction.parameters()),  "lr": 1e-3},
    ]
    optimizer = Adam(opt_groups, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    y_tr = train_data["y"]
    n_pos = y_tr.sum()
    n_neg = len(y_tr) - n_pos
    pos_w = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    criterion = BCEWithLogitsLoss(pos_weight=pos_w)

    weights  = np.where(y_tr == 1, n_neg / max(n_pos, 1), 1.0)
    sampler  = WeightedRandomSampler(
        torch.from_numpy(weights).double(), len(y_tr), replacement=True
    )
    _tensors = [
        torch.from_numpy(train_data["X"]).float(),
        torch.from_numpy(train_data["mask"].astype(np.int64)).long(),
        torch.from_numpy(train_data["ctx"]).float(),
    ]
    if use_markers:
        _tensors.append(torch.from_numpy(train_data["markers"]).float())
    _tensors.append(torch.from_numpy(y_tr.astype(np.float32)).float())
    ds = TensorDataset(*_tensors)
    loader = DataLoader(ds, batch_size=128, sampler=sampler, drop_last=True)

    best_auc_pr = -1.0
    best_epoch = 0
    no_improve = 0
    _curve_rows: list[dict] = []   # epoch-level training curve data

    for epoch in range(1, 60):
        model.train()
        model.v1_mlp.eval()   # always keep V1 MLP in eval
        epoch_loss = 0.0
        n_batches = 0
        for batch in loader:
            if use_markers:
                x_b, m_b, ctx_b, mk_b, y_b = batch
                mk_b = mk_b.to(device)
            else:
                x_b, m_b, ctx_b, y_b = batch
                mk_b = None
            x_b, m_b   = x_b.to(device), m_b.to(device)
            ctx_b, y_b = ctx_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logit_out, _, _ = model(x_b, m_b, ctx_b, markers=mk_b)
            loss = criterion(logit_out, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.pooler.parameters()) + list(model.context_enc.parameters())
                + list(model.correction.parameters()), 1.0
            )
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        # Val AUC-PR
        val_probs, _, _ = model.predict_proba(
            val_data["X"], val_data["mask"], val_data["ctx"],
            markers_np=val_data.get("markers"),
        )
        val_pr = float(average_precision_score(val_data["y"], val_probs))
        train_loss_avg = epoch_loss / max(n_batches, 1)
        scheduler.step(val_pr)

        _curve_rows.append({"epoch": epoch, "train_loss": round(train_loss_avg, 6),
                             "val_auc_pr": round(val_pr, 6),
                             "is_best": val_pr > best_auc_pr})

        if val_pr > best_auc_pr:
            best_auc_pr = val_pr
            best_epoch = epoch
            no_improve = 0
            # Save Branch B + attention pooler (attention is unfrozen in Config E)
            torch.save({
                "context_enc_state": model.context_enc.state_dict(),
                "correction_state":  model.correction.state_dict(),
                "pooler_state":      model.pooler.state_dict(),
                "epoch":             epoch,
                "val_auc_pr":        val_pr,
            }, save_dir / "best_e_checkpoint.pt")
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"  E epoch {epoch:3d}  val_AUC-PR={val_pr:.4f}  "
                  f"(best={best_auc_pr:.4f} @ ep {best_epoch})")

        if no_improve >= 8:
            print(f"  Early stop at epoch {epoch}")
            break

    # Save training curve for figure generation
    _curve_csv = save_dir / "config_e_training_curve.csv"
    pd.DataFrame(_curve_rows).to_csv(_curve_csv, index=False)

    print(f"  Config E training complete. Best val AUC-PR={best_auc_pr:.4f} @ epoch {best_epoch}")
    return {"best_val_auc_pr": best_auc_pr, "best_epoch": best_epoch,
            "curve_csv": str(_curve_csv)}
