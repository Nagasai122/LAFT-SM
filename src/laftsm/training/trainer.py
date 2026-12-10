"""Training loop with AMP, OOM safeguard, and checkpoint resume.

Accepts a config dict produced by build_train_config(). Mixed precision is
enabled automatically on CUDA; batch size halves on OOM down to GPU_OOM_MIN_BATCH.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from torch.utils.data import DataLoader

from laftsm.config import FASTTEXT_DIM, MODEL_DIR as DEFAULT_MODEL_DIR
from laftsm.utils import set_seeds
from laftsm.models.attention_pool import AttentionPooling, MeanPooling
from laftsm.models.marker_features import MARKER_DIM
from laftsm.models.mlp_classifier import MLPClassifier
from laftsm.training.mixup import mixup_features

log = logging.getLogger(__name__)


from laftsm.data.loader import MemoryMappedSQLDataset  # noqa: E402


def _free_gpu_mb() -> float:
    """Return free GPU memory in MB, or a large number if CUDA is unavailable."""
    if not torch.cuda.is_available():
        return float("inf")
    free, _ = torch.cuda.mem_get_info()
    return free / 1024 / 1024


def _empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train(
    model,
    train_data: dict,
    val_data: dict,
    config: dict,
    resume: bool = False,
) -> dict:
    """Train the attention pool + MLP jointly and return best checkpoint info."""
    device = torch.device(config.get("device", "cpu"))
    use_amp = config.get("USE_AMP", True) and device.type == "cuda"
    oom_min_batch = int(config.get("GPU_OOM_MIN_BATCH", 32))

    seed = config.get("SEED")
    if seed is not None:
        set_seeds(int(seed))

    use_markers = bool(config.get("USE_MARKERS", False))

    batch_size = int(config.get("BATCH_SIZE", 256))
    train_ds   = MemoryMappedSQLDataset(train_data["X"], train_data["mask"], train_data["y"],
                                        groups=train_data.get("groups"), markers=train_data.get("markers"))
    val_ds     = MemoryMappedSQLDataset(val_data["X"],  val_data["mask"],  val_data["y"],
                                        markers=val_data.get("markers"))

    # Build or reuse modules
    if model and isinstance(model, dict):
        pooler = model.get("pooler")
        mlp    = model.get("mlp")
    else:
        pool_type = config.get("POOL_TYPE", "attention")
        pooler    = AttentionPooling() if pool_type == "attention" else MeanPooling()
        mlp_input_dim = FASTTEXT_DIM + MARKER_DIM if use_markers else FASTTEXT_DIM
        # MLP_HIDDEN_1/MLP_HIDDEN_2/MLP_DROPOUT default to MLPClassifier's own
        # constructor defaults (128/64/0.3) when absent from config, so every
        # existing config dict (and every checkpoint reloaded via
        # load_checkpoint() below) reconstructs identically to before these
        # kwargs were threaded through -- purely additive.
        mlp = MLPClassifier(
            input_dim=mlp_input_dim,
            hidden1=int(config.get("MLP_HIDDEN_1", 128)),
            hidden2=int(config.get("MLP_HIDDEN_2", 64)),
            dropout=float(config.get("MLP_DROPOUT", 0.3)),
        )

    pooler = pooler.to(device)
    mlp    = mlp.to(device)

    params     = list(pooler.parameters()) + list(mlp.parameters())
    lr         = float(config.get("LR", 1e-3))
    wd         = float(config.get("WEIGHT_DECAY", 1e-4))
    optim      = Adam(params, lr=lr, weight_decay=wd)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="max", factor=0.5,
        patience=int(config.get("LR_PATIENCE", 5)),
    )
    criterion  = BCEWithLogitsLoss()
    scaler     = torch.amp.GradScaler("cuda", enabled=use_amp)

    mixup_alpha   = float(config.get("MIXUP_ALPHA", 0.4))
    mixup_ratio   = float(config.get("MIXUP_RATIO", 1.0))
    mixup_pairing = str(config.get("MIXUP_PAIRING", "same_class"))
    detach_pooler = bool(config.get("MIXUP_DETACH", True))
    max_epochs  = int(config.get("MAX_EPOCHS", 100))
    patience    = int(config.get("PATIENCE", 10))
    grad_clip   = float(config.get("GRAD_CLIP", 1.0))

    model_dir = config.get("MODEL_DIR", str(DEFAULT_MODEL_DIR))
    os.makedirs(model_dir, exist_ok=True)
    best_path = os.path.join(model_dir, "best_checkpoint.pt")

    start_epoch  = 1
    best_val_auc = -float("inf")
    wait         = 0
    train_losses: list[float] = []
    val_aucs:     list[float] = []

    if resume and os.path.exists(best_path):
        try:
            ckpt = torch.load(best_path, map_location=device, weights_only=True)
            pooler.load_state_dict(ckpt["pooler_state"])
            mlp.load_state_dict(ckpt["mlp_state"])
            if "optimizer_state" in ckpt:
                optim.load_state_dict(ckpt["optimizer_state"])
            if "scaler_state" in ckpt and use_amp:
                scaler.load_state_dict(ckpt["scaler_state"])
            start_epoch  = ckpt.get("epoch", 0) + 1
            best_val_auc = ckpt.get("val_auc", -float("inf"))
            wait         = ckpt.get("wait", 0)
            train_losses = ckpt.get("train_losses", [])
            val_aucs     = ckpt.get("val_aucs", [])
            log.info("[resume] Loaded checkpoint epoch=%d val_auc=%.4f",
                     start_epoch - 1, best_val_auc)
        except Exception as exc:
            log.warning("[resume] Could not load checkpoint (%s); starting fresh.", exc)
            start_epoch = 1

    if use_amp:
        log.info("[trainer] AMP enabled (fp16 forward pass)")
    if device.type == "cuda":
        free_mb = _free_gpu_mb()
        log.info("[trainer] GPU free memory: %.0f MB", free_mb)

    for epoch in range(start_epoch, max_epochs + 1):
        # Rebuild loaders at epoch start so we can shrink batch size on OOM
        # drop_last=True unconditionally would silently yield zero batches
        # (no gradient update, ever) whenever len(train_ds) < batch_size --
        # the loss list stays empty and its mean is NaN. Only drop the last
        # partial batch when a full one is actually available.
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                   drop_last=len(train_ds) >= batch_size,
                                   num_workers=0, pin_memory=False)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                                   drop_last=False, num_workers=0, pin_memory=False)

        pooler.train()
        mlp.train()
        epoch_losses: list[float] = []
        t0 = time.time()

        oom_retry = False
        for x_seq, mask_seq, y_batch, g_batch, mk_batch in train_loader:
            x_seq    = x_seq.to(device, non_blocking=True)
            mask_seq = mask_seq.to(device, non_blocking=True)
            y_batch  = y_batch.to(device, non_blocking=True)
            if use_markers:
                mk_batch = mk_batch.to(device, non_blocking=True)

            try:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    z, _ = pooler(x_seq, mask_seq)
                    if use_markers:
                        # Concatenate markers before Mixup so a mixup_ratio>0
                        # config (e.g. an ablation cell) would interpolate them
                        # too -- deliberately avoided for the production Config C
                        # recipe (USE_MARKERS=True implies MIXUP_RATIO=0.0), since
                        # interpolating binary structural indicators into
                        # fractional values that match no real query measurably
                        # hurt LOAO generalisation.
                        z = torch.cat([z, mk_batch], dim=1)
                    if mixup_ratio > 0:
                        B_real = z.shape[0]
                        if detach_pooler:
                            # Detach z so synthetic-sample gradients don't flow back to the
                            # pooler. The pooler trains only on real-sample gradients
                            # (identical to Config B). The MLP still receives
                            # regularisation from synthetic samples.
                            z_full, y_aug = mixup_features(
                                z.detach(), y_batch, alpha=mixup_alpha, ratio=mixup_ratio,
                                device=device, groups=g_batch.cpu().numpy(),
                                pairing=mixup_pairing,
                            )
                            # Reconnect the original (grad-carrying) real rows; keep synth detached.
                            z_aug = torch.cat([z, z_full[B_real:]], dim=0)
                        else:
                            # No detach: mixup_features' convex combination is a plain
                            # differentiable op, so z_full already carries gradients for
                            # both the real rows (passed through unchanged) and the
                            # synthetic rows -- no reconnect trick needed.
                            z_aug, y_aug = mixup_features(
                                z, y_batch, alpha=mixup_alpha, ratio=mixup_ratio,
                                device=device, groups=g_batch.cpu().numpy(),
                                pairing=mixup_pairing,
                            )
                    else:
                        z_aug, y_aug = z, y_batch
                    logits = mlp(z_aug)
                    # BCEWithLogitsLoss accepts continuous targets in [0, 1] natively,
                    # so it is already soft-target-compatible for pairing="random"
                    # (soft-mixed labels) as well as the hard 0/1 labels used for
                    # pairing="same_class" -- no separate criterion is needed.
                    loss   = criterion(logits, y_aug)

                optim.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
                scaler.step(optim)
                scaler.update()
                epoch_losses.append(float(loss.detach().cpu()))

            except torch.cuda.OutOfMemoryError:
                _empty_cache()
                if batch_size > oom_min_batch:
                    batch_size = max(batch_size // 2, oom_min_batch)
                    log.warning("[OOM] Epoch %d: halved batch_size to %d", epoch, batch_size)
                    oom_retry = True
                    break
                else:
                    log.error("[OOM] Batch size already at minimum (%d); aborting.", oom_min_batch)
                    raise

        if oom_retry:
            # Restart the epoch with smaller batch size
            _empty_cache()
            continue

        pooler.eval()
        mlp.eval()
        ys, preds = [], []
        with torch.no_grad():
            for x_seq, mask_seq, y_batch, _, mk_batch in val_loader:
                x_seq    = x_seq.to(device, non_blocking=True)
                mask_seq = mask_seq.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    z, _   = pooler(x_seq, mask_seq)
                    if use_markers:
                        z = torch.cat([z, mk_batch.to(device, non_blocking=True)], dim=1)
                    logits = mlp(z)
                probs = torch.sigmoid(logits).float().cpu().numpy()
                preds.append(probs)
                ys.append(y_batch.numpy())

        _empty_cache()

        y_true  = np.concatenate(ys)
        y_score = np.concatenate(preds)
        try:
            val_auc_pr = float(average_precision_score(y_true, y_score))
        except Exception:
            val_auc_pr = 0.0

        scheduler.step(val_auc_pr)
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        train_losses.append(mean_loss)
        val_aucs.append(val_auc_pr)

        elapsed = time.time() - t0
        log.info("Epoch %03d: train_loss=%.4f  val_auc_pr=%.4f  (%.1fs)  "
                 "batch=%d  amp=%s",
                 epoch, mean_loss, val_auc_pr, elapsed, batch_size, use_amp)

        if val_auc_pr > best_val_auc:
            best_val_auc = val_auc_pr
            wait         = 0
            torch.save(
                {
                    "pooler_state":    pooler.state_dict(),
                    "mlp_state":       mlp.state_dict(),
                    "optimizer_state": optim.state_dict(),
                    "scaler_state":    scaler.state_dict(),
                    "config":          config,
                    "val_auc":         val_auc_pr,  # key kept for checkpoint backward-compat
                    "epoch":           epoch,
                    "wait":            wait,
                    "train_losses":    train_losses,
                    "val_aucs":        val_aucs,
                    "batch_size":      batch_size,
                },
                best_path,
            )
            log.info("  [CKPT] epoch=%d val_auc_pr=%.4f -> %s", epoch, val_auc_pr, best_path)
        else:
            wait += 1

        if wait >= patience:
            log.info("  [STOP] No improvement for %d epochs.", patience)
            break

    _empty_cache()

    # Reload the best-validation checkpoint before returning. Without this,
    # `pooler`/`mlp` reflect whatever state training happened to be in at the
    # end of the loop -- up to `patience` epochs *after* the actual best
    # epoch when early stopping triggers (the common case), silently
    # diverging from what's saved to `best_path` and from what every
    # downstream consumer that reloads from disk sees. Any caller that used
    # the returned pooler/mlp directly for immediate evaluation (rather than
    # reloading from best_path) was evaluating a different, generally worse,
    # unintended model.
    if os.path.exists(best_path):
        best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
        pooler.load_state_dict(best_ckpt["pooler_state"])
        mlp.load_state_dict(best_ckpt["mlp_state"])

    return {
        "pooler":       pooler,
        "mlp":          mlp,
        "best_path":    best_path,
        "best_val_auc": best_val_auc,
        "train_losses": train_losses,
        "val_aucs":     val_aucs,
    }


def load_checkpoint(checkpoint_path: str, device: str = "cpu") -> dict:
    """Reload a saved checkpoint and return hydrated modules + metadata."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg  = ckpt.get("config", {})

    pool_type = cfg.get("POOL_TYPE", "attention")
    pooler    = AttentionPooling() if pool_type == "attention" else MeanPooling()
    mlp_input_dim = FASTTEXT_DIM + MARKER_DIM if cfg.get("USE_MARKERS", False) else FASTTEXT_DIM
    # Same defaulting discipline as train() above: a checkpoint saved before
    # these keys existed has no MLP_HIDDEN_1/2/MLP_DROPOUT in its config, so
    # .get() falls back to MLPClassifier's own constructor defaults
    # (128/64/0.3) -- every pre-existing checkpoint on disk reconstructs
    # identically to before this change.
    mlp = MLPClassifier(
        input_dim=mlp_input_dim,
        hidden1=int(cfg.get("MLP_HIDDEN_1", 128)),
        hidden2=int(cfg.get("MLP_HIDDEN_2", 64)),
        dropout=float(cfg.get("MLP_DROPOUT", 0.3)),
    )

    pooler.load_state_dict(ckpt["pooler_state"])
    mlp.load_state_dict(ckpt["mlp_state"])
    pooler.to(device)
    mlp.to(device)

    return {
        "pooler":       pooler,
        "mlp":          mlp,
        "val_auc":      ckpt.get("val_auc"),
        "config":       cfg,
        "train_losses": ckpt.get("train_losses", []),
        "val_aucs":     ckpt.get("val_aucs", []),
        "best_val_auc": ckpt.get("val_auc"),
    }


def run_loao_training(
    loao_train_data: dict,
    loao_val_data: dict,
    family: str,
    base_config: dict,
    model_base_dir: str | None = None,
    resume: bool = False,
) -> dict:
    """Train a fresh model on the LOAO-specific split (excluded family removed).

    Each LOAO run saves to a family-specific subdirectory so checkpoints
    don't overwrite each other.
    """
    cfg = dict(base_config)

    if model_base_dir is None:
        model_base_dir = cfg.get("MODEL_DIR", str(DEFAULT_MODEL_DIR))
        model_base_dir = str(os.path.dirname(model_base_dir)) \
            if "/" in str(model_base_dir) or "\\" in str(model_base_dir) \
            else model_base_dir

    safe_family = family.lower().replace("-", "_").replace(" ", "_")
    cfg["MODEL_DIR"] = os.path.join(str(model_base_dir), f"loao_{safe_family}")

    log.info("LOAO re-training -- excluded family: %s  train=%d  val=%d",
             family, loao_train_data["X"].shape[0], loao_val_data["X"].shape[0])

    return train(None, loao_train_data, loao_val_data, cfg, resume=resume)
