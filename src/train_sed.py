"""
Phase 4 (Stage 1): Frozen-Backbone Fusion SED Head Trainer.

Loads cached multi-layer MERT/CultureMERT (+ optional BEATs / HPSS CQT) embeddings
from disk and trains `DualResolutionFusionSED` in PyTorch MPS FP32 default
(no bfloat16) with:
- Joint clip-level Masked Asymmetric Loss (or Masked BCE for ablation)
- Frame-level Masked BCE on strong synthetic mixtures
- Partial-label-aware in-batch Mixup (p=0.5)
- CosineAnnealingLR and early stopping on validation Macro-F1
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from data.archival_fx import apply_batch_mixup
from data.build_manifest import SED_CLASSES
from eval.metrics import compute_clip_metrics
from features.extract_embeddings import assert_valid_mps_dtype, resolve_device
from models.fusion_sed import DualResolutionFusionSED, DualResolutionSEDLoss


class CachedSEDDataset(Dataset):
    """Dataset wrapping sharded cached embedding .pt files (upcasting float16 -> float32)."""

    def __init__(self, shard_paths: Sequence[str]):
        self.items: List[Dict[str, Any]] = []
        for sp in shard_paths:
            if not os.path.exists(sp):
                continue
            loaded = torch.load(sp, weights_only=False)
            self.items.extend(loaded)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.items[idx]
        item: Dict[str, Any] = {
            "mert": entry["mert"].float(),
            "clip_labels": entry["clip_labels"].float(),
            "label_mask": entry["label_mask"].float(),
            "frame_labels": entry["frame_labels"].float(),
            "has_strong_labels": torch.tensor(bool(entry.get("has_strong_labels", True)), dtype=torch.bool),
        }
        if "beats" in entry and entry["beats"] is not None:
            item["beats"] = entry["beats"].float()
        if "cqt_hpss" in entry and entry["cqt_hpss"] is not None:
            item["cqt_hpss"] = entry["cqt_hpss"].float()
        return item


def _find_cache_manifest(cache_dir: str) -> Optional[str]:
    p = Path(cache_dir)
    direct = p / "cache_manifest.json"
    if direct.exists():
        return str(direct)
    if p.exists():
        candidates = sorted(p.rglob("cache_manifest.json"))
        if candidates:
            return str(candidates[-1])
    return None


def _collate_entries(entries: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Collates raw cached shard entries, upcasting float16 -> float32 only per mini-batch."""
    batch: Dict[str, torch.Tensor] = {
        "mert": torch.stack([e["mert"].float() for e in entries], dim=0),
        "clip_labels": torch.stack([e["clip_labels"].float() for e in entries], dim=0),
        "label_mask": torch.stack([e["label_mask"].float() for e in entries], dim=0),
        "frame_labels": torch.stack([e["frame_labels"].float() for e in entries], dim=0),
        "has_strong_labels": torch.tensor(
            [bool(e.get("has_strong_labels", True)) for e in entries], dtype=torch.bool
        ),
    }
    if all("beats" in e and e["beats"] is not None for e in entries):
        batch["beats"] = torch.stack([e["beats"].float() for e in entries], dim=0)
    if all("cqt_hpss" in e and e["cqt_hpss"] is not None for e in entries):
        batch["cqt_hpss"] = torch.stack([e["cqt_hpss"].float() for e in entries], dim=0)
    return batch


def iter_shard_batches(
    shard_paths: Sequence[str],
    batch_size: int = 16,
    shuffle: bool = True,
    seed: int = 42,
) -> Iterator[Dict[str, torch.Tensor]]:
    """
    Lazy shard-streaming batch generator keeping only one .pt shard in RAM at a time.
    Prevents macOS swap thrashing on 16 GB unified memory during multi-layer MERT training.
    """
    paths = [p for p in shard_paths if os.path.exists(p)]
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(paths)

    for sp in paths:
        items = torch.load(sp, weights_only=False)
        if not items:
            continue
        indices = list(range(len(items)))
        if shuffle:
            rng.shuffle(indices)
        for i in range(0, len(indices), batch_size):
            batch_entries = [items[j] for j in indices[i:i + batch_size]]
            yield _collate_entries(batch_entries)
        del items
        gc.collect()


def _peek_first_sample(shard_paths: Sequence[str]) -> Dict[str, Any]:
    """Loads the first available sample to infer feature shapes without holding all shards."""
    for sp in shard_paths:
        if os.path.exists(sp):
            items = torch.load(sp, weights_only=False)
            if items:
                sample = items[0]
                del items
                gc.collect()
                return sample
    raise ValueError("Training cache contains 0 samples.")


def _evaluate_shards(
    model: DualResolutionFusionSED,
    val_shards: Sequence[str],
    batch_size: int,
    criterion: DualResolutionSEDLoss,
    device: torch.device,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_probs: List[np.ndarray] = []
    all_true: List[np.ndarray] = []
    all_mask: List[np.ndarray] = []

    with torch.no_grad():
        for batch in iter_shard_batches(val_shards, batch_size=batch_size, shuffle=False):
            mert = batch["mert"].to(device)
            beats = batch["beats"].to(device) if "beats" in batch and model.use_beats else None
            cqt = batch["cqt_hpss"].to(device) if "cqt_hpss" in batch and model.use_cqt_hpss else None
            clip_y = batch["clip_labels"].to(device)
            label_mask = batch["label_mask"].to(device)
            frame_y = batch["frame_labels"].to(device)
            has_strong = batch["has_strong_labels"].to(device)

            out = model(mert, beats=beats, cqt_hpss=cqt)
            losses = criterion(
                clip_logits=out["clip_logits"],
                frame_logits=out["frame_logits"],
                clip_targets=clip_y,
                label_mask=label_mask,
                frame_targets=frame_y,
                has_strong_labels=has_strong,
            )
            total_loss += float(losses["total"].item())
            n_batches += 1

            probs = torch.sigmoid(out["clip_logits"]).cpu().numpy()
            all_probs.append(probs)
            all_true.append(clip_y.cpu().numpy())
            all_mask.append(label_mask.cpu().numpy())

    if n_batches == 0:
        return {"val_loss": 0.0, "macro_f1": 0.0, "mAP": 0.0, "micro_f1": 0.0}

    y_prob = np.vstack(all_probs)
    y_true = np.vstack(all_true)
    y_mask = np.vstack(all_mask)
    metrics = compute_clip_metrics(y_true=y_true, y_prob=y_prob, y_mask=y_mask, class_names=class_names)
    metrics["val_loss"] = round(total_loss / n_batches, 5)
    return metrics


def train_sed_from_cache(
    cache_manifest_paths: Sequence[str],
    model_config: Dict[str, Any],
    training_config: Dict[str, Any],
    class_names: Sequence[str] = SED_CLASSES,
    device: Optional[str] = "mps",
    checkpoint_path: str = "models/fusion_sed_best.pt",
    metrics_out: Optional[str] = None,
) -> Tuple[DualResolutionFusionSED, Dict[str, Any]]:
    """Trains DualResolutionFusionSED on one or more cached embedding manifests."""
    dev = resolve_device(device)
    assert_valid_mps_dtype(dev, torch.float32)

    train_shards: List[str] = []
    val_shards: List[str] = []
    mert_model_id: Optional[str] = None
    for mp in cache_manifest_paths:
        with open(mp, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if mert_model_id is None and meta.get("mert_model_id"):
            mert_model_id = str(meta["mert_model_id"])
        train_shards.extend(meta.get("shards", {}).get("train", []))
        val_shards.extend(meta.get("shards", {}).get("val", []))

    batch_size = int(training_config.get("batch_size", 32))
    sample = _peek_first_sample(train_shards)
    inferred_layers = sample["mert"].shape[0] if sample["mert"].dim() == 3 else 1
    inferred_mert_dim = sample["mert"].shape[-1]

    use_beats = bool(model_config.get("use_beats", True)) and ("beats" in sample and sample["beats"] is not None)
    use_cqt = bool(model_config.get("use_cqt_hpss", False)) and ("cqt_hpss" in sample and sample["cqt_hpss"] is not None)
    beats_dim = int(sample["beats"].shape[-1]) if use_beats else int(model_config.get("beats_dim", 768))
    cqt_n_bins = int(sample["cqt_hpss"].shape[-2]) if use_cqt else 168
    del sample
    gc.collect()

    model = DualResolutionFusionSED(
        num_classes=len(class_names),
        mert_num_layers=int(inferred_layers),
        mert_dim=int(inferred_mert_dim),
        use_layer_weights=bool(model_config.get("use_layer_weights", True)),
        layer_dropout=float(model_config.get("layer_dropout", 0.0)),
        use_beats=use_beats,
        beats_dim=beats_dim,
        beats_proj_dim=int(model_config.get("beats_proj_dim", 256)),
        use_cqt_hpss=use_cqt,
        cqt_n_bins=cqt_n_bins,
        cqt_proj_dim=int(model_config.get("cqt_proj_dim", 128)),
        gru_hidden_size=int(model_config.get("gru_hidden_size", 256)),
        gru_layers=int(model_config.get("gru_layers", 2)),
        dropout=float(model_config.get("dropout", 0.3)),
        pooling=str(model_config.get("pooling", "linear_softmax")),
    ).to(dev)

    criterion = DualResolutionSEDLoss(
        loss_type=str(training_config.get("loss", "asl")),
        gamma_neg=float(training_config.get("asl_gamma_neg", 4.0)),
        gamma_pos=float(training_config.get("asl_gamma_pos", 0.0)),
        asl_clip=float(training_config.get("asl_clip", 0.05)),
        clip_weight=float(training_config.get("clip_loss_weight", 1.0)),
        frame_weight=float(training_config.get("frame_loss_weight", 1.0)),
    )

    epochs = int(training_config.get("epochs", 50))
    lr = float(training_config.get("lr", 5e-4))
    wd = float(training_config.get("weight_decay", 1e-2))
    patience = int(training_config.get("early_stopping_patience", 10))
    mixup_prob = float(training_config.get("mixup_prob", 0.5))
    has_val = any(os.path.exists(p) for p in val_shards)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    best_macro_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0

        for batch in iter_shard_batches(train_shards, batch_size=batch_size, shuffle=True, seed=epoch * 1337):
            mert = batch["mert"].to(dev)
            beats = batch["beats"].to(dev) if ("beats" in batch and model.use_beats) else None
            cqt = batch["cqt_hpss"].to(dev) if ("cqt_hpss" in batch and model.use_cqt_hpss) else None
            clip_y = batch["clip_labels"].to(dev)
            label_mask = batch["label_mask"].to(dev)
            frame_y = batch["frame_labels"].to(dev)
            has_strong = batch["has_strong_labels"].to(dev)

            if mixup_prob > 0.0 and mert.shape[0] > 1 and beats is None and cqt is None and bool(torch.all(has_strong)):
                mixed = apply_batch_mixup(
                    x=mert,
                    y=clip_y,
                    y_mask=label_mask,
                    frame_y=frame_y,
                    has_strong=has_strong,
                    prob=mixup_prob,
                    alpha=0.4,
                )
                if mixed["applied"]:
                    mert = mixed["x"]
                    clip_y = mixed["y"]
                    label_mask = mixed["y_mask"]
                    frame_y = mixed["frame_y"]
                    has_strong = mixed["has_strong"]

            optimizer.zero_grad()
            out = model(mert, beats=beats, cqt_hpss=cqt)
            losses = criterion(
                clip_logits=out["clip_logits"],
                frame_logits=out["frame_logits"],
                clip_targets=clip_y,
                label_mask=label_mask,
                frame_targets=frame_y,
                has_strong_labels=has_strong,
            )
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(losses["total"].item())
            steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, steps)

        if has_val:
            val_metrics = _evaluate_shards(model, val_shards, batch_size, criterion, dev, class_names)
            score = float(val_metrics.get("macro_f1", 0.0))
        else:
            val_metrics = {"val_loss": train_loss, "macro_f1": 0.0, "mAP": 0.0}
            score = -train_loss

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(float(val_metrics.get("val_loss", 0.0)), 5),
            "val_macro_f1": round(float(val_metrics.get("macro_f1", 0.0)), 5),
            "val_mAP": round(float(val_metrics.get("mAP", 0.0)), 5),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
        }
        history.append(row)
        print(
            f"[train_sed] Epoch {epoch:02d}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"| val_loss={row['val_loss']:.4f} | val_macro_f1={row['val_macro_f1']:.4f} "
            f"| val_mAP={row['val_mAP']:.4f}",
            flush=True,
        )

        if score > best_macro_f1 or best_state is None:
            best_macro_f1 = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = val_metrics
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[train_sed] Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    layer_weights = model.layer_sum.get_weights().detach().cpu().tolist()
    summary = {
        "best_macro_f1": float(best_metrics.get("macro_f1", 0.0)),
        "best_mAP": float(best_metrics.get("mAP", 0.0)),
        "best_val_loss": float(best_metrics.get("val_loss", 0.0)),
        "epochs_ran": len(history),
        "layer_weights": [round(float(w), 5) for w in layer_weights],
        "model_config": model.get_config(),
        "training_config": dict(training_config),
        "history": history,
    }

    if checkpoint_path:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_config": model.get_config(),
                "mert_model_id": mert_model_id or "m-a-p/MERT-v1-95M",
                "classes": list(class_names),
                "layer_weights": layer_weights,
                "best_metrics": best_metrics,
                "training_config": dict(training_config),
            },
            checkpoint_path,
        )
        print(f"[train_sed] Saved best checkpoint -> {checkpoint_path}")

    if metrics_out:
        Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return model, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Train DualResolutionFusionSED on cached embeddings")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory containing cache_manifest.json")
    parser.add_argument("--extra-cache-dir", type=str, nargs="*", default=None, help="Optional extra weak caches (e.g. OpenMIC)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Output checkpoint path")
    parser.add_argument("--mert-single-layer", action="store_true", help="Use final MERT layer only (Ablation #2)")
    parser.add_argument("--no-beats", action="store_true", help="Disable BEATs branch")
    parser.add_argument("--use-cqt-hpss", action="store_true", help="Enable 2-ch HPSS CQT branch")
    parser.add_argument("--loss", type=str, default=None, choices=["asl", "bce"], help="Clip loss function")
    parser.add_argument("--gamma-neg", type=float, default=None, help="ASL gamma_neg")
    parser.add_argument("--gamma-pos", type=float, default=None, help="ASL gamma_pos")
    parser.add_argument("--pooling", type=str, default=None, choices=["linear_softmax", "attention"], help="Clip pooling")
    parser.add_argument("--mixup-prob", type=float, default=None, help="In-batch mixup probability")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--early-stopping-patience", type=int, default=None, help="Early stopping patience")
    parser.add_argument("--device", type=str, default=None, help="mps | cuda | cpu")
    parser.add_argument("--metrics-out", type=str, default=None, help="Path to write JSON training metrics")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = dict((yaml.safe_load(f) or {}).get("sed", {}))

    model_cfg = dict(cfg.get("model", {}))
    train_cfg = dict(cfg.get("training", {}))
    emb_cfg = dict(cfg.get("embeddings", {}))
    class_names = list(cfg.get("classes", SED_CLASSES))

    if args.mert_single_layer:
        model_cfg["use_layer_weights"] = False
    if args.no_beats:
        model_cfg["use_beats"] = False
    if args.use_cqt_hpss:
        model_cfg["use_cqt_hpss"] = True
    if args.pooling:
        model_cfg["pooling"] = args.pooling

    if args.loss:
        train_cfg["loss"] = args.loss
    if args.gamma_neg is not None:
        train_cfg["asl_gamma_neg"] = args.gamma_neg
    if args.gamma_pos is not None:
        train_cfg["asl_gamma_pos"] = args.gamma_pos
    if args.mixup_prob is not None:
        train_cfg["mixup_prob"] = args.mixup_prob
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.early_stopping_patience is not None:
        train_cfg["early_stopping_patience"] = args.early_stopping_patience

    cache_root = args.cache_dir or emb_cfg.get("cache_dir", "data/cache/embeddings")
    primary_manifest = _find_cache_manifest(cache_root)
    if primary_manifest is None:
        print(
            f"[train_sed] No cache_manifest.json found under {cache_root}. "
            "Run src/features/extract_embeddings.py after building dataset mixtures."
        )
        return

    manifests = [primary_manifest]
    if args.extra_cache_dir:
        for extra in args.extra_cache_dir:
            em = _find_cache_manifest(extra)
            if em:
                manifests.append(em)

    ckpt_path = args.checkpoint or train_cfg.get("checkpoint_path", "models/fusion_sed_best.pt")
    train_sed_from_cache(
        cache_manifest_paths=manifests,
        model_config=model_cfg,
        training_config=train_cfg,
        class_names=class_names,
        device=args.device or emb_cfg.get("device", "mps"),
        checkpoint_path=ckpt_path,
        metrics_out=args.metrics_out,
    )


if __name__ == "__main__":
    main()
