"""
Phase 4 (Stage 2): Optional LoRA Fine-Tuning for MERT / CultureMERT + Fusion SED.

After frozen-backbone probing (`src/train_sed.py`) converges, this script attaches
low-rank adapters (r=8-16, alpha=16-32) to MERT attention projections
(`q_proj`, `k_proj`, `v_proj`, `out_proj`), keeps base backbone weights frozen,
and fine-tunes adapters + SED head with a low learning rate, cosine schedule,
and early stopping on validation Macro-F1 (MPS FP32 default, no bfloat16).

Uses `peft` when installed and cleanly falls back to a self-contained pure-PyTorch
`LoRALinear` wrapper when `peft` is not installed.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from data.build_manifest import SED_CLASSES
from eval.metrics import compute_clip_metrics
from features.extract_embeddings import (
    assert_valid_mps_dtype,
    resolve_device,
    resolve_mert_model_id,
)
from models.fusion_sed import DualResolutionFusionSED, DualResolutionSEDLoss


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA wrapper freezing the underlying Linear layer."""

    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.1):
        super().__init__()
        self.base_layer = base_layer
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(max(1, r))
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()

        for p in self.base_layer.parameters():
            p.requires_grad = False

        in_f = base_layer.in_features
        out_f = base_layer.out_features
        self.lora_A = nn.Parameter(torch.empty(self.r, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + delta


def inject_lora_adapters(
    model: nn.Module,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
    prefer_peft: bool = False,
) -> Tuple[nn.Module, List[str]]:
    """
    Freezes all parameters in `model` and attaches LoRA adapters to matching nn.Linear
    attention projection modules. Returns (adapted_model, adapted_module_names).
    """
    for p in model.parameters():
        p.requires_grad = False

    if prefer_peft:
        try:
            from peft import LoraConfig, get_peft_model  # type: ignore

            cfg = LoraConfig(
                r=int(r),
                lora_alpha=int(alpha),
                lora_dropout=float(dropout),
                target_modules=list(target_modules),
                bias="none",
            )
            peft_model = get_peft_model(model, cfg)
            adapted = [n for n, p in peft_model.named_parameters() if p.requires_grad]
            return peft_model, adapted
        except Exception:
            pass

    target_set = set(target_modules)
    adapted_names: List[str] = []

    def _replace(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and child_name in target_set:
                setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                adapted_names.append(full_name)
            else:
                _replace(child, full_name)

    _replace(model)
    return model, adapted_names


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Returns only trainable LoRA adapter parameters for compact checkpointing."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, lora_state: Dict[str, torch.Tensor]) -> None:
    """Loads saved LoRA adapter tensors into an already-injected model."""
    model.load_state_dict(lora_state, strict=False)


class MERTLoRASEDModel(nn.Module):
    """Wraps a LoRA-adapted MERT/CultureMERT backbone with DualResolutionFusionSED."""

    def __init__(
        self,
        backbone: nn.Module,
        sed_head: DualResolutionFusionSED,
        include_input_layer: bool = True,
        target_fps: int = 75,
    ):
        super().__init__()
        self.backbone = backbone
        self.sed_head = sed_head
        self.include_input_layer = bool(include_input_layer)
        self.target_fps = int(target_fps)

    def forward(
        self,
        waveforms_24k: torch.Tensor,
        beats: Optional[torch.Tensor] = None,
        cqt_hpss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out = self.backbone(waveforms_24k.float(), output_hidden_states=True)
        if hasattr(out, "hidden_states") and out.hidden_states is not None:
            hs = list(out.hidden_states)
        elif isinstance(out, dict) and "hidden_states" in out:
            hs = list(out["hidden_states"])
        else:
            hs = [out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]]

        if not self.include_input_layer and len(hs) > 1:
            hs = hs[1:]

        stacked = torch.stack([h.float() for h in hs], dim=1)  # (B, L, T_raw, D)
        target_frames = max(1, int(round((waveforms_24k.shape[-1] / 24000.0) * self.target_fps)))
        if stacked.shape[2] != target_frames:
            b, l, t, d = stacked.shape
            flat = stacked.reshape(b * l, t, d).transpose(1, 2)
            interp = F.interpolate(flat, size=target_frames, mode="linear", align_corners=False)
            stacked = interp.transpose(1, 2).reshape(b, l, target_frames, d)

        return self.sed_head(stacked, beats=beats, cqt_hpss=cqt_hpss)


class MixtureWaveformDataset(Dataset):
    """Loads raw 24 kHz degraded mixtures with strong labels for Stage 2 LoRA fine-tuning."""

    def __init__(self, shard_paths: Sequence[str]):
        self.items: List[Dict[str, Any]] = []
        for sp in shard_paths:
            if not os.path.exists(sp):
                continue
            self.items.extend(torch.load(sp, weights_only=False))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        entry = self.items[idx]
        return {
            "audio_24k": torch.tensor(entry["audio_24k"], dtype=torch.float32),
            "clip_labels": torch.tensor(entry["clip_labels"], dtype=torch.float32),
            "label_mask": torch.tensor(entry["label_mask"], dtype=torch.float32),
            "frame_labels": torch.tensor(entry["frame_labels"], dtype=torch.float32),
            "has_strong_labels": torch.tensor(bool(entry.get("has_strong_labels", True)), dtype=torch.bool),
        }


def train_lora_stage2(
    model: MERTLoRASEDModel,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    class_names: Sequence[str] = SED_CLASSES,
    lr_lora: float = 1e-4,
    lr_head: float = 3e-4,
    weight_decay: float = 1e-2,
    epochs: int = 15,
    grad_accum: int = 1,
    early_stopping_patience: int = 5,
    loss_type: str = "asl",
    device: Optional[str] = "mps",
    checkpoint_path: Optional[str] = "models/fusion_sed_lora_best.pt",
) -> Tuple[MERTLoRASEDModel, Dict[str, Any]]:
    """Fine-tunes LoRA adapters + SED head with cosine schedule and Macro-F1 early stopping."""
    dev = resolve_device(device)
    assert_valid_mps_dtype(dev, torch.float32)
    model.to(dev)

    lora_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    head_params = [p for p in model.sed_head.parameters() if p.requires_grad]

    param_groups = []
    if lora_params:
        param_groups.append({"params": lora_params, "lr": float(lr_lora)})
    if head_params:
        param_groups.append({"params": head_params, "lr": float(lr_head)})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))

    criterion = DualResolutionSEDLoss(loss_type=loss_type)
    total_steps = max(1, epochs * max(1, len(train_loader) // max(1, grad_accum)))
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_score = -1e9
    best_lora: Optional[Dict[str, torch.Tensor]] = None
    best_head: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        n_steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            wav = batch["audio_24k"].to(dev)
            clip_y = batch["clip_labels"].to(dev)
            mask = batch["label_mask"].to(dev)
            frame_y = batch["frame_labels"].to(dev)
            has_strong = batch["has_strong_labels"].to(dev)

            out = model(wav)
            losses = criterion(
                clip_logits=out["clip_logits"],
                frame_logits=out["frame_logits"],
                clip_targets=clip_y,
                label_mask=mask,
                frame_targets=frame_y,
                has_strong_labels=has_strong,
            )
            (losses["total"] / float(max(1, grad_accum))).backward()
            running_loss += float(losses["total"].item())
            n_steps += 1

            if step_idx % max(1, grad_accum) == 0 or step_idx == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        train_loss = running_loss / max(1, n_steps)

        if val_loader is not None:
            model.eval()
            probs_list, true_list, mask_list = [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    out = model(batch["audio_24k"].to(dev))
                    probs_list.append(torch.sigmoid(out["clip_logits"]).cpu().numpy())
                    true_list.append(batch["clip_labels"].numpy())
                    mask_list.append(batch["label_mask"].numpy())
            val_metrics = compute_clip_metrics(
                y_true=np.vstack(true_list),
                y_prob=np.vstack(probs_list),
                y_mask=np.vstack(mask_list),
                class_names=class_names,
            )
            score = float(val_metrics.get("macro_f1", 0.0))
        else:
            val_metrics = {"macro_f1": 0.0, "mAP": 0.0}
            score = -train_loss

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_macro_f1": round(float(val_metrics.get("macro_f1", 0.0)), 5),
            "val_mAP": round(float(val_metrics.get("mAP", 0.0)), 5),
        })

        if score > best_score or best_head is None:
            best_score = score
            best_lora = extract_lora_state_dict(model.backbone)
            best_head = {k: v.detach().cpu().clone() for k, v in model.sed_head.state_dict().items()}
            best_metrics = val_metrics
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stopping_patience:
                break

    if best_lora is not None:
        load_lora_state_dict(model.backbone, best_lora)
    if best_head is not None:
        model.sed_head.load_state_dict(best_head)

    summary = {
        "best_macro_f1": float(best_metrics.get("macro_f1", 0.0)),
        "best_mAP": float(best_metrics.get("mAP", 0.0)),
        "epochs_ran": len(history),
        "trainable_lora_tensors": len(best_lora or {}),
        "history": history,
    }

    if checkpoint_path:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "lora_state_dict": best_lora or extract_lora_state_dict(model.backbone),
                "head_state_dict": best_head or model.sed_head.state_dict(),
                "model_config": model.sed_head.get_config(),
                "classes": list(class_names),
                "best_metrics": best_metrics,
                "include_input_layer": model.include_input_layer,
                "target_fps": model.target_fps,
            },
            checkpoint_path,
        )
        print(f"[train_lora] Saved LoRA + SED head checkpoint -> {checkpoint_path}")

    return model, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Optional LoRA fine-tuning on MERT/CultureMERT + Fusion SED")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--stage1-checkpoint", type=str, default=None, help="Pretrained Stage 1 SED checkpoint")
    parser.add_argument("--mixtures-manifest", type=str, default=None, help="Path to data/mixtures/mixtures_manifest.json")
    parser.add_argument("--mert-model", type=str, default=None, help="mert | culturemert | HF model ID")
    parser.add_argument("--r", type=int, default=None, help="LoRA rank (default 8)")
    parser.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default 16)")
    parser.add_argument("--dropout", type=float, default=None, help="LoRA dropout")
    parser.add_argument("--lr-lora", type=float, default=None, help="LoRA learning rate")
    parser.add_argument("--lr-head", type=float, default=None, help="SED head learning rate")
    parser.add_argument("--epochs", type=int, default=None, help="Fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Waveform batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--checkpoint", type=str, default=None, help="Output LoRA checkpoint path")
    parser.add_argument("--device", type=str, default=None, help="mps | cuda | cpu")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = dict((yaml.safe_load(f) or {}).get("sed", {}))

    lora_cfg = cfg.get("lora", {})
    train_cfg = cfg.get("training", {})
    emb_cfg = cfg.get("embeddings", {})
    mix_cfg = cfg.get("mixer", {})
    class_names = list(cfg.get("classes", SED_CLASSES))

    mix_manifest = args.mixtures_manifest or os.path.join(mix_cfg.get("output_dir", "data/mixtures"), "mixtures_manifest.json")
    if not os.path.exists(mix_manifest):
        print(f"[train_lora] Mixtures manifest not found at {mix_manifest}. Build mixtures first.")
        return

    stage1_ckpt_path = args.stage1_checkpoint or train_cfg.get("checkpoint_path", "models/fusion_sed_best.pt")
    if not os.path.exists(stage1_ckpt_path):
        print(f"[train_lora] Stage 1 checkpoint not found at {stage1_ckpt_path}. Run src/train_sed.py first.")
        return

    from transformers import AutoModel

    mert_id = resolve_mert_model_id(args.mert_model or emb_cfg.get("mert_model_id", "m-a-p/MERT-v1-95M"))
    backbone = AutoModel.from_pretrained(mert_id, trust_remote_code=True)
    backbone, adapted = inject_lora_adapters(
        backbone,
        target_modules=lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "out_proj"]),
        r=int(args.r or lora_cfg.get("r", 8)),
        alpha=int(args.alpha or lora_cfg.get("alpha", 16)),
        dropout=float(args.dropout if args.dropout is not None else lora_cfg.get("dropout", 0.1)),
    )
    print(f"[train_lora] Injected LoRA into {len(adapted)} attention projection layers of {mert_id}.")

    ckpt = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=False)
    head_cfg = dict(ckpt["model_config"])
    # Stage 2 waveform LoRA runs MERT-only directly unless BEATs/CQT waveforms are also wired
    head_cfg["use_beats"] = False
    head_cfg["use_cqt_hpss"] = False
    sed_head = DualResolutionFusionSED(**head_cfg)
    sed_head.load_state_dict(ckpt["state_dict"], strict=False)

    with open(mix_manifest, "r", encoding="utf-8") as f:
        mix_meta = json.load(f)

    train_ds = MixtureWaveformDataset(mix_meta.get("shards", {}).get("train", []))
    val_ds = MixtureWaveformDataset(mix_meta.get("shards", {}).get("val", []))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if len(val_ds) > 0 else None

    wrapper = MERTLoRASEDModel(backbone=backbone, sed_head=sed_head, target_fps=int(mix_cfg.get("fps", 75)))
    train_lora_stage2(
        model=wrapper,
        train_loader=train_loader,
        val_loader=val_loader,
        class_names=class_names,
        lr_lora=float(args.lr_lora or lora_cfg.get("lr_lora", 1e-4)),
        lr_head=float(args.lr_head or lora_cfg.get("lr_head", 3e-4)),
        epochs=int(args.epochs or lora_cfg.get("epochs", 15)),
        grad_accum=int(args.grad_accum),
        early_stopping_patience=int(lora_cfg.get("early_stopping_patience", 5)),
        loss_type=str(train_cfg.get("loss", "asl")),
        device=args.device or emb_cfg.get("device", "mps"),
        checkpoint_path=args.checkpoint or lora_cfg.get("checkpoint_path", "models/fusion_sed_lora_best.pt"),
    )


if __name__ == "__main__":
    main()
