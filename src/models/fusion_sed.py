"""
Phase 4: Dual-Resolution Fusion Sound Event Detection (SED) Architecture & Losses.

Architecture:
1. Learnable softmax layer-weighted sum over MERT / CultureMERT hidden states (D=768)
   (or single final layer for Ablation #2).
2. Optional projected BEATs 16 kHz branch (linearly aligned to 75 Hz -> proj D=256).
3. Optional 2-channel HPSS CQT convolutional branch (frequency-only pooling -> D=128).
4. Two-layer Bidirectional GRU (hidden=256 per direction, dropout=0.3) at 75 Hz.
5. Dual output heads:
   - frame_logits: (B, T, 11)
   - clip_logits:  (B, 11) via linear-softmax or attention pooling.

Losses:
- MaskedAsymmetricLoss (ASL): zero gradient wherever label_mask == 0.
- MaskedBCELoss: standard baseline for Ablation #4.
- DualResolutionSEDLoss: joint clip loss (all clips) + frame BCE (strong clips only).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableLayerWeightedSum(nn.Module):
    """Softmax-normalized learnable weighted sum over Transformer hidden layers."""

    def __init__(
        self,
        num_layers: int = 13,
        use_layer_weights: bool = True,
        layer_dropout: float = 0.0,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.use_layer_weights = bool(use_layer_weights)
        self.layer_dropout = float(layer_dropout)
        if self.use_layer_weights:
            self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))
        else:
            self.register_parameter("layer_logits", None)

    def get_weights(self, num_layers: Optional[int] = None) -> torch.Tensor:
        L = num_layers if num_layers is not None else self.num_layers
        if not self.use_layer_weights or self.layer_logits is None:
            w = torch.zeros(L)
            w[-1] = 1.0
            return w
        logits = self.layer_logits[:L]
        return F.softmax(logits, dim=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, T, D) multi-layer embeddings, or (B, T, D) single-layer.
        Returns:
            (fused (B, T, D), weights (L,))
        """
        if x.dim() == 3:
            w = torch.ones(1, device=x.device, dtype=x.dtype)
            return x, w

        L = x.shape[1]
        if not self.use_layer_weights or self.layer_logits is None:
            w = torch.zeros(L, device=x.device, dtype=x.dtype)
            w[-1] = 1.0
            return x[:, -1, :, :], w

        logits = self.layer_logits[:L]
        if self.training and self.layer_dropout > 0.0 and L > 1:
            drop_mask = torch.rand(L, device=x.device) < self.layer_dropout
            if not torch.all(drop_mask):
                logits = logits.masked_fill(drop_mask, -1e4)

        weights = F.softmax(logits, dim=0).to(dtype=x.dtype)
        fused = torch.einsum("l,bltd->btd", weights, x)
        return fused, weights


class _FreqPoolConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, freq_pool: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(freq_pool, 1)),  # Preserves temporal axis
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HPSSCQTBranch(nn.Module):
    """
    Lightweight 2-channel Harmonic-Percussive CQT encoder derived from the
    Archival CRNN front-end. Pools only frequency (168 -> 84 -> 42 -> 21 -> 7)
    and interpolates time to align with the 75 Hz Transformer grid.
    """

    def __init__(self, in_channels: int = 2, n_bins: int = 168, out_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            _FreqPoolConvBlock(in_channels, 32, freq_pool=2),
            _FreqPoolConvBlock(32, 64, freq_pool=2),
            _FreqPoolConvBlock(64, 128, freq_pool=2),
            _FreqPoolConvBlock(128, 128, freq_pool=3),
        )
        pooled_bins = max(1, n_bins // (2 * 2 * 2 * 3))
        self.proj = nn.Sequential(
            nn.Linear(128 * pooled_bins, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, cqt_hpss: torch.Tensor, target_frames: int) -> torch.Tensor:
        """
        Args:
            cqt_hpss: (B, 2, F, T_cqt)
            target_frames: target 75 Hz frame length T
        Returns:
            (B, T, out_dim)
        """
        feat = self.encoder(cqt_hpss)  # (B, 128, F', T_cqt)
        b, c, f, t = feat.shape
        seq = feat.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        proj = self.proj(seq)  # (B, T_cqt, out_dim)
        if proj.shape[1] != target_frames:
            proj = F.interpolate(
                proj.transpose(1, 2), size=target_frames, mode="linear", align_corners=False
            ).transpose(1, 2)
        return proj


class LinearSoftmaxPooling(nn.Module):
    """
    Logit-domain linear-softmax temporal pooling for multi-label SED.
    Produces unconstrained clip logits directly compatible with Masked ASL / BCE.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(num_classes))

    def forward(self, frame_logits: torch.Tensor) -> torch.Tensor:
        temp = self.temperature.clamp(min=0.1, max=10.0).view(1, 1, -1)
        weights = F.softmax(frame_logits * temp, dim=1)
        return torch.sum(weights * frame_logits, dim=1)


class AttentionPooling(nn.Module):
    """Learned per-class attention pooling over frame-level logits."""

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, num_classes)

    def forward(self, seq_features: torch.Tensor, frame_logits: torch.Tensor) -> torch.Tensor:
        att_weights = F.softmax(self.att_proj(seq_features), dim=1)
        return torch.sum(att_weights * frame_logits, dim=1)


class DualResolutionFusionSED(nn.Module):
    """
    Dual-Resolution Fusion SED Head operating at 75 Hz (13.3 ms resolution).

    Combines multi-layer MERT/CultureMERT representations with optional BEATs
    acoustic tokenizer features and optional 2-channel HPSS CQT features,
    followed by a 2-layer BiGRU and dual frame/clip output heads.
    """

    def __init__(
        self,
        num_classes: int = 11,
        mert_num_layers: int = 13,
        mert_dim: int = 768,
        use_layer_weights: bool = True,
        layer_dropout: float = 0.0,
        use_beats: bool = True,
        beats_dim: int = 768,
        beats_proj_dim: int = 256,
        use_cqt_hpss: bool = False,
        cqt_n_bins: int = 168,
        cqt_proj_dim: int = 128,
        gru_hidden_size: int = 256,
        gru_layers: int = 2,
        dropout: float = 0.3,
        pooling: str = "linear_softmax",
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.mert_num_layers = int(mert_num_layers)
        self.mert_dim = int(mert_dim)
        self.use_layer_weights = bool(use_layer_weights)
        self.use_beats = bool(use_beats)
        self.beats_dim = int(beats_dim)
        self.beats_proj_dim = int(beats_proj_dim)
        self.use_cqt_hpss = bool(use_cqt_hpss)
        self.cqt_proj_dim = int(cqt_proj_dim)
        self.gru_hidden_size = int(gru_hidden_size)
        self.gru_layers = int(gru_layers)
        self.dropout_p = float(dropout)
        self.pooling_type = str(pooling).lower()

        self.layer_sum = LearnableLayerWeightedSum(
            num_layers=self.mert_num_layers,
            use_layer_weights=self.use_layer_weights,
            layer_dropout=layer_dropout,
        )
        self.mert_norm = nn.LayerNorm(self.mert_dim)

        fused_dim = self.mert_dim

        if self.use_beats:
            self.beats_proj = nn.Sequential(
                nn.Linear(self.beats_dim, self.beats_proj_dim),
                nn.LayerNorm(self.beats_proj_dim),
                nn.GELU(),
            )
            fused_dim += self.beats_proj_dim
        else:
            self.beats_proj = None

        if self.use_cqt_hpss:
            self.cqt_branch = HPSSCQTBranch(in_channels=2, n_bins=cqt_n_bins, out_dim=self.cqt_proj_dim)
            fused_dim += self.cqt_proj_dim
        else:
            self.cqt_branch = None

        self.in_dropout = nn.Dropout(self.dropout_p)
        self.gru = nn.GRU(
            input_size=fused_dim,
            hidden_size=self.gru_hidden_size,
            num_layers=self.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_p if self.gru_layers > 1 else 0.0,
        )
        gru_out_dim = self.gru_hidden_size * 2
        self.out_dropout = nn.Dropout(self.dropout_p)
        self.frame_head = nn.Linear(gru_out_dim, self.num_classes)

        if self.pooling_type == "attention":
            self.pool: nn.Module = AttentionPooling(gru_out_dim, self.num_classes)
        elif self.pooling_type == "linear_softmax":
            self.pool = LinearSoftmaxPooling(self.num_classes)
        else:
            raise ValueError(f"Unsupported pooling='{pooling}'. Expected 'linear_softmax' or 'attention'.")

    def get_config(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "mert_num_layers": self.mert_num_layers,
            "mert_dim": self.mert_dim,
            "use_layer_weights": self.use_layer_weights,
            "use_beats": self.use_beats,
            "beats_dim": self.beats_dim,
            "beats_proj_dim": self.beats_proj_dim,
            "use_cqt_hpss": self.use_cqt_hpss,
            "cqt_proj_dim": self.cqt_proj_dim,
            "gru_hidden_size": self.gru_hidden_size,
            "gru_layers": self.gru_layers,
            "dropout": self.dropout_p,
            "pooling": self.pooling_type,
        }

    def forward(
        self,
        mert: torch.Tensor,
        beats: Optional[torch.Tensor] = None,
        cqt_hpss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            mert: (B, L, T, 768) or (B, T, 768)
            beats: optional (B, T_b, 768)
            cqt_hpss: optional (B, 2, F, T_c)
        Returns:
            dict with 'frame_logits' (B, T, C), 'clip_logits' (B, C), 'layer_weights' (L,)
        """
        mert_seq, layer_weights = self.layer_sum(mert.float())
        mert_seq = self.mert_norm(mert_seq)
        target_t = mert_seq.shape[1]

        streams = [mert_seq]

        if self.use_beats and self.beats_proj is not None:
            if beats is None:
                raise ValueError("Model configured with use_beats=True, but beats tensor is None.")
            b_feat = beats.float()
            if b_feat.shape[1] != target_t:
                b_feat = F.interpolate(
                    b_feat.transpose(1, 2), size=target_t, mode="linear", align_corners=False
                ).transpose(1, 2)
            streams.append(self.beats_proj(b_feat))

        if self.use_cqt_hpss and self.cqt_branch is not None:
            if cqt_hpss is None:
                raise ValueError("Model configured with use_cqt_hpss=True, but cqt_hpss tensor is None.")
            streams.append(self.cqt_branch(cqt_hpss.float(), target_frames=target_t))

        fused = torch.cat(streams, dim=-1)
        seq_in = self.in_dropout(fused)
        gru_out, _ = self.gru(seq_in)
        gru_out = self.out_dropout(gru_out)

        frame_logits = self.frame_head(gru_out)  # (B, T, C)
        if self.pooling_type == "attention":
            clip_logits = self.pool(gru_out, frame_logits)
        else:
            clip_logits = self.pool(frame_logits)

        return {
            "frame_logits": frame_logits,
            "clip_logits": clip_logits,
            "layer_weights": layer_weights,
        }


class MaskedAsymmetricLoss(nn.Module):
    """
    Asymmetric Loss (Ridnik et al., ICCV 2021) with partial-label masking.
    Zero loss and zero gradient wherever label_mask == 0.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()

        x_sigmoid = torch.sigmoid(logits_f)
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid

        # Asymmetric probability shifting / clipping on negatives
        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets_f * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets_f) * torch.log(xs_neg.clamp(min=self.eps))
        loss = -(los_pos + los_neg)

        # Asymmetric focusing
        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = xs_pos * targets_f + xs_neg * (1.0 - targets_f)
            gamma = self.gamma_pos * targets_f + self.gamma_neg * (1.0 - targets_f)
            focal_weight = torch.pow((1.0 - pt).clamp(min=self.eps), gamma)
            loss = loss * focal_weight

        if mask is not None:
            m = mask.float()
            denom = m.sum().clamp(min=1.0)
            return (loss * m).sum() / denom
        return loss.mean()


class MaskedBCELoss(nn.Module):
    """Standard BCEWithLogitsLoss with partial-label masking (for Ablation #4)."""

    def __init__(self, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pw = self.pos_weight.to(device=logits.device, dtype=torch.float32) if self.pos_weight is not None else None
        per_elem = F.binary_cross_entropy_with_logits(
            logits.float(), targets.float(), pos_weight=pw, reduction="none"
        )
        if mask is not None:
            m = mask.float()
            denom = m.sum().clamp(min=1.0)
            return (per_elem * m).sum() / denom
        return per_elem.mean()


class DualResolutionSEDLoss(nn.Module):
    """
    Joint clip-level + frame-level loss supporting mixed batches of
    strong synthetic mixtures and weak partial-label OpenMIC-2018 clips.
    """

    def __init__(
        self,
        loss_type: str = "asl",
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        asl_clip: float = 0.05,
        clip_weight: float = 1.0,
        frame_weight: float = 1.0,
        pos_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        lt = str(loss_type).lower()
        if lt == "asl":
            self.clip_loss_fn: nn.Module = MaskedAsymmetricLoss(
                gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=asl_clip
            )
        elif lt == "bce":
            self.clip_loss_fn = MaskedBCELoss(pos_weight=pos_weight)
        else:
            raise ValueError(f"Unsupported loss_type='{loss_type}'. Expected 'asl' or 'bce'.")

        self.frame_loss_fn = MaskedBCELoss(pos_weight=pos_weight)
        self.clip_weight = float(clip_weight)
        self.frame_weight = float(frame_weight)

    def forward(
        self,
        clip_logits: torch.Tensor,
        frame_logits: torch.Tensor,
        clip_targets: torch.Tensor,
        label_mask: Optional[torch.Tensor] = None,
        frame_targets: Optional[torch.Tensor] = None,
        has_strong_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        clip_loss = self.clip_loss_fn(clip_logits, clip_targets, mask=label_mask)

        frame_loss = clip_logits.new_tensor(0.0)
        if frame_targets is not None and self.frame_weight > 0.0:
            if has_strong_labels is not None:
                strong_mask = has_strong_labels.bool()
                if torch.any(strong_mask):
                    f_logits = frame_logits[strong_mask]
                    f_targets = frame_targets[strong_mask]
                    f_mask = label_mask[strong_mask].unsqueeze(1).expand_as(f_logits) if label_mask is not None else None
                    frame_loss = self.frame_loss_fn(f_logits, f_targets, mask=f_mask)
            else:
                f_mask = label_mask.unsqueeze(1).expand_as(frame_logits) if label_mask is not None else None
                frame_loss = self.frame_loss_fn(frame_logits, frame_targets, mask=f_mask)

        total = self.clip_weight * clip_loss + self.frame_weight * frame_loss
        return {
            "total": total,
            "clip_loss": clip_loss,
            "frame_loss": frame_loss,
        }
