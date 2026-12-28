import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from models.fusion_sed import (
    DualResolutionFusionSED,
    DualResolutionSEDLoss,
    MaskedAsymmetricLoss,
)
from train_lora import (
    MERTLoRASEDModel,
    extract_lora_state_dict,
    inject_lora_adapters,
)
from train_sed import train_sed_from_cache


@pytest.mark.parametrize("use_layer_weights,use_beats,use_cqt,pooling", [
    (False, False, False, "linear_softmax"),
    (True, False, False, "linear_softmax"),
    (True, True, False, "linear_softmax"),
    (True, True, True, "attention"),
])
def test_fusion_sed_forward_backward_variants(use_layer_weights, use_beats, use_cqt, pooling):
    B, L, T, D = 2, 13, 60, 768
    model = DualResolutionFusionSED(
        num_classes=11,
        mert_num_layers=L,
        mert_dim=D,
        use_layer_weights=use_layer_weights,
        use_beats=use_beats,
        beats_dim=768,
        beats_proj_dim=256,
        use_cqt_hpss=use_cqt,
        cqt_n_bins=168,
        cqt_proj_dim=128,
        gru_hidden_size=64,
        gru_layers=2,
        dropout=0.1,
        pooling=pooling,
    )
    mert = torch.randn(B, L, T, D)
    beats = torch.randn(B, 40, 768) if use_beats else None
    cqt = torch.randn(B, 2, 168, 50) if use_cqt else None

    out = model(mert, beats=beats, cqt_hpss=cqt)
    assert out["frame_logits"].shape == (B, T, 11)
    assert out["clip_logits"].shape == (B, 11)
    assert out["layer_weights"].shape == (L,)

    loss = out["frame_logits"].mean() + out["clip_logits"].mean()
    loss.backward()
    assert model.frame_head.weight.grad is not None


def test_masked_asymmetric_loss_zero_grad_on_unobserved():
    logits = torch.randn(3, 11, requires_grad=True)
    targets = torch.randint(0, 2, (3, 11)).float()
    mask = torch.zeros(3, 11)
    mask[:, 7:] = 1.0  # Simulate OpenMIC-2018 masking all 7 Chinese classes

    criterion = MaskedAsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
    loss = criterion(logits, targets, mask=mask)
    loss.backward()

    assert torch.all(logits.grad[:, :7] == 0.0)
    assert torch.any(logits.grad[:, 7:] != 0.0)


def test_dual_resolution_loss_mixed_strong_and_weak():
    loss_fn = DualResolutionSEDLoss(loss_type="asl")
    clip_logits = torch.randn(4, 11, requires_grad=True)
    frame_logits = torch.randn(4, 20, 11, requires_grad=True)
    clip_targets = torch.randint(0, 2, (4, 11)).float()
    frame_targets = torch.randint(0, 2, (4, 20, 11)).float()
    mask = torch.ones(4, 11)
    mask[1, :7] = 0.0  # weak OpenMIC clip
    has_strong = torch.tensor([True, False, True, False])

    out = loss_fn(clip_logits, frame_logits, clip_targets, mask, frame_targets, has_strong)
    out["total"].backward()

    assert torch.all(frame_logits.grad[~has_strong] == 0.0)
    assert torch.any(frame_logits.grad[has_strong] != 0.0)


def test_train_sed_smoke_from_cache(tmp_path):
    items = []
    for i in range(6):
        lbl = torch.zeros(11)
        lbl[i % 11] = 1.0
        flbl = torch.zeros(30, 11)
        flbl[5:20, i % 11] = 1.0
        items.append({
            "clip_id": f"c_{i}",
            "split": "train",
            "source_dataset": "synthetic_mix",
            "piece_id": f"p_{i}",
            "mert": torch.randn(4, 30, 32).half(),
            "beats": torch.randn(30, 32).half(),
            "clip_labels": lbl,
            "label_mask": torch.ones(11),
            "frame_labels": flbl,
            "has_strong_labels": True,
        })
    train_shard = tmp_path / "train.pt"
    val_shard = tmp_path / "val.pt"
    torch.save(items[:4], str(train_shard))
    torch.save(items[4:], str(val_shard))

    cache_manifest = tmp_path / "cache_manifest.json"
    cache_manifest.write_text(json.dumps({"shards": {"train": [str(train_shard)], "val": [str(val_shard)]}}))

    ckpt = tmp_path / "fusion_sed_test.pt"
    model, summary = train_sed_from_cache(
        cache_manifest_paths=[str(cache_manifest)],
        model_config={"use_beats": True, "beats_proj_dim": 16, "gru_hidden_size": 16, "gru_layers": 1, "dropout": 0.1},
        training_config={"epochs": 2, "batch_size": 2, "lr": 1e-3, "mixup_prob": 0.0, "loss": "asl"},
        device="cpu",
        checkpoint_path=str(ckpt),
    )
    assert ckpt.exists()
    assert summary["epochs_ran"] == 2
    assert len(summary["layer_weights"]) == 4


class _TinyAttentionBackbone(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, wav, output_hidden_states=True):
        # Convert (B, samples) -> (B, 10, dim)
        b = wav.shape[0]
        x = wav[:, :320].reshape(b, 10, 32)
        h = self.out_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        return SimpleNamespace(hidden_states=(x, h), last_hidden_state=h)


def test_lora_injection_freezes_base_and_trains_adapters():
    backbone = _TinyAttentionBackbone(dim=32)
    backbone, adapted = inject_lora_adapters(backbone, r=4, alpha=8, dropout=0.0, prefer_peft=False)
    assert set(adapted) == {"q_proj", "k_proj", "v_proj", "out_proj"}

    head = DualResolutionFusionSED(
        num_classes=11, mert_num_layers=2, mert_dim=32, use_beats=False, use_cqt_hpss=False,
        gru_hidden_size=16, gru_layers=1, dropout=0.0,
    )
    wrapper = MERTLoRASEDModel(backbone=backbone, sed_head=head, target_fps=10)
    wav = torch.randn(2, 24000)
    out = wrapper(wav)
    loss = out["clip_logits"].sum()
    loss.backward()

    # Base linear weights remain frozen with no grad; LoRA A/B weights receive gradients
    assert backbone.q_proj.base_layer.weight.requires_grad is False
    assert backbone.q_proj.base_layer.weight.grad is None
    assert backbone.q_proj.lora_A.requires_grad is True
    assert backbone.q_proj.lora_B.grad is not None

    lora_state = extract_lora_state_dict(backbone)
    assert len(lora_state) == 8  # 4 layers * (lora_A, lora_B)
