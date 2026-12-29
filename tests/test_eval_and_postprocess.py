import csv
import json
import subprocess
import sys

import numpy as np

from data.build_manifest import CLASS_TO_IDX, SED_CLASSES
from eval.metrics import (
    compute_clip_metrics,
    compute_high_risk_confusions,
    compute_psds1,
    compute_psds2,
)
from eval.postprocess import (
    SEDPostProcessor,
    detect_nonmusic_and_dialogue_events,
    tune_hysteresis_thresholds,
)


def test_masked_clip_metrics_ignores_unobserved_classes():
    y_true = np.zeros((4, 11), dtype=np.float32)
    y_prob = np.full((4, 11), 0.1, dtype=np.float32)
    y_mask = np.zeros((4, 11), dtype=np.float32)

    # Observe only western classes (percussion, strings)
    ip, is_ = CLASS_TO_IDX["percussion"], CLASS_TO_IDX["strings"]
    y_mask[:, ip] = 1.0
    y_mask[:, is_] = 1.0
    y_true[[0, 1], ip] = 1.0
    y_prob[[0, 1], ip] = 0.9
    y_true[[2, 3], is_] = 1.0
    y_prob[[2, 3], is_] = 0.9

    # Deliberately set garbage probabilities on masked-out Chinese class (erhu)
    y_true[:, CLASS_TO_IDX["erhu"]] = 1.0
    y_prob[:, CLASS_TO_IDX["erhu"]] = 0.0

    m = compute_clip_metrics(y_true, y_prob, y_mask=y_mask, class_names=SED_CLASSES)
    assert m["mAP"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["per_class"]["erhu"]["support_valid"] == 0
    assert m["per_class"]["erhu"]["f1"] is None


def test_high_risk_confusion_pairs():
    y_true = np.zeros((4, 11), dtype=np.float32)
    y_prob = np.full((4, 11), 0.05, dtype=np.float32)

    # 1. erhu-only mispredicted as strings
    y_true[0, CLASS_TO_IDX["erhu"]] = 1.0
    y_prob[0, CLASS_TO_IDX["strings"]] = 0.8
    # 2. dizi-only correctly predicted
    y_true[1, CLASS_TO_IDX["dizi"]] = 1.0
    y_prob[1, CLASS_TO_IDX["dizi"]] = 0.9
    # 3. suona-only mispredicted as brass
    y_true[2, CLASS_TO_IDX["suona"]] = 1.0
    y_prob[2, CLASS_TO_IDX["brass"]] = 0.7
    # 4. yangqin-only mispredicted as guzheng
    y_true[3, CLASS_TO_IDX["yangqin"]] = 1.0
    y_prob[3, CLASS_TO_IDX["guzheng"]] = 0.75

    conf = compute_high_risk_confusions(y_true, y_prob, class_names=SED_CLASSES)
    assert set(conf.keys()) == {"erhu_vs_strings", "dizi_vs_woodwind", "suona_vs_brass", "yangqin_vs_guzheng"}
    assert conf["erhu_vs_strings"]["a_pred_as_b_rate"] == 1.0
    assert conf["dizi_vs_woodwind"]["a_pred_as_b_rate"] == 0.0
    assert conf["suona_vs_brass"]["a_pred_as_b_rate"] == 1.0
    assert conf["yangqin_vs_guzheng"]["a_pred_as_b_rate"] == 1.0


def test_psds1_and_psds2_perfect_vs_empty():
    gt = {
        "c1": [
            {"class": "erhu", "start_sec": 1.0, "end_sec": 4.0},
            {"class": "percussion", "start_sec": 5.0, "end_sec": 7.0},
        ]
    }
    durations = {"c1": 10.0}

    perfect_sweep = [gt, gt, gt]
    empty_sweep = [{"c1": []}, {"c1": []}, {"c1": []}]

    assert compute_psds1(perfect_sweep, gt, durations, class_names=SED_CLASSES) == 1.0
    assert compute_psds2(perfect_sweep, gt, durations, class_names=SED_CLASSES) == 1.0
    assert compute_psds1(empty_sweep, gt, durations, class_names=SED_CLASSES) == 0.0
    assert compute_psds2(empty_sweep, gt, durations, class_names=SED_CLASSES) == 0.0


def test_hysteresis_postprocess_tuner_and_gui_export(tmp_path):
    fps = 75.0
    T = 750  # 10 s
    probs = np.zeros((T, 11), dtype=np.float32)
    targets = np.zeros((T, 11), dtype=np.float32)

    ie = CLASS_TO_IDX["erhu"]
    # Sustained erhu cue 2.0s - 5.0s with a single-frame dropout spike inside
    probs[150:375, ie] = 0.80
    probs[250, ie] = 0.05  # brief spike smoothed out by median filter
    targets[150:375, ie] = 1.0
    # Short 0.08s false spike should be pruned
    probs[500:506, CLASS_TO_IDX["pipa"]] = 0.90

    pp = SEDPostProcessor(fps=fps, onset_thr=0.55, offset_thr=0.30, median_window_sec=0.35, min_duration_sec=0.25)
    events = pp.process(probs)
    assert len(events) == 1
    assert events[0]["instrument"] == "erhu"
    assert abs(events[0]["start_time"] - 2.0) < 0.15
    assert abs(events[0]["end_time"] - 5.0) < 0.15
    assert {"start_time", "end_time", "duration", "instrument", "confidence"} == set(events[0].keys())

    jp = tmp_path / "events.json"
    cp = tmp_path / "events.csv"
    pp.export_gui_annotations(events, json_path=str(jp), csv_path=str(cp))
    assert len(json.loads(jp.read_text(encoding="utf-8"))["events"]) == 1
    with open(cp, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["start_time", "end_time", "duration", "instrument", "confidence"]
    assert rows[1][3] == "erhu"

    tuned = tune_hysteresis_thresholds([probs], [targets], class_labels=SED_CLASSES, fps=fps)
    assert "onset_thr" in tuned and "offset_thr" in tuned
    assert 0.35 <= tuned["onset_thr"]["erhu"] <= 0.75


def test_detect_nonmusic_and_dialogue_events():
    sr = 24000
    fps = 75.0
    duration_sec = 6.0
    n_samples = int(sr * duration_sec)
    n_frames = int(duration_sec * fps)

    t = np.arange(n_samples, dtype=np.float32) / sr
    raw = np.zeros(n_samples, dtype=np.float32)
    dx = np.zeros(n_samples, dtype=np.float32)
    probs = np.zeros((n_frames, len(SED_CLASSES)), dtype=np.float32)

    # 0.0 - 1.5s: instrument cue (erhu)
    raw[0:int(1.5 * sr)] = 0.05 * np.sin(2 * np.pi * 440.0 * t[0:int(1.5 * sr)])
    probs[0:int(1.5 * fps), CLASS_TO_IDX["erhu"]] = 0.90
    inst_events = [{"start_time": 0.0, "end_time": 1.5, "duration": 1.5, "instrument": "erhu", "confidence": 0.9}]

    # 1.5 - 3.0s: dialogue
    speech_sig = 0.06 * np.sin(2 * np.pi * 220.0 * t[int(1.5 * sr):int(3.0 * sr)])
    raw[int(1.5 * sr):int(3.0 * sr)] = speech_sig
    dx[int(1.5 * sr):int(3.0 * sr)] = speech_sig

    # 3.0 - 4.5s: audible non-music / foley (no DX)
    raw[int(3.0 * sr):int(4.5 * sr)] = 0.04 * np.sin(2 * np.pi * 1200.0 * t[int(3.0 * sr):int(4.5 * sr)])

    # 4.5 - 6.0s: silence (should emit nothing)
    with_dx = detect_nonmusic_and_dialogue_events(
        raw_audio=raw, probs=probs, instrument_events=inst_events, dialogue_audio=dx, fps=fps, sr=sr
    )
    labels_dx = [e["instrument"] for e in with_dx]
    assert "dialogue" in labels_dx and "nonmusic" in labels_dx
    assert all(e["end_time"] <= 4.6 for e in with_dx)

    without_dx = detect_nonmusic_and_dialogue_events(
        raw_audio=raw, probs=probs, instrument_events=inst_events, dialogue_audio=None, fps=fps, sr=sr
    )
    assert all(e["instrument"] == "nonmusic" for e in without_dx)
    assert len(without_dx) == 1
    assert abs(without_dx[0]["start_time"] - 1.5) < 0.15
    assert abs(without_dx[0]["end_time"] - 4.5) < 0.15


def test_gui_app_builds_and_ablation_dry_run():
    from types import SimpleNamespace

    from soundtrack_classifier.gui import (
        DEFAULT_PRESET,
        PRESETS,
        GUISettings,
        _resolve_file_path,
        apply_preset,
        create_app,
        reset_all_settings,
        reset_settings,
    )

    assert any("SED" in m for m in GUISettings.MODEL_TYPES)
    assert all("AST" not in m for m in GUISettings.MODEL_TYPES)
    defaults = reset_settings()
    assert defaults == (True, 0.85, 0.55, 0.30, 0.25, 0.35, 10.0, 5.0, True)
    assert list(PRESETS.keys()) == [
        "Full film (default)",
        "Dialogue-heavy / sword fights",
        "Rapid Peking opera percussion",
        "Clean music / solo excerpt",
    ]
    assert apply_preset("Full film (default)")[:9] == (True, 0.85, 0.55, 0.30, 0.25, 0.35, 10.0, 5.0, True)
    assert apply_preset("Dialogue-heavy / sword fights")[:9] == (True, 0.90, 0.65, 0.35, 0.50, 0.40, 10.0, 5.0, True)
    assert apply_preset("Rapid Peking opera percussion")[:9] == (True, 0.85, 0.50, 0.25, 0.20, 0.20, 10.0, 2.5, True)
    assert apply_preset("Clean music / solo excerpt")[:9] == (False, 0.00, 0.45, 0.25, 0.25, 0.25, 10.0, 5.0, False)
    assert apply_preset("unknown")[:9] == defaults
    assert reset_all_settings() == (DEFAULT_PRESET, *apply_preset(DEFAULT_PRESET))
    app = create_app()
    assert app is not None
    if hasattr(app, "validate_queue_settings"):
        app.validate_queue_settings()

    assert _resolve_file_path(None) is None
    assert _resolve_file_path("/tmp/plain.wav") == "/tmp/plain.wav"
    assert _resolve_file_path({"name": "/tmp/a.wav"}) == "/tmp/a.wav"
    assert _resolve_file_path(SimpleNamespace(name="/tmp/b.wav")) == "/tmp/b.wav"

    proc = subprocess.run(
        [sys.executable, "scripts/cli/run_ablations.py", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Stage 1" in proc.stdout and "Stage 5" in proc.stdout
