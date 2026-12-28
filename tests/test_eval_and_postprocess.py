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
from eval.postprocess import SEDPostProcessor, tune_hysteresis_thresholds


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


def test_gui_app_builds_and_ablation_dry_run():
    from soundtrack_classifier.gui import GUISettings, create_app

    assert "AST (Foundation Transformer)" in GUISettings.MODEL_TYPES
    assert any("SED" in m for m in GUISettings.MODEL_TYPES)
    app = create_app()
    assert app is not None

    proc = subprocess.run(
        [sys.executable, "scripts/cli/run_ablations.py", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Stage 1" in proc.stdout and "Stage 5" in proc.stdout
