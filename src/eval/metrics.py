"""
Phase 5: SED Evaluation Metrics, High-Risk Confusion Diagnostics & PSDS.

Reports:
- Masked clip-level mAP, Macro-F1, Micro-F1, and per-class F1/AP
  (strictly honoring Y_mask == 1 for partial-label datasets like OpenMIC-2018)
- Dedicated confusion diagnostics for high-risk instrument pairs:
    erhu vs. strings, dizi vs. woodwind, suona vs. brass, yangqin vs. guzheng
- Event-level PSDS (Polyphonic Sound Detection Score; Bilen et al., ICASSP 2020)
  with both localization-strict PSDS-1 and presence-oriented PSDS-2 presets
- Unified evaluation CLI across ChMusic test, OpenMIC-2018 test,
  read-only gold_wuxia_eval/, and held-out synthetic mixtures.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score

from data.build_manifest import SED_CLASSES
from eval.postprocess import SEDPostProcessor

HIGH_RISK_CONFUSION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("erhu", "strings"),
    ("dizi", "woodwind"),
    ("suona", "brass"),
    ("yangqin", "guzheng"),
)


def _resolve_thresholds(
    thresholds: Union[float, Sequence[float], Mapping[str, float]],
    class_names: Sequence[str],
) -> np.ndarray:
    n = len(class_names)
    if isinstance(thresholds, Mapping):
        return np.array([float(thresholds.get(c, 0.5)) for c in class_names], dtype=np.float32)
    if isinstance(thresholds, (list, tuple, np.ndarray)):
        return np.asarray(thresholds, dtype=np.float32)
    return np.full(n, float(thresholds), dtype=np.float32)


def compute_clip_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_mask: Optional[np.ndarray] = None,
    thresholds: Union[float, Sequence[float], Mapping[str, float]] = 0.5,
    class_names: Sequence[str] = SED_CLASSES,
) -> Dict[str, Any]:
    """
    Computes partial-label-aware clip-level metrics (strictly over y_mask == 1).
    """
    yt = np.asarray(y_true, dtype=np.float32)
    yp = np.asarray(y_prob, dtype=np.float32)
    if yt.ndim == 1:
        yt = yt.reshape(1, -1)
    if yp.ndim == 1:
        yp = yp.reshape(1, -1)

    mask = np.ones_like(yt, dtype=bool) if y_mask is None else (np.asarray(y_mask) >= 0.5)
    thr = _resolve_thresholds(thresholds, class_names)
    yb = (yp >= thr.reshape(1, -1)).astype(np.int32)
    yt_bin = (yt >= 0.5).astype(np.int32)

    per_class: Dict[str, Dict[str, Any]] = {}
    ap_vals: List[float] = []
    f1_vals: List[float] = []

    total_tp = total_fp = total_fn = 0

    for c_idx, cls_name in enumerate(class_names):
        valid = mask[:, c_idx]
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            per_class[cls_name] = {
                "support_valid": 0,
                "positives": 0,
                "ap": None,
                "f1": None,
                "precision": None,
                "recall": None,
            }
            continue

        t_c = yt_bin[valid, c_idx]
        p_c = yp[valid, c_idx]
        b_c = yb[valid, c_idx]

        pos = int(np.sum(t_c == 1))
        neg = n_valid - pos
        tp = int(np.sum((b_c == 1) & (t_c == 1)))
        fp = int(np.sum((b_c == 1) & (t_c == 0)))
        fn = int(np.sum((b_c == 0) & (t_c == 1)))

        total_tp += tp
        total_fp += fp
        total_fn += fn

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

        ap: Optional[float] = None
        if pos > 0 and neg > 0:
            ap = float(average_precision_score(t_c, p_c))
            ap_vals.append(ap)

        if pos > 0:
            f1_vals.append(f1)

        per_class[cls_name] = {
            "support_valid": n_valid,
            "positives": pos,
            "ap": round(ap, 5) if ap is not None else None,
            "f1": round(f1, 5),
            "precision": round(prec, 5),
            "recall": round(rec, 5),
        }

    macro_f1 = float(np.mean(f1_vals)) if f1_vals else 0.0
    macro_map = float(np.mean(ap_vals)) if ap_vals else 0.0
    micro_denom = 2 * total_tp + total_fp + total_fn
    micro_f1 = (2.0 * total_tp / micro_denom) if micro_denom > 0 else 0.0

    return {
        "mAP": round(macro_map, 5),
        "macro_f1": round(macro_f1, 5),
        "micro_f1": round(micro_f1, 5),
        "num_samples": int(yt.shape[0]),
        "per_class": per_class,
    }


def compute_high_risk_confusions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_mask: Optional[np.ndarray] = None,
    thresholds: Union[float, Sequence[float], Mapping[str, float]] = 0.5,
    class_names: Sequence[str] = SED_CLASSES,
    pairs: Sequence[Tuple[str, str]] = HIGH_RISK_CONFUSION_PAIRS,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes pairwise confusion diagnostics for high-risk acoustically similar pairs:
    (erhu, strings), (dizi, woodwind), (suona, brass), (yangqin, guzheng).
    """
    yt = (np.asarray(y_true) >= 0.5)
    yp = np.asarray(y_prob, dtype=np.float32)
    mask = np.ones_like(yt, dtype=bool) if y_mask is None else (np.asarray(y_mask) >= 0.5)
    thr = _resolve_thresholds(thresholds, class_names)
    yb = yp >= thr.reshape(1, -1)
    idx_map = {c: i for i, c in enumerate(class_names)}

    results: Dict[str, Dict[str, Any]] = {}
    for a_name, b_name in pairs:
        key = f"{a_name}_vs_{b_name}"
        if a_name not in idx_map or b_name not in idx_map:
            continue
        ia, ib = idx_map[a_name], idx_map[b_name]
        both_valid = mask[:, ia] & mask[:, ib]

        a_only = both_valid & yt[:, ia] & (~yt[:, ib])
        b_only = both_valid & yt[:, ib] & (~yt[:, ia])

        a_cnt = int(np.sum(a_only))
        b_cnt = int(np.sum(b_only))

        a_pred_as_b = int(np.sum(a_only & yb[:, ib]))
        b_pred_as_a = int(np.sum(b_only & yb[:, ia]))

        a_outscored = int(np.sum(a_only & (yp[:, ib] > yp[:, ia])))
        b_outscored = int(np.sum(b_only & (yp[:, ia] > yp[:, ib])))

        results[key] = {
            "class_a": a_name,
            "class_b": b_name,
            "valid_samples": int(np.sum(both_valid)),
            "a_only_count": a_cnt,
            "a_pred_as_b_count": a_pred_as_b,
            "a_pred_as_b_rate": round(a_pred_as_b / a_cnt, 4) if a_cnt > 0 else None,
            "a_outscored_by_b_rate": round(a_outscored / a_cnt, 4) if a_cnt > 0 else None,
            "mean_prob_b_given_a_only": round(float(np.mean(yp[a_only, ib])), 4) if a_cnt > 0 else None,
            "b_only_count": b_cnt,
            "b_pred_as_a_count": b_pred_as_a,
            "b_pred_as_a_rate": round(b_pred_as_a / b_cnt, 4) if b_cnt > 0 else None,
            "b_outscored_by_a_rate": round(b_outscored / b_cnt, 4) if b_cnt > 0 else None,
            "mean_prob_a_given_b_only": round(float(np.mean(yp[b_only, ia])), 4) if b_cnt > 0 else None,
        }
    return results


def _interval_overlap(s1: float, e1: float, s2: float, e2: float) -> float:
    return max(0.0, min(e1, e2) - max(s1, s2))


def _norm_event_tuple(ev: Mapping[str, Any]) -> Tuple[str, float, float]:
    cls = str(ev.get("class") or ev.get("instrument") or "")
    s = float(ev.get("start_sec", ev.get("start_time", 0.0)))
    e = float(ev.get("end_sec", ev.get("end_time", 0.0)))
    return cls, s, e


def _evaluate_threshold_events(
    preds_by_clip: Mapping[str, Sequence[Mapping[str, Any]]],
    gt_by_clip: Mapping[str, Sequence[Mapping[str, Any]]],
    total_hours: float,
    class_names: Sequence[str],
    dtc_threshold: float,
    gtc_threshold: float,
    cttc_threshold: float,
) -> Dict[str, Dict[str, float]]:
    """Computes per-class TPR, FPR/hr, and cross-trigger rate/hr for one threshold."""
    stats: Dict[str, Dict[str, float]] = {
        c: {"tp": 0.0, "fp": 0.0, "gt": 0.0, "ct": 0.0} for c in class_names
    }
    cls_set = set(class_names)

    for clip_id, gt_events_raw in gt_by_clip.items():
        gt_by_cls: Dict[str, List[Tuple[float, float]]] = {}
        for ev in gt_events_raw:
            c, s, e = _norm_event_tuple(ev)
            if c in cls_set and e > s:
                gt_by_cls.setdefault(c, []).append((s, e))
                stats[c]["gt"] += 1.0

        pred_by_cls: Dict[str, List[Tuple[float, float]]] = {}
        for ev in preds_by_clip.get(clip_id, []):
            c, s, e = _norm_event_tuple(ev)
            if c in cls_set and e > s:
                pred_by_cls.setdefault(c, []).append((s, e))

        for c in class_names:
            preds = pred_by_cls.get(c, [])
            gts = gt_by_cls.get(c, [])
            if not preds:
                continue

            dtc_hits: List[Tuple[float, float]] = []
            for ps, pe in preds:
                p_dur = pe - ps
                inter_same = sum(_interval_overlap(ps, pe, gs, ge) for gs, ge in gts)
                if p_dur > 0 and (inter_same / p_dur) >= dtc_threshold:
                    dtc_hits.append((ps, pe))
                else:
                    stats[c]["fp"] += 1.0
                    # Check cross-trigger against other active GT classes
                    for other_c, other_gts in gt_by_cls.items():
                        if other_c == c:
                            continue
                        inter_other = sum(_interval_overlap(ps, pe, gs, ge) for gs, ge in other_gts)
                        if p_dur > 0 and (inter_other / p_dur) >= cttc_threshold:
                            stats[c]["ct"] += 1.0

            # GTC check: fraction of each GT event covered by valid DTC predictions
            if dtc_hits and gts:
                for gs, ge in gts:
                    g_dur = ge - gs
                    covered = sum(_interval_overlap(gs, ge, ps, pe) for ps, pe in dtc_hits)
                    if g_dur > 0 and (covered / g_dur) >= gtc_threshold:
                        stats[c]["tp"] += 1.0

    out: Dict[str, Dict[str, float]] = {}
    safe_hours = max(total_hours, 1e-6)
    num_other = max(1, len(class_names) - 1)
    for c in class_names:
        s = stats[c]
        tpr = (s["tp"] / s["gt"]) if s["gt"] > 0 else 0.0
        fpr_hr = s["fp"] / safe_hours
        ctr_hr = (s["ct"] / num_other) / safe_hours
        out[c] = {"tpr": tpr, "fpr_hr": fpr_hr, "ctr_hr": ctr_hr, "gt": s["gt"]}
    return out


def compute_psds(
    predictions_by_threshold: Sequence[Mapping[str, Sequence[Mapping[str, Any]]]],
    ground_truth_events: Mapping[str, Sequence[Mapping[str, Any]]],
    clip_durations: Mapping[str, float],
    class_names: Sequence[str] = SED_CLASSES,
    dtc_threshold: float = 0.7,
    gtc_threshold: float = 0.7,
    cttc_threshold: float = 0.3,
    alpha_ct: float = 0.0,
    alpha_st: float = 1.0,
    max_efpr: float = 100.0,
) -> float:
    """
    Computes Polyphonic Sound Detection Score (PSDS; Bilen et al., ICASSP 2020).
    Returns a scalar score in [0.0, 1.0].
    """
    if not predictions_by_threshold or not ground_truth_events:
        return 0.0

    total_hours = sum(float(d) for d in clip_durations.values()) / 3600.0
    if total_hours <= 0.0:
        return 0.0

    # Collect per-class (eFPR, TPR) points across operating thresholds
    per_cls_curves: Dict[str, List[Tuple[float, float]]] = {c: [] for c in class_names}
    active_classes: List[str] = []

    for preds_by_clip in predictions_by_threshold:
        thr_stats = _evaluate_threshold_events(
            preds_by_clip=preds_by_clip,
            gt_by_clip=ground_truth_events,
            total_hours=total_hours,
            class_names=class_names,
            dtc_threshold=dtc_threshold,
            gtc_threshold=gtc_threshold,
            cttc_threshold=cttc_threshold,
        )
        for c in class_names:
            st = thr_stats[c]
            if st["gt"] > 0:
                efpr = st["fpr_hr"] + alpha_ct * st["ctr_hr"]
                per_cls_curves[c].append((efpr, st["tpr"]))

    active_classes = [c for c in class_names if per_cls_curves[c]]
    if not active_classes:
        return 0.0

    # Monotonic upper-envelope step interpolation over dense eFPR grid
    grid = np.linspace(0.0, float(max_efpr), 201)
    class_tprs = np.zeros((len(active_classes), len(grid)), dtype=np.float64)

    for i, c in enumerate(active_classes):
        pts = sorted(per_cls_curves[c], key=lambda x: (x[0], x[1]))
        efprs = np.array([p[0] for p in pts], dtype=np.float64)
        tprs = np.array([p[1] for p in pts], dtype=np.float64)
        # Running max envelope
        tprs_env = np.maximum.accumulate(tprs)
        for j, g in enumerate(grid):
            valid = efprs <= g
            class_tprs[i, j] = float(np.max(tprs_env[valid])) if np.any(valid) else 0.0

    mean_tpr = np.mean(class_tprs, axis=0)
    std_tpr = np.std(class_tprs, axis=0) if len(active_classes) > 1 else np.zeros_like(mean_tpr)
    eff_tpr = np.clip(mean_tpr - float(alpha_st) * std_tpr, 0.0, 1.0)

    area = float(np.trapezoid(eff_tpr, grid) if hasattr(np, "trapezoid") else np.trapz(eff_tpr, grid))
    return round(float(np.clip(area / float(max_efpr), 0.0, 1.0)), 5)


def compute_psds1(
    predictions_by_threshold: Sequence[Mapping[str, Sequence[Mapping[str, Any]]]],
    ground_truth_events: Mapping[str, Sequence[Mapping[str, Any]]],
    clip_durations: Mapping[str, float],
    class_names: Sequence[str] = SED_CLASSES,
) -> float:
    """PSDS-1 (strict localization): DTC=0.7, GTC=0.7, alpha_ct=0.0, alpha_st=1.0."""
    return compute_psds(
        predictions_by_threshold, ground_truth_events, clip_durations,
        class_names=class_names, dtc_threshold=0.7, gtc_threshold=0.7,
        cttc_threshold=0.3, alpha_ct=0.0, alpha_st=1.0, max_efpr=100.0,
    )


def compute_psds2(
    predictions_by_threshold: Sequence[Mapping[str, Sequence[Mapping[str, Any]]]],
    ground_truth_events: Mapping[str, Sequence[Mapping[str, Any]]],
    clip_durations: Mapping[str, float],
    class_names: Sequence[str] = SED_CLASSES,
) -> float:
    """PSDS-2 (class presence / cross-trigger): DTC=0.1, GTC=0.1, CTTC=0.3, alpha_ct=0.5."""
    return compute_psds(
        predictions_by_threshold, ground_truth_events, clip_durations,
        class_names=class_names, dtc_threshold=0.1, gtc_threshold=0.1,
        cttc_threshold=0.3, alpha_ct=0.5, alpha_st=1.0, max_efpr=100.0,
    )


def compute_psds_from_frame_probs(
    probs_by_clip: Mapping[str, np.ndarray],
    ground_truth_events: Mapping[str, Sequence[Mapping[str, Any]]],
    clip_durations: Mapping[str, float],
    class_names: Sequence[str] = SED_CLASSES,
    fps: float = 75.0,
    thresholds: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    median_window_sec: float = 0.35,
    min_duration_sec: float = 0.20,
) -> Dict[str, float]:
    """Sweeps operating thresholds over 75 Hz frame probability arrays to compute PSDS-1/2."""
    preds_sweep: List[Dict[str, List[Dict[str, Any]]]] = []
    for thr in thresholds:
        pp = SEDPostProcessor(
            class_labels=class_names,
            fps=fps,
            onset_thr=float(thr),
            offset_thr=max(0.05, float(thr) * 0.6),
            median_window_sec=median_window_sec,
            min_duration_sec=min_duration_sec,
        )
        by_clip = {cid: pp.process(p) for cid, p in probs_by_clip.items()}
        preds_sweep.append(by_clip)

    return {
        "psds1": compute_psds1(preds_sweep, ground_truth_events, clip_durations, class_names=class_names),
        "psds2": compute_psds2(preds_sweep, ground_truth_events, clip_durations, class_names=class_names),
    }


def evaluate_cached_checkpoint(
    checkpoint_path: str,
    cache_manifest_path: str,
    extra_cache_manifests: Optional[Sequence[str]] = None,
    split: str = "test",
    device: Optional[str] = None,
    report_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluates a trained DualResolutionFusionSED checkpoint across one or more cached splits."""
    import gc
    import torch
    from features.extract_embeddings import resolve_device
    from models.fusion_sed import DualResolutionFusionSED

    dev = resolve_device(device)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = list(ckpt.get("classes", SED_CLASSES))
    model = DualResolutionFusionSED(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    all_manifests = [cache_manifest_path] + list(extra_cache_manifests or [])
    clip_probs: List[np.ndarray] = []
    clip_true: List[np.ndarray] = []
    clip_mask: List[np.ndarray] = []
    sources: List[str] = []
    frame_probs_map: Dict[str, np.ndarray] = {}
    gt_events_map: Dict[str, List[Dict[str, Any]]] = {}
    durations_map: Dict[str, float] = {}
    fps = 75.0

    with torch.no_grad():
        for mp in all_manifests:
            with open(mp, "r", encoding="utf-8") as f:
                cache_meta = json.load(f)
            shard_paths = cache_meta.get("shards", {}).get(split, [])
            fps = float(cache_meta.get("target_fps", fps))
            duration_sec = float(cache_meta.get("duration_sec", 10.0))

            for sp in shard_paths:
                items = torch.load(sp, weights_only=False)
                for item in items:
                    mert = item["mert"].float().unsqueeze(0).to(dev)
                    beats = item["beats"].float().unsqueeze(0).to(dev) if ("beats" in item and model.use_beats) else None
                    cqt = item["cqt_hpss"].float().unsqueeze(0).to(dev) if ("cqt_hpss" in item and model.use_cqt_hpss) else None

                    out = model(mert, beats=beats, cqt_hpss=cqt)
                    cp = torch.sigmoid(out["clip_logits"]).squeeze(0).cpu().numpy()
                    fp = torch.sigmoid(out["frame_logits"]).squeeze(0).cpu().numpy()

                    clip_probs.append(cp)
                    clip_true.append(item["clip_labels"].numpy())
                    clip_mask.append(item["label_mask"].numpy())
                    sources.append(str(item.get("source_dataset", "unknown")))

                    if item.get("frame_events"):
                        cid = str(item["clip_id"])
                        frame_probs_map[cid] = fp
                        gt_events_map[cid] = list(item["frame_events"])
                        durations_map[cid] = duration_sec
                del items
                gc.collect()

    if not clip_probs:
        return {"error": f"No cached samples found for split='{split}'."}

    yp = np.vstack(clip_probs)
    yt = np.vstack(clip_true)
    ym = np.vstack(clip_mask)
    src_arr = np.array(sources)

    report: Dict[str, Any] = {
        "checkpoint": checkpoint_path,
        "split": split,
        "overall": compute_clip_metrics(yt, yp, ym, class_names=class_names),
        "high_risk_confusions": compute_high_risk_confusions(yt, yp, ym, class_names=class_names),
        "by_source": {},
    }

    for src in sorted(set(sources)):
        idx = src_arr == src
        report["by_source"][src] = compute_clip_metrics(yt[idx], yp[idx], ym[idx], class_names=class_names)

    if frame_probs_map:
        report["event_psds"] = compute_psds_from_frame_probs(
            frame_probs_map, gt_events_map, durations_map, class_names=class_names, fps=fps
        )

    if report_out:
        Path(report_out).parent.mkdir(parents=True, exist_ok=True)
        with open(report_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Fusion SED model (mAP, Macro-F1, PSDS, high-risk confusions)")
    parser.add_argument("--checkpoint", type=str, default="models/fusion_sed_best.pt", help="SED checkpoint path")
    parser.add_argument("--cache-manifest", type=str, default=None, help="Path to cache_manifest.json")
    parser.add_argument("--extra-cache-manifest", type=str, nargs="*", default=None, help="Optional extra test cache manifests (e.g. OpenMIC)")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Split to evaluate")
    parser.add_argument("--device", type=str, default=None, help="mps | cuda | cpu")
    parser.add_argument("--output", type=str, default="reports/sed/eval_report.json", help="Output JSON report path")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"[eval] Checkpoint not found at {args.checkpoint}. Train with src/train_sed.py first.")
        return
    if not args.cache_manifest or not os.path.exists(args.cache_manifest):
        print("[eval] Please pass a valid --cache-manifest path to run evaluation.")
        return

    report = evaluate_cached_checkpoint(
        checkpoint_path=args.checkpoint,
        cache_manifest_path=args.cache_manifest,
        extra_cache_manifests=args.extra_cache_manifest,
        split=args.split,
        device=args.device,
        report_out=args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
