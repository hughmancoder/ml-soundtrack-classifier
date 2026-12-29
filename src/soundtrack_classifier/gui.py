import os
import shutil
import subprocess
import sys
import tempfile

# Prevent Python from shadowing standard library 'ast' module with soundtrack_classifier/ast
_current_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0]) == _current_dir:
    sys.path.pop(0)

_src_dir = os.path.abspath(os.path.join(_current_dir, ".."))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

import torch  # noqa: E402
import yaml  # noqa: E402

try:
    import gradio.component_meta
    gradio.component_meta.create_or_modify_pyi = lambda *args, **kwargs: None
    import gradio.blocks_events
    gradio.blocks_events.create_or_modify_pyi = lambda *args, **kwargs: None
except Exception:
    pass
import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from models.sed_inference import run_sed_inference  # noqa: E402


def get_base_dir():
    """Returns the base directory of the project, handling PyInstaller frozen execution."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_config(config_path="config/config.yaml"):
    base_dir = get_base_dir()
    full_path = os.path.join(base_dir, config_path) if not os.path.isabs(config_path) else config_path
    if not os.path.exists(full_path) and os.path.exists(config_path):
        full_path = config_path

    with open(full_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if "paths" in config and "models_dir" in config["paths"]:
        if not os.path.isabs(config["paths"]["models_dir"]):
            config["paths"]["models_dir"] = os.path.join(base_dir, config["paths"]["models_dir"])

    return config


class GUISettings:
    """Configuration settings for the Gradio interface, backed by config.yaml."""
    _cfg = load_config()
    _sed_cfg = _cfg.get("sed", {})
    _sed_post = _sed_cfg.get("postprocess", {})
    _sed_sep = _sed_cfg.get("separation", {})
    _sed_mix = _sed_cfg.get("mixer", {})

    SERVER_PORT = 7860
    SERVER_NAME = "127.0.0.1"
    SHARE_PUBLIC = False

    MODEL_TYPES = ["Fusion SED (MERT/CultureMERT + BiGRU)"]
    DEFAULT_MODEL_TYPE = MODEL_TYPES[0]

    # Inference Tuning (Fusion SED - 75 Hz Dual-Resolution)
    SED_WINDOW_SEC = float(_sed_post.get("window_sec", _sed_mix.get("duration_sec", 10.0)))
    SED_HOP_SEC = float(_sed_post.get("hop_sec", 5.0))
    SED_FPS = float(_sed_post.get("fps", 75.0))
    SED_ONSET_THR = float(_sed_post.get("default_onset_thr", 0.55))
    SED_OFFSET_THR = float(_sed_post.get("default_offset_thr", 0.30))
    SED_MEDIAN_SEC = float(_sed_post.get("median_window_sec", 0.35))
    SED_MIN_DUR_SEC = float(_sed_post.get("min_duration_sec", 0.25))
    SED_MERGE_GAP_SEC = float(_sed_post.get("merge_gap_sec", 0.15))
    SED_STEM_MIX_RATIO = float(_sed_sep.get("stem_mix_ratio", 0.85))
    SED_ISOLATE_STEMS = bool(_sed_sep.get("enabled", True))
    SED_INCLUDE_NONMUSIC = bool(_sed_post.get("include_nonmusic", True))

    # UI Layout
    TABLE_ROW_COUNT = 10


DEFAULT_PRESET = "Full film (default)"

PRESETS = {
    "Full film (default)": {
        "isolate_stems": GUISettings.SED_ISOLATE_STEMS,
        "stem_mix_ratio": GUISettings.SED_STEM_MIX_RATIO,
        "onset_thr": GUISettings.SED_ONSET_THR,
        "offset_thr": GUISettings.SED_OFFSET_THR,
        "min_duration": GUISettings.SED_MIN_DUR_SEC,
        "median_filter": GUISettings.SED_MEDIAN_SEC,
        "window_sec": GUISettings.SED_WINDOW_SEC,
        "hop_sec": GUISettings.SED_HOP_SEC,
        "include_nonmusic": GUISettings.SED_INCLUDE_NONMUSIC,
        "note": "Balanced for mixed score, speech, and sword foley.",
    },
    "Dialogue-heavy / sword fights": {
        "isolate_stems": True,
        "stem_mix_ratio": 0.90,
        "onset_thr": 0.65,
        "offset_thr": 0.35,
        "min_duration": 0.50,
        "median_filter": 0.40,
        "window_sec": 10.0,
        "hop_sec": 5.0,
        "include_nonmusic": True,
        "note": "Suppresses transient steel clangs and shouting false positives.",
    },
    "Rapid Peking opera percussion": {
        "isolate_stems": True,
        "stem_mix_ratio": 0.85,
        "onset_thr": 0.50,
        "offset_thr": 0.25,
        "min_duration": 0.20,
        "median_filter": 0.20,
        "window_sec": 10.0,
        "hop_sec": 2.5,
        "include_nonmusic": True,
        "note": "Tighter median filter and smaller hop preserve fast hits.",
    },
    "Clean music / solo excerpt": {
        "isolate_stems": False,
        "stem_mix_ratio": 0.00,
        "onset_thr": 0.45,
        "offset_thr": 0.25,
        "min_duration": 0.25,
        "median_filter": 0.25,
        "window_sec": 10.0,
        "hop_sec": 5.0,
        "include_nonmusic": False,
        "note": "Faster inference when speech and foley are absent.",
    },
}


def apply_preset(preset_name: str = DEFAULT_PRESET):
    """Return all Settings values + note markdown for a named preset."""
    cfg = PRESETS.get(preset_name) or PRESETS[DEFAULT_PRESET]
    return (
        cfg["isolate_stems"],
        cfg["stem_mix_ratio"],
        cfg["onset_thr"],
        cfg["offset_thr"],
        cfg["min_duration"],
        cfg["median_filter"],
        cfg["window_sec"],
        cfg["hop_sec"],
        cfg["include_nonmusic"],
        f"*{cfg['note']}*",
    )


def reset_settings():
    """Return default Fusion SED Settings values in exact GUI widget order."""
    return (
        GUISettings.SED_ISOLATE_STEMS,
        GUISettings.SED_STEM_MIX_RATIO,
        GUISettings.SED_ONSET_THR,
        GUISettings.SED_OFFSET_THR,
        GUISettings.SED_MIN_DUR_SEC,
        GUISettings.SED_MEDIAN_SEC,
        GUISettings.SED_WINDOW_SEC,
        GUISettings.SED_HOP_SEC,
        GUISettings.SED_INCLUDE_NONMUSIC,
    )


def reset_all_settings():
    """Reset the Preset dropdown, all Settings controls, and note to default."""
    return (DEFAULT_PRESET, *apply_preset(DEFAULT_PRESET))


def get_ffmpeg_binary():
    """Locate ffmpeg binary in bundled package, imageio_ffmpeg, system path, or homebrew paths."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if os.path.exists(ffmpeg_exe) and os.access(ffmpeg_exe, os.X_OK):
            return ffmpeg_exe
    except Exception:
        pass

    base_dir = get_base_dir()
    candidates = [
        os.path.join(base_dir, "bin", "ffmpeg"),
        os.path.join(base_dir, "ffmpeg"),
        os.path.join(os.path.dirname(sys.executable), "bin", "ffmpeg"),
        os.path.join(os.path.dirname(sys.executable), "ffmpeg"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate) and os.access(candidate, os.X_OK):
            return candidate

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    for mac_path in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"]:
        if os.path.exists(mac_path) and os.access(mac_path, os.X_OK):
            return mac_path

    return "ffmpeg"


def get_available_models():
    """List available Fusion SED model checkpoint filenames."""
    config = load_config()
    models_dir = config.get("paths", {}).get("models_dir", "models")
    if not os.path.isabs(models_dir):
        models_dir = os.path.join(get_base_dir(), models_dir)

    if not os.path.exists(models_dir):
        return []

    all_models = sorted(f for f in os.listdir(models_dir) if f.endswith(".pt"))
    sed_models = [f for f in all_models if any(k in f.lower() for k in ("sed", "fusion", "lora", "ablation_s2"))]
    return sed_models if sed_models else ["fusion_sed_best.pt"]


def get_default_model():
    """Return default Fusion SED checkpoint filename."""
    models = get_available_models()
    if not models:
        return None
    for pref in ("fusion_sed_lora_best.pt", "fusion_sed_best.pt"):
        if pref in models:
            return pref
    return models[0]


def _resolve_file_path(file_obj):
    """Normalize Gradio 3.x file wrappers (.name) and Gradio 4.x+ string paths."""
    if file_obj is None:
        return None
    if isinstance(file_obj, dict):
        return file_obj.get("path") or file_obj.get("name")
    return file_obj.name if hasattr(file_obj, "name") else str(file_obj)


def extract_audio(video_path):
    print(f"Extracting audio from {video_path}...")
    temp_dir = tempfile.gettempdir()
    wav_path = os.path.join(temp_dir, "gradio_extracted_audio.wav")
    ffmpeg_bin = get_ffmpeg_binary()
    command = [
        ffmpeg_bin, "-y", "-i", video_path, "-vn",
        "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1", wav_path,
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return wav_path


def run_gradio_inference(
    audio_path,
    model_filename=None,
    isolate_stems=False,
    stem_mix_ratio=None,
    p_high=None,
    p_low=None,
    min_duration=None,
    median_filter_sec=None,
    window_sec=None,
    hop_sec=None,
    include_nonmusic=True,
    progress=gr.Progress(),
):
    cols = ["Start Time", "End Time", "Duration", "Instrument", "Confidence"]
    empty_df = pd.DataFrame(columns=cols)
    audio_path = _resolve_file_path(audio_path)
    if not audio_path:
        return empty_df, "**Upload an audio or video file first.**"

    video_exts = (".mp4", ".mkv", ".mov", ".avi", ".m4v", ".mpeg4", ".webm", ".flv")
    if audio_path.lower().endswith(video_exts):
        progress(0.02, desc="Extracting audio stream from video container...")
        audio_path = extract_audio(audio_path)

    config = load_config()
    if not model_filename:
        model_filename = get_default_model()

    models_dir = config.get("paths", {}).get("models_dir", "models")
    model_path = os.path.join(models_dir, model_filename) if model_filename else ""
    if not os.path.exists(model_path):
        base_model_path = os.path.join(get_base_dir(), "models", model_filename) if model_filename else ""
        if os.path.exists(base_model_path):
            model_path = base_model_path

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    def format_time(sec):
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

    try:
        eff_on = float(p_high if p_high is not None else GUISettings.SED_ONSET_THR)
        eff_off = float(p_low if p_low is not None else GUISettings.SED_OFFSET_THR)
        eff_median = float(median_filter_sec if median_filter_sec is not None else GUISettings.SED_MEDIAN_SEC)
        eff_min_dur = float(min_duration if min_duration is not None else GUISettings.SED_MIN_DUR_SEC)
        eff_window = float(window_sec if window_sec is not None else GUISettings.SED_WINDOW_SEC)
        eff_hop = float(hop_sec if hop_sec is not None else GUISettings.SED_HOP_SEC)
        eff_ratio = float(stem_mix_ratio if stem_mix_ratio is not None else GUISettings.SED_STEM_MIX_RATIO)

        events = run_sed_inference(
            audio_path=audio_path,
            model_path=model_path,
            isolate_stems=isolate_stems,
            stem_mix_ratio=eff_ratio,
            window_sec=eff_window,
            hop_sec=eff_hop,
            fps=GUISettings.SED_FPS,
            onset_thr=eff_on,
            offset_thr=eff_off,
            median_window_sec=eff_median,
            min_duration_sec=eff_min_dur,
            merge_gap_sec=GUISettings.SED_MERGE_GAP_SEC,
            include_nonmusic=bool(include_nonmusic),
            device=device,
            progress_callback=lambda ratio, msg: progress(ratio, desc=msg),
            config=config,
        )

        rows = []
        for ev in events:
            conf_val = ev["confidence"]
            conf_str = f"{conf_val * 100:.1f}%" if conf_val <= 1.0 else f"{conf_val:.2f}"
            rows.append({
                "Start Time": format_time(ev["start_time"]),
                "End Time": format_time(ev["end_time"]),
                "Duration": f"{ev['duration']:.2f}s",
                "Instrument": ev["instrument"],
                "Confidence": conf_str,
            })

        df = pd.DataFrame(rows, columns=cols)
        progress(1.0, desc="Done!")

        if df.empty:
            summary_md = f"**No events detected** above onset threshold ({eff_on:.2f})"
        else:
            counts = df["Instrument"].value_counts().to_dict()
            counts_str = ", ".join(f"{k} ({v})" for k, v in counts.items())
            summary_md = f"**{len(df)} events** · {counts_str}"

        return df, summary_md

    except Exception as e:
        print(f"Error during inference: {e!s}")
        import traceback
        traceback.print_exc()
        return empty_df, f"**Error:** `{e!s}`"


def export_csv(df):
    if df is None or df.empty:
        return gr.File(value=None, visible=False)
    csv_path = os.path.join(tempfile.gettempdir(), "extracted_events.csv")
    df.to_csv(csv_path, index=False)
    return gr.File(value=csv_path, visible=True)


CUSTOM_CSS = """
footer { display: none !important; }
body, .gradio-container {
    background: #ffffff !important;
    color: #111111 !important;
}
.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    padding: 32px 28px 48px !important;
}
#app-header {
    border-bottom: 1px solid #e5e5e5 !important;
    padding: 0 0 14px 0 !important;
    margin: 0 0 14px 0 !important;
    background: transparent !important;
}
#app-header > div,
#app-header .prose {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
#app-header h1 {
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    color: #111111 !important;
    margin: 0 !important;
}
#media-row {
    gap: 14px !important;
}
#action-row {
    gap: 12px !important;
}
#status-bar {
    border-top: 1px solid #e5e5e5 !important;
    padding: 16px 0 4px 0 !important;
    margin: 8px 0 0 0 !important;
    background: transparent !important;
}
#status-bar > div,
#status-bar .prose {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
#status-bar p {
    font-size: 0.92rem !important;
    color: #111111 !important;
    margin: 0 !important;
}
.gradio-container button.primary {
    background: #111111 !important;
    color: #ffffff !important;
    border: 1px solid #111111 !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}
.gradio-container button.primary:hover {
    background: #262626 !important;
    border-color: #262626 !important;
}
.gradio-container button.secondary {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #d4d4d4 !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}
.gradio-container button.secondary:hover {
    background: #f5f5f5 !important;
    border-color: #111111 !important;
}
.gradio-container input[type="range"],
.gradio-container input[type="checkbox"] {
    accent-color: #111111 !important;
}
#settings-accordion .head {
    white-space: nowrap !important;
}
#settings-accordion .head label,
#settings-accordion .head label > span {
    white-space: nowrap !important;
}
#preset-note {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 0 4px 0 !important;
    margin: -4px 0 4px 0 !important;
}
#preset-note > div,
#preset-note .prose {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
#preset-note p {
    font-size: 0.82rem !important;
    color: #737373 !important;
    margin: 0 !important;
}
#events-table table {
    width: 100% !important;
    border-collapse: collapse !important;
    font-variant-numeric: tabular-nums !important;
    font-size: 0.85rem !important;
}
#events-table table thead th {
    background: #fafafa !important;
    color: #111111 !important;
    font-weight: 600 !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    border-bottom: 1px solid #d4d4d4 !important;
    padding: 10px 12px !important;
}
#events-table table tbody tr:nth-child(even) {
    background: #fafafa !important;
}
#events-table table tbody tr:nth-child(odd) {
    background: #ffffff !important;
}
#events-table table td {
    color: #111111 !important;
    border-bottom: 1px solid #ececec !important;
    padding: 8px 12px !important;
}
"""


def _build_theme():
    return gr.themes.Monochrome(
        radius_size=gr.themes.sizes.radius_sm,
        spacing_size=gr.themes.sizes.spacing_sm,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "Consolas", "monospace"],
    ).set(
        body_background_fill="#ffffff",
        body_text_color="#111111",
        background_fill_primary="#ffffff",
        background_fill_secondary="#fafafa",
        block_background_fill="#ffffff",
        block_border_color="#e5e5e5",
        block_label_background_fill="#ffffff",
        block_label_border_color="#e5e5e5",
        block_label_text_color="#525252",
        block_title_text_color="#111111",
        button_primary_background_fill="#111111",
        button_primary_background_fill_hover="#262626",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_hover="#f5f5f5",
        button_secondary_text_color="#111111",
        button_secondary_border_color="#d4d4d4",
        border_color_primary="#e5e5e5",
        border_color_accent="#111111",
        input_background_fill="#ffffff",
        input_border_color="#d4d4d4",
        slider_color="#111111",
        checkbox_background_color_selected="#111111",
        checkbox_border_color_selected="#111111",
    )


def create_app():
    initial_models = get_available_models()
    initial_default = get_default_model()

    with gr.Blocks(title="ML Soundtrack Classifier", theme=_build_theme(), css=CUSTOM_CSS) as app:
        gr.Markdown("# ML Soundtrack Classifier", elem_id="app-header")

        model_dropdown = gr.Dropdown(
            choices=initial_models,
            value=initial_default,
            label="Checkpoint",
            elem_id="checkpoint-select",
        )

        with gr.Row(equal_height=True, elem_id="media-row"):
            audio_input = gr.File(
                file_types=["audio", "video", ".wav", ".mp3", ".flac", ".mp4", ".m4v", ".mov"],
                label="Audio / Video",
            )
            audio_player = gr.Audio(label="Preview", interactive=False)

        with gr.Accordion("Settings", open=False, elem_id="settings-accordion"):
            preset_dropdown = gr.Dropdown(
                choices=list(PRESETS.keys()),
                value=DEFAULT_PRESET,
                label="Preset",
                interactive=True,
                elem_id="preset-select",
            )
            preset_note = gr.Markdown(
                f"*{PRESETS[DEFAULT_PRESET]['note']}*",
                elem_id="preset-note",
            )
            with gr.Row():
                isolate_stems_cb = gr.Checkbox(
                    value=GUISettings.SED_ISOLATE_STEMS,
                    label="Isolate Music Stem",
                )
                include_nonmusic_cb = gr.Checkbox(
                    value=GUISettings.SED_INCLUDE_NONMUSIC,
                    label="Include Non-Music / Dialogue",
                )
            stem_mix_ratio_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=GUISettings.SED_STEM_MIX_RATIO,
                step=0.05,
                label="Stem Blend",
            )
            with gr.Row():
                p_high_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.95,
                    value=GUISettings.SED_ONSET_THR,
                    step=0.05,
                    label="Onset Threshold",
                )
                p_low_slider = gr.Slider(
                    minimum=0.05,
                    maximum=0.90,
                    value=GUISettings.SED_OFFSET_THR,
                    step=0.05,
                    label="Offset Threshold",
                )
            with gr.Row():
                min_duration_slider = gr.Slider(
                    minimum=0.1,
                    maximum=5.0,
                    value=GUISettings.SED_MIN_DUR_SEC,
                    step=0.05,
                    label="Min Duration (s)",
                )
                median_filter_slider = gr.Slider(
                    minimum=0.0,
                    maximum=5.0,
                    value=GUISettings.SED_MEDIAN_SEC,
                    step=0.05,
                    label="Median Filter (s)",
                )
            with gr.Row():
                window_sec_slider = gr.Slider(
                    minimum=1.0,
                    maximum=15.0,
                    value=GUISettings.SED_WINDOW_SEC,
                    step=0.5,
                    label="Window (s)",
                )
                hop_sec_slider = gr.Slider(
                    minimum=0.1,
                    maximum=10.0,
                    value=GUISettings.SED_HOP_SEC,
                    step=0.1,
                    label="Hop (s)",
                )
            reset_btn = gr.Button("Reset to Defaults", variant="secondary", size="sm")

        with gr.Row(elem_id="action-row"):
            infer_btn = gr.Button("Run Inference", variant="primary", scale=3)
            export_btn = gr.Button("Export CSV", variant="secondary", scale=1)

        csv_download = gr.File(label="Download CSV", interactive=False, visible=False)

        status_markdown = gr.Markdown("**Ready**", elem_id="status-bar")
        results_table = gr.Dataframe(
            headers=["Start Time", "End Time", "Duration", "Instrument", "Confidence"],
            label="Events",
            interactive=False,
            wrap=True,
            row_count=(GUISettings.TABLE_ROW_COUNT, "dynamic"),
            elem_id="events-table",
        )

        def load_audio(file_path):
            file_path = _resolve_file_path(file_path)
            if not file_path:
                return None
            video_exts = (".mp4", ".mkv", ".mov", ".avi", ".m4v", ".mpeg4", ".webm", ".flv")
            if file_path.lower().endswith(video_exts):
                return extract_audio(file_path)
            return file_path

        audio_input.change(
            fn=load_audio,
            inputs=audio_input,
            outputs=audio_player,
        )

        reset_btn.click(
            fn=reset_all_settings,
            inputs=[],
            outputs=[
                preset_dropdown,
                isolate_stems_cb,
                stem_mix_ratio_slider,
                p_high_slider,
                p_low_slider,
                min_duration_slider,
                median_filter_slider,
                window_sec_slider,
                hop_sec_slider,
                include_nonmusic_cb,
                preset_note,
            ],
        )

        infer_btn.click(
            fn=run_gradio_inference,
            inputs=[
                audio_input,
                model_dropdown,
                isolate_stems_cb,
                stem_mix_ratio_slider,
                p_high_slider,
                p_low_slider,
                min_duration_slider,
                median_filter_slider,
                window_sec_slider,
                hop_sec_slider,
                include_nonmusic_cb,
            ],
            outputs=[results_table, status_markdown],
        )

        export_btn.click(
            fn=export_csv,
            inputs=results_table,
            outputs=csv_download,
        )

        preset_dropdown.input(
            fn=apply_preset,
            inputs=[preset_dropdown],
            outputs=[
                isolate_stems_cb,
                stem_mix_ratio_slider,
                p_high_slider,
                p_low_slider,
                min_duration_slider,
                median_filter_slider,
                window_sec_slider,
                hop_sec_slider,
                include_nonmusic_cb,
                preset_note,
            ],
        )

    app.queue()
    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(
        share=GUISettings.SHARE_PUBLIC,
        server_name=GUISettings.SERVER_NAME,
        server_port=GUISettings.SERVER_PORT,
        inbrowser=True,
    )
