"""Scanner page (Person 1 / Team 1, task P1-4, feature F7).

Upload or record a short face video and see the skin regions, the pulse wave, the
pulse rate from each method and the quality check. Opened from app/main.py's
sidebar, or on its own with:
    streamlit run app/scanner.py

Videos are deleted as soon as the colour signal has been extracted; only the
per-frame measurements are kept, for this browser session.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.browser_recorder import browser_recorder, save_frames  # noqa: E402
from pipeline.estimate import PulseResult, Signals, analyse, extract_signals  # noqa: E402
from pipeline.methods import METHODS  # noqa: E402
from pipeline.quality import QualityThresholds  # noqa: E402
from pipeline.cameras import list_cameras, preferred_camera  # noqa: E402
from pipeline.regions import check_framing, create_detector, draw_patch_map, draw_regions  # noqa: E402
from pipeline.video import VideoReadError, capture_frame, record_webcam  # noqa: E402

LABELS = {"green": "Green", "chrom": "CHROM", "pos": "POS"}
COLORS = {"green": "#2a9d8f", "chrom": "#e76f51", "pos": "#264653"}
CHECK_LABELS = {
    "face_found": ("Face found", "{:.0%} of frames", "at least {:.0%}"),
    "lighting": ("Lighting", "{:.0f} / 255", "{:.0f} to {:.0f}"),
    "movement": ("Head movement", "{:.2f} eye-widths/s", "at most {:.2f}"),
    "signal_strength": ("Signal strength", "{:.1f} dB", "at least {:.1f} dB"),
    "length": ("Recording length", "{:.0f} s", "at least {:.0f} s"),
    "face_in_frame": ("Face in picture", "{:.0%} of skin regions", "at least {:.0%}"),
    "methods_agree": ("CHROM and POS agree", "{:.1f} BPM apart", "at most {:.0f} BPM apart"),
    "exposure": ("Skin not over-exposed", "{:.0%} of skin at full brightness", "at most {:.0%}"),
}
TIPS = """
**For a good reading**
- **Sit close:** your face should fill about a third of the picture.
- **Face the light:** a window or lamp in front of you, not behind or above.
- **Keep still:** rest your elbows on the table and don't talk.
- **Record for 30 seconds:** longer recordings give a clearer pulse.
- Keep your **forehead uncovered** (hair pushed back); glasses off if you can.
"""
WORK_DIR = Path(tempfile.gettempdir()) / "facevitals"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
PREVIEW_WIDTH = 480
LOW_FPS = 27  # webcams record at 30 fps; slower usually means too little light


def _webcam_available() -> bool:
    """True when the app runs on the user's own computer.

    On a hosted server, OpenCV would open the server's camera, not the visitor's, so
    recording is only offered locally. Set FACEVITALS_WEBCAM=1 or 0 to override.
    """
    override = os.environ.get("FACEVITALS_WEBCAM")
    if override is not None:
        return override == "1"
    try:
        host = urlparse(st.context.url).hostname or ""
    except Exception:
        host = st.context.headers.get("Host", "").split(":")[0]
    return host in LOCAL_HOSTS


def _measure(video_path: Path, source_id: str, detector: str) -> None:
    """Extract the colour signal, keep it for this session and delete the video."""
    try:
        with st.spinner("Finding the face in each frame..."):
            signals = extract_signals(video_path, detector=detector)
        st.session_state["signals"] = signals
        st.session_state["source_id"] = source_id
    except (VideoReadError, RuntimeError, ValueError) as exc:
        st.session_state.pop("signals", None)
        st.error(f"Could not read the video: {exc}")
    finally:
        video_path.unlink(missing_ok=True)


def _preview(frame_bgr: np.ndarray) -> np.ndarray:
    """Small, mirrored live view with an oval showing where to put the face."""
    height, width = frame_bgr.shape[:2]
    scale = PREVIEW_WIDTH / width
    small = cv2.flip(cv2.resize(frame_bgr, None, fx=scale, fy=scale), 1)
    h, w = small.shape[:2]
    cv2.ellipse(
        small,
        (w // 2, int(h * 0.48)),
        (int(w * 0.17), int(h * 0.34)),
        0,
        0,
        360,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def _laptop_camera() -> int:
    """The computer's own webcam, never a phone offered nearby (Continuity Camera)."""
    return preferred_camera(list_cameras())


def _record_tab(detector: str) -> None:
    camera = _laptop_camera()
    st.markdown("**1. Check your position**")
    if st.button("Check camera"):
        try:
            frame = capture_frame(int(camera))
        except VideoReadError as exc:
            st.error(str(exc))
        else:
            face = create_detector(detector)
            try:
                framing = check_framing(frame, face.detect(frame, 0))
            finally:
                face.close()
            shown = cv2.flip(draw_regions(frame, framing.regions), 1)
            (st.success if framing.ok else st.warning)(framing.message)
            st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), width=PREVIEW_WIDTH)

    st.markdown("**2. Record**")
    seconds = st.slider("Length (seconds)", 15, 30, 30)
    if st.button("Start recording", type="primary"):
        live = st.empty()
        progress = st.progress(0.0, text="Recording... keep your face inside the oval")
        count = {"n": 0}

        def show(frame: np.ndarray) -> None:
            count["n"] += 1
            if count["n"] % 3 == 0:  # every third frame keeps the frame rate up
                live.image(_preview(frame), width=PREVIEW_WIDTH)

        WORK_DIR.mkdir(parents=True, exist_ok=True)
        out = WORK_DIR / f"recording_{uuid.uuid4().hex}.avi"
        try:
            out = record_webcam(
                out,
                seconds=seconds,
                device=int(camera),
                on_frame=show,
                on_progress=lambda p: progress.progress(
                    p, text="Recording... keep your face inside the oval"
                ),
            )
        except VideoReadError as exc:
            live.empty()
            progress.empty()
            out.unlink(missing_ok=True)
            st.error(str(exc))
            return
        live.empty()
        progress.empty()
        _measure(out, out.name, detector)
    st.caption("Recording uses the camera of the computer running the app.")


def _browser_record_tab(detector: str) -> None:
    """Record with the visitor's own camera (used when the app is hosted)."""
    recording = browser_recorder()
    st.caption(
        "Your browser records 30 seconds and sends the frames to the server to be measured. "
        "They are deleted as soon as they have been measured. Keep this tab open while recording."
    )
    if not recording or recording.get("id") == st.session_state.get("browser_recording_id"):
        return
    st.session_state["browser_recording_id"] = recording.get("id")
    folder = WORK_DIR / f"browser_{uuid.uuid4().hex}"
    try:
        fps = save_frames(recording, folder)
        with st.spinner("Finding the face in each frame..."):
            signals = extract_signals(folder, fps=fps, detector=detector)
        st.session_state["signals"] = signals
        st.session_state["source_id"] = folder.name
    except (VideoReadError, RuntimeError, ValueError) as exc:
        st.session_state.pop("signals", None)
        st.error(f"Could not read the recording: {exc}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _upload_tab(detector: str) -> None:
    upload = st.file_uploader("Face video, 20 to 30 seconds", type=["mp4", "mov", "avi", "mkv", "m4v"])
    st.caption("The video is deleted as soon as it has been measured; it is never stored.")
    if upload is not None and upload.file_id != st.session_state.get("source_id"):
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        path = WORK_DIR / f"upload_{uuid.uuid4().hex}{Path(upload.name).suffix.lower()}"
        path.write_bytes(upload.getbuffer())
        _measure(path, upload.file_id, detector)


def _wave_fig(result: PulseResult) -> go.Figure:
    t = np.arange(len(result.wave)) / result.fps
    fig = go.Figure(
        go.Scatter(x=t, y=result.wave, mode="lines", line=dict(color=COLORS[result.method], width=1.5))
    )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=30, b=10),
        title=f"Pulse wave ({LABELS[result.method]})",
        xaxis_title="Time (s)",
        yaxis_title="Filtered signal",
    )
    return fig


def _spectrum_fig(results: dict[str, PulseResult]) -> go.Figure:
    fig = go.Figure()
    for method, r in results.items():
        if r.freqs.size == 0:
            continue
        power = r.power / r.power.max()
        fig.add_trace(
            go.Scatter(
                x=r.freqs * 60, y=power, mode="lines", name=LABELS[method], line=dict(color=COLORS[method])
            )
        )
        fig.add_vline(x=r.bpm, line_dash="dot", line_color=COLORS[method])
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=30, b=10),
        title="Frequency content: the peak is the pulse rate",
        xaxis_title="Beats per minute",
        yaxis_title="Relative power",
        legend=dict(orientation="h", y=-0.3),
    )
    return fig


def _colour_fig(signals: Signals) -> go.Figure:
    t = np.arange(signals.n_frames) / signals.fps
    fig = go.Figure()
    for i, (name, colour) in enumerate([("Red", "#d62828"), ("Green", "#2a9d8f"), ("Blue", "#1d3557")]):
        channel = signals.rgb[:, i]
        fig.add_trace(
            go.Scatter(
                x=t,
                y=channel / np.nanmean(channel),
                mode="lines",
                name=name,
                line=dict(color=colour, width=1),
            )
        )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=30, b=10),
        title="Mean skin colour per frame (relative to its average)",
        xaxis_title="Time (s)",
        yaxis_title="Relative level",
        legend=dict(orientation="h", y=-0.3),
    )
    return fig


def _quality_table(result: PulseResult, t: QualityThresholds) -> list[dict]:
    limits = {
        "face_found": (t.min_face_ratio,),
        "lighting": (t.min_brightness, t.max_brightness),
        "movement": (t.max_movement,),
        "signal_strength": (t.min_snr_db,),
        "length": (t.min_duration_s,),
        "face_in_frame": (t.min_face_in_frame,),
        "methods_agree": (t.max_method_spread_bpm,),
        "exposure": (t.max_clipped,),
    }
    rows = []
    for check in result.quality.checks:
        label, value_fmt, limit_fmt = CHECK_LABELS[check.name]
        value = value_fmt.format(check.value) if np.isfinite(check.value) else "—"
        rows.append(
            {
                "Check": label,
                "Measured": value,
                "Limit": limit_fmt.format(*limits[check.name]),
                "Result": "Pass" if check.passed else "Fail",
            }
        )
    return rows


def _show_results(signals: Signals, quality_check: bool) -> None:
    thresholds = QualityThresholds()
    results = {m: analyse(signals, m, quality_check=quality_check, thresholds=thresholds) for m in METHODS}
    main = results["pos"]

    st.subheader("Result")
    if np.isnan(main.bpm):
        st.error(f"No pulse rate: {main.reason}. Please record again.")
        return
    if main.accepted:
        st.success(
            f"Estimated pulse rate: **{main.bpm:.0f} BPM** (POS method). "
            f"Quality score {main.quality.score:.2f}."
        )
    else:
        st.warning(
            f"Reading rejected: {main.reason}. Please record again; see the tips "
            f"above. (The estimate would have been {main.bpm:.0f} BPM.)"
        )
        if signals.fps < LOW_FPS:
            st.info(
                f"The camera recorded only {signals.fps:.0f} frames per second. Webcams slow "
                "down when the room is too dark, which makes the picture grainy and hides the "
                "pulse. Turn on more light in front of you (a lamp or a window) and try again."
            )

    cols = st.columns(len(results))
    for col, (method, r) in zip(cols, results.items(), strict=True):
        col.metric(LABELS[method], f"{r.bpm:.1f} BPM", help=f"Signal-to-noise ratio {r.snr_db:.1f} dB")
    st.caption(
        f"{signals.n_frames} frames at {signals.fps:.1f} fps "
        f"({signals.duration_s:.1f} s); face detector: {signals.detector}."
    )

    left, right = st.columns([1, 1])
    with left:
        if signals.preview_frame is not None:
            preview = draw_patch_map(signals.preview_frame, signals.preview_regions, main.patch_weights)
            st.image(
                cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                caption="Skin patches measured. Bright green patches carried a clear pulse; "
                "dark ones (shadow, hair, glasses) counted for little.",
                width="stretch",
            )
        st.markdown("**Quality check** (POS)")
        st.dataframe(_quality_table(main, thresholds), hide_index=True, width="stretch")
    with right:
        shown = st.radio(
            "Pulse wave to show", list(results), index=2, horizontal=True, format_func=LABELS.get
        )
        st.plotly_chart(_wave_fig(results[shown]), width="stretch")
        st.plotly_chart(_spectrum_fig(results), width="stretch")

    with st.expander("How it works"):
        st.markdown(
            "1. The face is found in every frame and three skin patches are tracked: the "
            "forehead and both cheeks.\n"
            "2. Each heartbeat changes the skin's colour very slightly. The average colour "
            "of each patch is recorded for every frame (chart below shows all patches together).\n"
            "3. **Green**, **CHROM** and **POS** each turn that colour change into a pulse "
            "wave. CHROM and POS combine all three colour channels to cancel out lighting "
            "changes and movement.\n"
            "4. The patches are split into a grid of 24 small squares, and each square gives "
            "its own pulse wave. Squares with a clearer pulse count for more, so a shadow, "
            "hair or a glasses frame only spoils the squares it covers.\n"
            "5. The strongest rhythm between 42 and 240 beats per minute is the pulse rate.\n"
            "6. The quality check rejects recordings that are too dark, too shaky, too short, "
            "partly out of the picture, or where CHROM and POS disagree."
        )
        st.plotly_chart(_colour_fig(signals), width="stretch")


def render():
    st.title("FaceVitals AI — Pulse scanner")
    st.caption(
        "Estimates pulse rate from a short face video. Research prototype: "
        "**not a medical or diagnostic tool**, and one recording is not validation. "
        "See the Results page for accuracy on public datasets."
    )

    with st.sidebar.expander("Scanner settings"):
        detector = st.selectbox(
            "Face detector",
            ["auto", "mediapipe", "haar"],
            help="auto uses MediaPipe and falls back to OpenCV's Haar "
            "detector if the MediaPipe model is unavailable. "
            "Applies to the next video.",
        )
        quality_check = st.toggle("Reject poor recordings", value=True)

    st.info(TIPS)
    if _webcam_available():
        record_tab, upload_tab = st.tabs(["Record with webcam", "Upload a video"])
        with record_tab:
            _record_tab(detector)
        with upload_tab:
            _upload_tab(detector)
    else:
        record_tab, upload_tab = st.tabs(["Record with webcam", "Upload a video"])
        with record_tab:
            _browser_record_tab(detector)
        with upload_tab:
            _upload_tab(detector)

    signals = st.session_state.get("signals")
    if signals is None:
        return
    _show_results(signals, quality_check)


if __name__ == "__main__":
    st.set_page_config(page_title="FaceVitals AI — Scanner", layout="wide")
    render()
