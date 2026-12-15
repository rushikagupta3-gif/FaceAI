"""Dataset loaders for FaceVitals AI (Person 2 / Team 2, task P2-1, feature F8).

Both loaders return a list of records in ONE standard format:

    {
        "video_id":  str,    # unique id, e.g. "ubfc_subject1" or "pure_01-02"
        "dataset":   str,    # "UBFC-rPPG" or "PURE"
        "condition": str,    # recording condition (see CONDITIONS below)
        "video_path": str,   # a video file (UBFC) or a folder of PNG frames (PURE)
        "fps":       float,  # frame rate of the recording
        "ref_bpm":   float,  # reference pulse rate over the recording (see _ubfc_ref_bpm)
    }

See docs/data_dictionary.md for a full description of every field.

Expected folder layout (datasets are never committed, see .gitignore):

    data/raw/UBFC-rPPG/
        subject1/vid.avi
        subject1/ground_truth.txt      # DATASET_2 format
        ...                            # (DATASET_1 "gtdump.xmp" is also supported)
    data/raw/PURE/
        01-01/01-01.json               # pulse oximeter readings
        01-01/01-01/Image*.png         # frames (one level of nesting is optional)
        ...
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Iterable

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RAW = os.path.join(HERE, "raw")

UBFC_FPS_DEFAULT = 30.0
PURE_FPS = 30.0

# PURE session number (the "YY" in "XX-YY") -> recording condition.
PURE_CONDITIONS = {
    "01": "steady",
    "02": "talking",
    "03": "slow_translation",
    "04": "fast_translation",
    "05": "small_rotation",
    "06": "medium_rotation",
}

# Coarse grouping used for the "still versus moving heads" analysis (F11).
STILL_CONDITIONS = {"steady"}
CONDITIONS = ["steady", "talking", "slow_translation", "fast_translation",
              "small_rotation", "medium_rotation", "ubfc_default"]

# Physiologically plausible pulse range; readings outside it are sensor glitches.
MIN_BPM, MAX_BPM = 30.0, 240.0

RECORD_FIELDS = ["video_id", "dataset", "condition", "video_path", "fps", "ref_bpm"]


def _clean_mean(values: Iterable[float]) -> float:
    """Average of plausible pulse readings; NaN if none are usable."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr) & (arr >= MIN_BPM) & (arr <= MAX_BPM)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _video_fps(path: str, default: float) -> float:
    """Read the frame rate from the video file, falling back to a default."""
    try:
        import cv2  # imported lazily so loaders work without OpenCV for testing

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and fps > 0:
            return float(fps)
    except Exception:
        pass
    return default


def _subject_sort_key(name: str):
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 10**9, name)


# --------------------------------------------------------------------------- #
# UBFC-rPPG
# --------------------------------------------------------------------------- #

def _ppg_bpm(ppg, times_s) -> float:
    """Pulse rate of the contact PPG waveform: its strongest rhythm over the recording.

    Uses the same band-pass filter and spectrum as the video estimate
    (``pipeline.bpm``), which is the usual way to score rPPG on UBFC (for example the
    rPPG-Toolbox). The oximeter's own heart-rate column is a running value that
    drifts during the recording and drops to near 0 when the finger clip slips, so
    its average can differ from the dominant rhythm by several BPM.
    """
    from pipeline import bpm as bpm_mod  # imported lazily: loaders work without the pipeline

    ppg = np.asarray(ppg, dtype=float)
    times_s = np.asarray(times_s, dtype=float)
    if ppg.size < 100 or times_s.size != ppg.size or times_s[-1] <= times_s[0]:
        return float("nan")
    fs = (times_s.size - 1) / (times_s[-1] - times_s[0])
    return float(bpm_mod.estimate(bpm_mod.clean(ppg, fs), fs).bpm)


def _ubfc_ref_bpm(subject_dir: str) -> float:
    """Reference BPM for one UBFC subject, from the contact PPG waveform.

    DATASET_2 ``ground_truth.txt``: three whitespace-separated rows -
        row 0: PPG waveform, row 1: heart rate (BPM), row 2: timestamps (s).
    DATASET_1 ``gtdump.xmp``: comma-separated rows -
        column 0: time (ms), column 1: heart rate (BPM), column 3: PPG.
    Falls back to the mean of the heart-rate readings if the waveform is unusable.
    """
    gt2 = os.path.join(subject_dir, "ground_truth.txt")
    if os.path.exists(gt2):
        rows = [r for r in open(gt2).read().strip().splitlines() if r.strip()]
        if len(rows) >= 3:
            ref = _ppg_bpm(rows[0].split(), rows[2].split())
            if np.isfinite(ref):
                return ref
        if len(rows) >= 2:
            return _clean_mean(float(v) for v in rows[1].split())
    gt1 = os.path.join(subject_dir, "gtdump.xmp")
    if os.path.exists(gt1):
        data = np.loadtxt(gt1, delimiter=",", ndmin=2)
        if data.shape[1] >= 4:
            ref = _ppg_bpm(data[:, 3], data[:, 0] / 1000.0)
            if np.isfinite(ref):
                return ref
        return _clean_mean(data[:, 1])
    return float("nan")


def load_ubfc(root: str | None = None) -> list[dict]:
    """List every UBFC-rPPG video with its reference BPM."""
    root = root or os.path.join(DEFAULT_RAW, "UBFC-rPPG")
    if not os.path.isdir(root):
        return []
    records = []
    for name in sorted(os.listdir(root), key=_subject_sort_key):
        subject_dir = os.path.join(root, name)
        if not os.path.isdir(subject_dir):
            continue
        videos = sorted(glob.glob(os.path.join(subject_dir, "*.avi"))
                        + glob.glob(os.path.join(subject_dir, "*.mp4")))
        if not videos:
            continue
        ref = _ubfc_ref_bpm(subject_dir)
        if not np.isfinite(ref):
            print(f"[load_ubfc] skipping {name}: no usable ground truth")
            continue
        records.append({
            "video_id": f"ubfc_{name}",
            "dataset": "UBFC-rPPG",
            "condition": "ubfc_default",
            "video_path": videos[0],
            "fps": _video_fps(videos[0], UBFC_FPS_DEFAULT),
            "ref_bpm": round(ref, 2),
        })
    return records


# --------------------------------------------------------------------------- #
# PURE
# --------------------------------------------------------------------------- #

def _pure_ref_bpm(json_path: str) -> float:
    """Average ``pulseRate`` from the PURE ``/FullPackage`` oximeter stream."""
    with open(json_path) as f:
        data = json.load(f)
    package = data.get("/FullPackage", [])
    rates = [p.get("Value", {}).get("pulseRate") for p in package]
    return _clean_mean(r for r in rates if r is not None)


def _pure_frames_dir(session_dir: str, session: str) -> str | None:
    """PURE frames sit either directly in the session folder or one level down."""
    for candidate in (os.path.join(session_dir, session), session_dir):
        if glob.glob(os.path.join(candidate, "*.png")):
            return candidate
    return None


def load_pure(root: str | None = None) -> list[dict]:
    """List every PURE recording (folder of frames) with condition and reference BPM."""
    root = root or os.path.join(DEFAULT_RAW, "PURE")
    if not os.path.isdir(root):
        return []
    records = []
    for session in sorted(os.listdir(root)):
        m = re.fullmatch(r"(\d{2})-(\d{2})", session)
        session_dir = os.path.join(root, session)
        if not m or not os.path.isdir(session_dir):
            continue
        json_path = next((p for p in (os.path.join(session_dir, f"{session}.json"),
                                      os.path.join(root, f"{session}.json"))
                          if os.path.exists(p)), None)
        frames_dir = _pure_frames_dir(session_dir, session)
        if json_path is None or frames_dir is None:
            print(f"[load_pure] skipping {session}: missing json or frames")
            continue
        ref = _pure_ref_bpm(json_path)
        if not np.isfinite(ref):
            print(f"[load_pure] skipping {session}: no usable pulse readings")
            continue
        records.append({
            "video_id": f"pure_{session}",
            "dataset": "PURE",
            "condition": PURE_CONDITIONS.get(m.group(2), "unknown"),
            "video_path": frames_dir,
            "fps": PURE_FPS,
            "ref_bpm": round(ref, 2),
        })
    return records


def load_all(ubfc_root: str | None = None, pure_root: str | None = None) -> list[dict]:
    """Both datasets in one list (UBFC first)."""
    return load_ubfc(ubfc_root) + load_pure(pure_root)


if __name__ == "__main__":
    recs = load_all()
    print(f"{len(recs)} records "
          f"({sum(r['dataset'] == 'UBFC-rPPG' for r in recs)} UBFC, "
          f"{sum(r['dataset'] == 'PURE' for r in recs)} PURE)")
    for r in recs[:5]:
        print(r)
