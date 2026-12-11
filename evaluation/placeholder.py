"""Placeholder for Person 1's estimate_bpm() so the evaluation can be built first.

Returns the agreed result format (section 7 of the project doc) with a FAKE BPM.
It is deterministic (seeded from the path and method) so the repeatability check
can already be exercised. Never report numbers produced with it: run_eval.py
prefixes every placeholder run id with "PLACEHOLDER-".
"""

from __future__ import annotations

import hashlib

import numpy as np


def estimate_bpm(video_path: str, method: str = "pos") -> dict:
    seed = int(hashlib.sha256(f"{video_path}|{method}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(55, 110))
    score = float(rng.uniform(0, 1))
    accepted = score >= 0.3
    t = np.arange(0, 25, 1 / 30)
    wave = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * rng.standard_normal(t.size)
    return {
        "bpm": round(bpm, 2),
        "method": method,
        "quality_score": round(score, 3),
        "accepted": accepted,
        "reason": "" if accepted else "placeholder: low signal strength",
        "wave": wave.tolist(),
    }
