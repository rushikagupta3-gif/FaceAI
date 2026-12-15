"""The UBFC reference pulse rate comes from the contact PPG waveform."""

import numpy as np
import pytest

from data.loaders import load_ubfc


def write_subject(root, name, ppg_bpm, hr_column):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "vid.avi").write_bytes(b"")
    t = np.arange(0, 60, 1 / 30)
    ppg = np.sin(2 * np.pi * ppg_bpm / 60 * t)
    rows = [ppg, np.full_like(t, hr_column), t]
    (folder / "ground_truth.txt").write_text("\n".join(" ".join(f"{v:.6f}" for v in r) for r in rows))


def test_reference_is_the_rhythm_of_the_ppg_waveform(tmp_path):
    # The heart-rate row says 100 (a drifting running value); the waveform beats at 118.
    write_subject(tmp_path, "subject1", ppg_bpm=118.0, hr_column=100.0)
    (record,) = load_ubfc(str(tmp_path))
    assert record["ref_bpm"] == pytest.approx(118.0, abs=0.5)


def test_falls_back_to_the_heart_rate_row_without_a_waveform(tmp_path):
    folder = tmp_path / "subject2"
    folder.mkdir()
    (folder / "vid.avi").write_bytes(b"")
    (folder / "ground_truth.txt").write_text("0 0 0\n80 82 0.5")  # too short; HR row has a glitch
    (record,) = load_ubfc(str(tmp_path))
    assert record["ref_bpm"] == pytest.approx(81.0)
