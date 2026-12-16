"""Tests for the dataset loaders, evaluation runner and statistics (Person 2)."""

import json

import numpy as np
import pandas as pd
import pytest

from data.loaders import load_pure, load_ubfc
from evaluation import metrics, run_eval
from evaluation.placeholder import estimate_bpm as fake_estimate


def make_ubfc(root, n=3):
    for i in range(1, n + 1):
        d = root / f"subject{i}"
        d.mkdir(parents=True)
        (d / "vid.avi").write_bytes(b"x")
        hr = np.full(50, 70.0 + i)
        hr[3] = 0  # sensor glitch must be ignored
        (d / "ground_truth.txt").write_text(
            " ".join(["0.1"] * 50) + "\n" + " ".join(map(str, hr)) + "\n" + " ".join(map(str, range(50))))


def make_pure(root):
    for session, rate in [("01-01", 60), ("02-03", 80), ("03-06", 100)]:
        d = root / session / session
        d.mkdir(parents=True)
        (d / "Image1.png").write_bytes(b"x")
        json.dump({"/FullPackage": [{"Value": {"pulseRate": rate}}] * 5},
                  open(root / session / f"{session}.json", "w"))


def test_ubfc_loader_ignores_glitches(tmp_path):
    make_ubfc(tmp_path)
    recs = load_ubfc(str(tmp_path))
    assert [r["ref_bpm"] for r in recs] == [71.0, 72.0, 73.0]
    assert recs[0]["dataset"] == "UBFC-rPPG" and recs[0]["video_id"] == "ubfc_subject1"
    assert set(recs[0]) == {"video_id", "dataset", "condition", "video_path", "fps", "ref_bpm"}


def test_pure_loader_maps_conditions(tmp_path):
    make_pure(tmp_path)
    recs = {r["video_id"]: r for r in load_pure(str(tmp_path))}
    assert recs["pure_01-01"]["condition"] == "steady"
    assert recs["pure_02-03"]["condition"] == "slow_translation"
    assert recs["pure_03-06"]["condition"] == "medium_rotation"
    assert recs["pure_03-06"]["ref_bpm"] == 100.0
    assert recs["pure_01-01"]["video_path"].endswith("01-01/01-01")


def test_missing_dataset_gives_empty_list(tmp_path):
    assert load_ubfc(str(tmp_path / "nope")) == [] and load_pure(str(tmp_path / "nope")) == []


def test_accuracy_known_values():
    a = metrics.accuracy([72, 82, 62], [70, 80, 60])  # constant +2 error
    assert a["mae"] == pytest.approx(2) and a["rmse"] == pytest.approx(2)
    assert a["ba_bias"] == pytest.approx(2) and a["ba_lower"] == pytest.approx(2)
    assert a["r"] == pytest.approx(1)
    b = metrics.accuracy([70, 80, 90, 60], [72, 78, 90, 64])
    assert b["mae"] == pytest.approx((2 + 2 + 0 + 4) / 4)
    assert b["ba_upper"] > b["ba_bias"] > b["ba_lower"]


def test_accuracy_skips_missing_values():
    assert metrics.accuracy([np.nan, 70], [60, 70])["n"] == 1
    assert metrics.accuracy([], [])["n"] == 0


def run_two(tmp_path):
    make_ubfc(tmp_path / "u")
    make_pure(tmp_path / "p")
    recs = load_ubfc(str(tmp_path / "u")) + load_pure(str(tmp_path / "p"))
    out = str(tmp_path / "results.csv")
    for rid in ("run1", "run2"):
        run_eval.run(rid, recs, run_eval.METHODS, fake_estimate, out_path=out)
    return out, len(recs)


def test_runner_writes_one_row_per_video_and_method(tmp_path):
    out, n = run_two(tmp_path)
    df = metrics.load_results(out)
    assert len(df[df.run_id == "run1"]) == n * 3
    assert list(df.columns[:10]) == run_eval.COLUMNS


def test_runner_survives_a_crashing_video(tmp_path):
    make_ubfc(tmp_path / "u", n=2)
    recs = load_ubfc(str(tmp_path / "u"))

    def flaky(path, method):
        if "subject1" in path:
            raise RuntimeError("no face")
        return fake_estimate(path, method)

    out = str(tmp_path / "r.csv")
    run_eval.run("run1", recs, ["pos"], flaky, out_path=out)
    df = metrics.load_results(out)
    bad = df[df.video_id == "ubfc_subject1"].iloc[0]
    assert not bad.accepted and bad.reason.startswith("error")
    assert len(metrics.summary(df)) > 0


def test_runner_refuses_duplicate_run_id(tmp_path):
    out, _ = run_two(tmp_path)
    with pytest.raises(SystemExit):
        run_eval.run("run1", [], ["pos"], fake_estimate, out_path=out)


def test_repeatability_identical_and_different(tmp_path):
    out, _ = run_two(tmp_path)
    df = metrics.load_results(out)
    _, info = metrics.repeatability(df, "run1", "run2")
    assert info["fully_repeatable"] and info["identical_rows"] == info["rows_compared"]
    df.loc[(df.run_id == "run2").idxmax(), "est_bpm"] += 1
    _, info = metrics.repeatability(df, "run1", "run2")
    assert not info["fully_repeatable"] and info["max_bpm_diff"] == pytest.approx(1)


def test_qc_comparison_and_rejection_rate():
    df = pd.DataFrame({
        "run_id": "r", "video_id": ["a", "b", "c", "d"], "dataset": "PURE",
        "condition": "steady", "method": "pos",
        "est_bpm": [70, 70, 70, 100.0], "ref_bpm": [70, 70, 70, 70.0],
        "accepted": [True, True, True, False]})
    s = metrics.summary(df).set_index("subset")
    assert s.loc["all / no QC", "mae"] == pytest.approx(7.5)
    assert s.loc["all / QC on", "mae"] == 0
    assert s.loc["all / QC on", "rejection_rate"] == pytest.approx(0.25)


def test_condition_analysis_groups_still_and_moving():
    df = pd.DataFrame({
        "run_id": "r", "video_id": list("abc"), "dataset": "PURE", "method": "pos",
        "condition": ["steady", "talking", "small_rotation"],
        "est_bpm": [70.0, 75.0, 80.0], "ref_bpm": [70.0, 70.0, 70.0], "accepted": True})
    c = metrics.by_condition(df).set_index("condition")
    assert c.loc["ALL still", "mae"] == 0
    assert c.loc["ALL moving", "mae"] == pytest.approx(7.5)


def test_placeholder_runs_are_hidden_by_default():
    df = pd.DataFrame({"run_id": ["PLACEHOLDER-run1", "run1"]})
    assert metrics.run_ids(df) == ["run1"]
    assert metrics.run_ids(df, allow_placeholder=True) == ["PLACEHOLDER-run1", "run1"]
