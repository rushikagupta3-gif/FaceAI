import pytest

from pipeline.quality import QualityThresholds, RecordingStats, assess

GOOD = RecordingStats(face_ratio=1.0, brightness=140.0, movement=0.2, duration_s=25.0)


def with_(**changes):
    return RecordingStats(**{**GOOD.__dict__, **changes})


def test_good_recording_is_accepted():
    report = assess(GOOD, snr_db=5.0)
    assert report.accepted
    assert report.reason == ""
    assert 0.8 <= report.score <= 1.0


@pytest.mark.parametrize(
    "stats, snr, phrase",
    [
        (with_(face_ratio=0.5), 5.0, "face found in only 50%"),
        (with_(brightness=20.0), 5.0, "too dark"),
        (with_(brightness=250.0), 5.0, "too bright"),
        (with_(movement=3.0), 5.0, "too much head movement"),
        (GOOD, -8.0, "pulse signal too weak"),
        (with_(duration_s=6.0), 5.0, "recording too short"),
    ],
)
def test_each_problem_is_rejected_with_a_reason(stats, snr, phrase):
    report = assess(stats, snr_db=snr)
    assert not report.accepted
    assert phrase in report.reason


def test_several_problems_are_all_reported():
    report = assess(with_(brightness=20.0, movement=3.0), snr_db=5.0)
    assert "too dark" in report.reason and "movement" in report.reason


def test_worse_recordings_score_lower():
    assert assess(with_(movement=1.5), 5.0).score < assess(GOOD, 5.0).score
    assert assess(GOOD, -5.0).score < assess(GOOD, 5.0).score


def test_custom_thresholds():
    strict = QualityThresholds(min_snr_db=8.0)
    assert not assess(GOOD, 5.0, strict).accepted


def test_missing_measurements_fail_safely():
    report = assess(with_(brightness=float("nan"), movement=float("nan")), float("nan"))
    assert not report.accepted
    assert 0.0 <= report.score <= 1.0


def test_face_partly_outside_picture_is_rejected():
    report = assess(with_(face_in_frame=0.6), snr_db=5.0)
    assert not report.accepted
    assert "face partly outside the picture" in report.reason


def test_disagreeing_methods_are_rejected():
    report = assess(GOOD, snr_db=5.0, method_spread_bpm=90.0)
    assert not report.accepted
    assert "methods disagree by 90 BPM" in report.reason


def test_agreeing_methods_pass():
    report = assess(GOOD, snr_db=5.0, method_spread_bpm=1.5)
    assert report.accepted
    assert {c.name for c in report.checks} >= {"methods_agree", "face_in_frame"}


def test_over_exposed_skin_is_rejected_with_advice():
    stats = RecordingStats(1.0, 200.0, 0.1, 30.0, 1.0, clipped=0.9)
    report = assess(stats, snr_db=5.0, method_spread_bpm=1.0)
    exposure = next(c for c in report.checks if c.name == "exposure")
    assert not report.accepted and not exposure.passed
    assert "HDR" in report.reason


def test_a_few_bright_pixels_are_fine():
    stats = RecordingStats(1.0, 160.0, 0.1, 30.0, 1.0, clipped=0.01)
    assert assess(stats, snr_db=5.0, method_spread_bpm=1.0).accepted
