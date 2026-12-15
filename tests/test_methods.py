import numpy as np
import pytest
from conftest import FPS, synthetic_rgb

from pipeline import bpm
from pipeline.methods import METHODS, get_method


def estimate_from_rgb(rgb, method, fps=FPS):
    wave = bpm.clean(get_method(method)(rgb, fps), fps)
    return bpm.estimate(wave, fps)


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("true_bpm", [55.0, 72.0, 110.0])
def test_methods_recover_known_pulse(method, true_bpm):
    rgb = synthetic_rgb(true_bpm, seed=int(true_bpm))
    result = estimate_from_rgb(rgb, method)
    assert result.bpm == pytest.approx(true_bpm, abs=1.5)


@pytest.mark.parametrize("method", list(METHODS))
def test_output_length_matches_input(method):
    rgb = synthetic_rgb(70.0, seconds=12)
    assert get_method(method)(rgb, FPS).shape == (len(rgb),)


@pytest.mark.parametrize("method", ["chrom", "pos"])
def test_colour_methods_ignore_lighting_flicker(method):
    # A lamp flickering at 0.9 Hz (54 BPM), much stronger than the 75 BPM pulse.
    rgb = synthetic_rgb(75.0, flicker_hz=0.9, flicker_amplitude=0.02)
    assert estimate_from_rgb(rgb, method).bpm == pytest.approx(75.0, abs=1.5)


def test_green_is_fooled_by_lighting_flicker():
    # Documents why CHROM and POS exist: the green channel alone follows the lamp.
    rgb = synthetic_rgb(75.0, flicker_hz=0.9, flicker_amplitude=0.02)
    assert estimate_from_rgb(rgb, "green").bpm == pytest.approx(54.0, abs=1.5)


def test_method_names_are_case_insensitive():
    assert get_method(" POS ") is METHODS["pos"]
    with pytest.raises(ValueError, match="Unknown method"):
        get_method("ica")


def test_rejects_too_short_signal():
    with pytest.raises(ValueError, match="too short"):
        get_method("pos")(synthetic_rgb(70.0, seconds=2), FPS)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        get_method("chrom")(np.zeros((300, 2)), FPS)
    with pytest.raises(ValueError):
        get_method("chrom")(np.full((300, 3), np.nan), FPS)
