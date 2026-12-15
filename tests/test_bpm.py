import numpy as np
import pytest

from pipeline import bpm

FPS = 30.0


def sine(freq_hz, seconds=20.0, fps=FPS):
    t = np.arange(int(seconds * fps)) / fps
    return np.sin(2 * np.pi * freq_hz * t)


@pytest.mark.parametrize("true_bpm", [45.0, 63.0, 90.0, 150.0, 200.0])
def test_finds_frequency_of_a_sine(true_bpm):
    result = bpm.estimate(bpm.clean(sine(true_bpm / 60), FPS), FPS)
    assert result.bpm == pytest.approx(true_bpm, abs=0.5)


def test_ignores_frequencies_outside_heart_rate_band():
    # Strong breathing-like drift at 0.25 Hz plus a weaker 80 BPM pulse.
    x = 5 * sine(0.25) + sine(80 / 60)
    assert bpm.estimate(bpm.clean(x, FPS), FPS).bpm == pytest.approx(80.0, abs=0.5)


def test_snr_is_high_for_clean_pulse_and_low_for_noise():
    rng = np.random.default_rng(1)
    clean = bpm.estimate(bpm.clean(sine(1.2), FPS), FPS)
    noisy = bpm.estimate(bpm.clean(rng.standard_normal(600), FPS), FPS)
    assert clean.snr_db > 10
    assert noisy.snr_db < 0


def test_spectrum_is_limited_to_band():
    result = bpm.estimate(bpm.clean(sine(1.0), FPS), FPS)
    assert result.freqs.min() >= bpm.MIN_HZ
    assert result.freqs.max() <= bpm.MAX_HZ


def test_bandpass_respects_low_frame_rates():
    # At 6 fps the band edge (4 Hz) is above Nyquist (3 Hz); the filter must still work.
    out = bpm.bandpass(sine(1.0, fps=6), 6)
    assert np.all(np.isfinite(out))


def test_doubled_rate_from_a_strong_harmonic_is_corrected():
    # Pulse at 72 BPM whose second harmonic (144 BPM) is stronger than the beat itself,
    # as when the fundamental is weakened by noise.
    x = 0.7 * sine(1.2) + 1.0 * sine(2.4)
    assert bpm.estimate(bpm.clean(x, FPS), FPS).bpm == pytest.approx(72.0, abs=0.5)


def test_a_genuinely_fast_pulse_is_not_halved():
    rng = np.random.default_rng(3)
    x = sine(2.5) + 0.2 * rng.standard_normal(600)  # 150 BPM, nothing at 75 BPM
    assert bpm.estimate(bpm.clean(x, FPS), FPS).bpm == pytest.approx(150.0, abs=0.5)
