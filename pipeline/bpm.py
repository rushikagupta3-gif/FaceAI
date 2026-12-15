"""Filtering, pulse rate and signal-to-noise ratio of a pulse wave.

The pulse rate is the strongest frequency in the normal heart-rate band, 0.7 to 4 Hz
(42 to 240 BPM). The signal-to-noise ratio follows de Haan and Jeanne (2013): power
near the pulse frequency and its first harmonic, divided by the power everywhere else
in the band. It is the main measure of how trustworthy a reading is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

MIN_HZ = 0.7  # 42 BPM
MAX_HZ = 4.0  # 240 BPM
FILTER_ORDER = 3
PEAK_HALF_WIDTH_HZ = 0.1  # around the pulse frequency, for the SNR
HARMONIC_HALF_WIDTH_HZ = 0.2  # around twice the pulse frequency, for the SNR
WELCH_SEGMENT_S = 12.0  # longer segments give finer frequency resolution
FFT_POINTS = 2**14  # zero padding: locates the peak to well under 0.1 BPM
HARMONIC_POWER_RATIO = 0.3  # see _correct_harmonic


def bandpass(x: np.ndarray, fps: float, low: float = MIN_HZ, high: float = MAX_HZ) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter."""
    x = np.asarray(x, dtype=np.float64)
    high = min(high, 0.45 * fps)  # stay below the Nyquist frequency
    sos = signal.butter(FILTER_ORDER, [low, high], btype="bandpass", fs=fps, output="sos")
    return signal.sosfiltfilt(sos, x)


def clean(x: np.ndarray, fps: float) -> np.ndarray:
    """Remove the linear trend, band-pass filter and scale to unit variance."""
    y = bandpass(signal.detrend(np.asarray(x, dtype=np.float64)), fps)
    std = y.std()
    return y / std if std > 0 else y


@dataclass(frozen=True)
class SpectrumEstimate:
    """Pulse rate found in a signal, with its power spectrum."""

    bpm: float
    peak_hz: float
    snr_db: float
    freqs: np.ndarray  # Hz, within the heart-rate band
    power: np.ndarray  # power spectral density at those frequencies


def _segment_length(n: int, fps: float) -> int:
    return min(n, int(WELCH_SEGMENT_S * fps))


def peak_half_width_hz(n: int, fps: float) -> float:
    """Half-width of a Hann window's main spectral lobe: 2 / segment duration."""
    return 2.0 * fps / _segment_length(n, fps)


def power_spectrum(x: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectrum, zero-padded for a precise peak position."""
    nperseg = _segment_length(len(x), fps)
    freqs, power = signal.welch(
        x,
        fs=fps,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=max(FFT_POINTS, nperseg),
        detrend=False,
    )
    return freqs, power


def snr_db(freqs: np.ndarray, power: np.ndarray, peak_hz: float, resolution_hz: float = 0.0) -> float:
    """Signal-to-noise ratio in dB (de Haan and Jeanne, 2013).

    ``resolution_hz`` is the half-width of the spectral peak that a pure tone
    produces with this spectrum's window. The bands counted as signal are widened to
    at least that, so a clean pulse is not partly counted as noise.
    """
    band = (freqs >= MIN_HZ) & (freqs <= MAX_HZ)
    peak_half = max(PEAK_HALF_WIDTH_HZ, resolution_hz)
    harmonic_half = max(HARMONIC_HALF_WIDTH_HZ, resolution_hz)
    near_peak = np.abs(freqs - peak_hz) <= peak_half
    near_harmonic = np.abs(freqs - 2 * peak_hz) <= harmonic_half
    signal_mask = band & (near_peak | near_harmonic)
    noise_mask = band & ~signal_mask
    signal_power = power[signal_mask].sum()
    noise_power = power[noise_mask].sum()
    if noise_power <= 0:
        return float("inf")
    if signal_power <= 0:
        return float("-inf")
    return float(10 * np.log10(signal_power / noise_power))


def _correct_harmonic(freqs: np.ndarray, power: np.ndarray, peak_hz: float, resolution_hz: float) -> float:
    """Return half the peak frequency if the strongest peak is the pulse's harmonic.

    Each beat has a main upstroke and a smaller second bump, so a pulse wave also
    carries power at twice the pulse rate. When the fundamental is weakened by
    noise, that harmonic can become the strongest peak and the rate comes out
    doubled. If there is a clear peak at half the frequency, holding at least
    ``HARMONIC_POWER_RATIO`` of the main peak's power, the half frequency is used.
    """
    half = peak_hz / 2
    if half < MIN_HZ:
        return peak_hz
    width = max(PEAK_HALF_WIDTH_HZ, resolution_hz)
    near_half = np.abs(freqs - half) <= width
    near_peak = np.abs(freqs - peak_hz) <= width
    if not near_half.any():
        return peak_hz
    half_power = power[near_half].max()
    if half_power >= HARMONIC_POWER_RATIO * power[near_peak].max():
        local = power[near_half]
        # Only accept a real local peak, not the shoulder of the main one.
        best = int(np.argmax(local))
        if 0 < best < len(local) - 1:
            return float(freqs[near_half][best])
    return peak_hz


def estimate(x: np.ndarray, fps: float) -> SpectrumEstimate:
    """Pulse rate of an already cleaned pulse wave."""
    freqs, power = power_spectrum(x, fps)
    band = (freqs >= MIN_HZ) & (freqs <= MAX_HZ)
    if not band.any() or not np.any(power[band] > 0):
        raise ValueError("No usable signal in the heart-rate band")
    peak_hz = float(freqs[band][np.argmax(power[band])])
    peak_hz = _correct_harmonic(freqs, power, peak_hz, peak_half_width_hz(len(x), fps))
    return SpectrumEstimate(
        bpm=peak_hz * 60.0,
        peak_hz=peak_hz,
        snr_db=snr_db(freqs, power, peak_hz, peak_half_width_hz(len(x), fps)),
        freqs=freqs[band],
        power=power[band],
    )
