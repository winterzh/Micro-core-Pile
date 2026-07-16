"""Acceleration-event features for the ADXL355 chain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis


ArrayLike = np.ndarray | Iterable[float]


@dataclass(frozen=True)
class VibrationFeatures:
    peak_axis_g: tuple[float, float, float]
    peak_to_peak_axis_g: tuple[float, float, float]
    rms_axis_g: tuple[float, float, float]
    resultant_peak_g: float
    resultant_rms_g: float
    crest_factor: float
    kurtosis_axis: tuple[float, float, float]
    dominant_axis: str
    dominant_frequency_hz: float
    above_threshold_duration_s: float
    band_energy_ratio: dict[str, float]


def _xyz_samples(values: ArrayLike) -> np.ndarray:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("expected an N×3 array in X/Y/Z order")
    if samples.shape[0] < 32:
        raise ValueError("at least 32 samples are required")
    if not np.all(np.isfinite(samples)):
        raise ValueError("samples contain NaN or infinity")
    return samples


def bandpass_filter(
    samples: np.ndarray,
    sample_rate_hz: float,
    low_hz: float,
    high_hz: float,
    *,
    order: int = 4,
) -> np.ndarray:
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if not 0 < low_hz < high_hz < sample_rate_hz / 2:
        raise ValueError("band must satisfy 0 < low < high < Nyquist")
    sos = butter(
        order,
        (low_hz, high_hz),
        btype="bandpass",
        fs=sample_rate_hz,
        output="sos",
    )
    return sosfiltfilt(sos, samples, axis=0)


def dominant_frequency_hz(
    waveform: ArrayLike,
    sample_rate_hz: float,
    *,
    min_hz: float = 1.0,
    max_hz: float | None = None,
) -> float:
    signal = np.asarray(waveform, dtype=np.float64)
    if signal.ndim != 1 or signal.size < 8:
        raise ValueError("waveform must be a one-dimensional array")
    upper = sample_rate_hz / 2 if max_hz is None else min(max_hz, sample_rate_hz / 2)
    if not 0 <= min_hz < upper:
        raise ValueError("invalid frequency search range")

    centered = signal - np.mean(signal)
    spectrum = np.fft.rfft(centered * np.hanning(centered.size))
    frequencies = np.fft.rfftfreq(centered.size, d=1.0 / sample_rate_hz)
    power = np.abs(spectrum) ** 2
    mask = (frequencies >= min_hz) & (frequencies <= upper)
    if not np.any(mask) or float(np.max(power[mask])) <= np.finfo(float).eps:
        return 0.0
    masked_frequencies = frequencies[mask]
    return float(masked_frequencies[int(np.argmax(power[mask]))])


def _band_energy_ratios(
    waveform: np.ndarray,
    sample_rate_hz: float,
    bands_hz: Sequence[tuple[float, float]],
) -> dict[str, float]:
    centered = waveform - np.mean(waveform)
    spectrum = np.fft.rfft(centered * np.hanning(centered.size))
    frequencies = np.fft.rfftfreq(centered.size, d=1.0 / sample_rate_hz)
    power = np.abs(spectrum) ** 2
    total = float(np.sum(power[frequencies > 0]))
    if total <= np.finfo(float).eps:
        return {f"{low:g}-{high:g}Hz": 0.0 for low, high in bands_hz}

    result: dict[str, float] = {}
    for low, high in bands_hz:
        mask = (frequencies >= low) & (frequencies < high)
        result[f"{low:g}-{high:g}Hz"] = float(np.sum(power[mask]) / total)
    return result


def extract_vibration_features(
    acceleration_g: ArrayLike,
    sample_rate_hz: float,
    *,
    analysis_band_hz: tuple[float, float] = (5.0, 400.0),
    trigger_level_g: float = 0.02,
    energy_bands_hz: Sequence[tuple[float, float]] = (
        (2.0, 10.0),
        (10.0, 60.0),
        (60.0, 300.0),
        (300.0, 1000.0),
    ),
    edge_guard_s: float | None = None,
) -> VibrationFeatures:
    """Extract auditable time/frequency features from a three-axis event.

    A high-pass filter needs settled pre/post-trigger data. By default, the
    first and last three periods of the low cutoff are excluded from feature
    peaks. The normal five-second pre-trigger buffer is much longer than this
    guard. Production code should reject an event record that lacks enough
    settled context instead of silently treating a filter transient as PPV.
    """

    samples = _xyz_samples(acceleration_g)
    low_hz, requested_high_hz = analysis_band_hz
    high_hz = min(requested_high_hz, 0.49 * sample_rate_hz)
    filtered = bandpass_filter(samples, sample_rate_hz, low_hz, high_hz)
    guard_s = 3.0 / low_hz if edge_guard_s is None else edge_guard_s
    if guard_s < 0:
        raise ValueError("edge_guard_s cannot be negative")
    guard_samples = int(round(guard_s * sample_rate_hz))
    if guard_samples and 2 * guard_samples >= filtered.shape[0] - 32:
        raise ValueError("event record is too short for the requested edge guard")
    analyzed = (
        filtered
        if guard_samples == 0
        else filtered[guard_samples:-guard_samples]
    )

    peak_axis = np.max(np.abs(analyzed), axis=0)
    peak_to_peak = np.ptp(analyzed, axis=0)
    rms_axis = np.sqrt(np.mean(analyzed**2, axis=0))
    resultant = np.linalg.norm(analyzed, axis=1)
    resultant_peak = float(np.max(resultant))
    resultant_rms = float(np.sqrt(np.mean(resultant**2)))
    crest = (
        float(resultant_peak / resultant_rms)
        if resultant_rms > np.finfo(float).eps
        else 0.0
    )
    axis_index = int(np.argmax(rms_axis))
    axis_name = ("X", "Y", "Z")[axis_index]
    dominant = dominant_frequency_hz(
        analyzed[:, axis_index],
        sample_rate_hz,
        min_hz=low_hz,
        max_hz=high_hz,
    )
    duration = float(np.count_nonzero(resultant >= trigger_level_g) / sample_rate_hz)
    axis_kurtosis = kurtosis(analyzed, axis=0, fisher=False, bias=False)

    valid_bands = [
        (low, min(high, sample_rate_hz / 2))
        for low, high in energy_bands_hz
        if low < sample_rate_hz / 2 and low < high
    ]
    band_ratios = _band_energy_ratios(
        analyzed[:, axis_index],
        sample_rate_hz,
        valid_bands,
    )

    return VibrationFeatures(
        peak_axis_g=tuple(float(value) for value in peak_axis),
        peak_to_peak_axis_g=tuple(float(value) for value in peak_to_peak),
        rms_axis_g=tuple(float(value) for value in rms_axis),
        resultant_peak_g=resultant_peak,
        resultant_rms_g=resultant_rms,
        crest_factor=crest,
        kurtosis_axis=tuple(float(value) for value in axis_kurtosis),
        dominant_axis=axis_name,
        dominant_frequency_hz=dominant,
        above_threshold_duration_s=duration,
        band_energy_ratio=band_ratios,
    )
