"""Slow-tilt processing for the ADXL355 measurement chain.

Units:
    - acceleration input: g
    - angles: degrees
    - temperature: degrees Celsius

The quality gate intentionally separates "a numerical angle was computed"
from "the angle is trustworthy as a static-gravity observation".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.signal import butter, sosfiltfilt


ArrayLike = np.ndarray | Iterable[float]


@dataclass(frozen=True)
class TiltQuality:
    valid: bool
    gravity_norm_g: float
    dynamic_rms_g: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class TiltResult:
    gravity_vector_g: tuple[float, float, float]
    roll_x_deg: float
    pitch_y_deg: float
    tilt_from_vertical_deg: float
    tilt_direction_deg: float
    baseline_change_deg: float
    quality: TiltQuality


def _xyz_samples(values: ArrayLike) -> np.ndarray:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("expected an N×3 array in X/Y/Z order")
    if samples.shape[0] < 16:
        raise ValueError("at least 16 samples are required")
    if not np.all(np.isfinite(samples)):
        raise ValueError("samples contain NaN or infinity")
    return samples


def _vector3(values: ArrayLike, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must contain exactly three values")
    return vector


def calibrate_acceleration(
    raw_acceleration_g: ArrayLike,
    calibration_matrix: ArrayLike | None = None,
    bias_g: ArrayLike | None = None,
    *,
    temperature_c: float | None = None,
    bias_temp_coefficient_g_per_c: ArrayLike | None = None,
    reference_temperature_c: float = 25.0,
) -> np.ndarray:
    """Apply per-device bias, non-orthogonality, scale and linear temperature correction.

    Production data should normally use a piecewise table or a validated
    polynomial rather than assuming one linear coefficient over the full
    temperature range. This function is deliberately small enough to audit.
    """

    samples = _xyz_samples(raw_acceleration_g)
    matrix = (
        np.eye(3, dtype=np.float64)
        if calibration_matrix is None
        else np.asarray(calibration_matrix, dtype=np.float64)
    )
    if matrix.shape != (3, 3):
        raise ValueError("calibration_matrix must be 3×3")

    effective_bias = (
        np.zeros(3, dtype=np.float64)
        if bias_g is None
        else _vector3(bias_g, "bias_g").copy()
    )
    if temperature_c is not None and bias_temp_coefficient_g_per_c is not None:
        coefficient = _vector3(
            bias_temp_coefficient_g_per_c,
            "bias_temp_coefficient_g_per_c",
        )
        effective_bias += coefficient * (temperature_c - reference_temperature_c)

    return (samples - effective_bias) @ matrix.T


def gravity_vector_angle_deg(reference_g: ArrayLike, current_g: ArrayLike) -> float:
    """Return the unsigned angle between two gravity vectors."""

    reference = _vector3(reference_g, "reference_g")
    current = _vector3(current_g, "current_g")
    denominator = np.linalg.norm(reference) * np.linalg.norm(current)
    if denominator <= np.finfo(np.float64).eps:
        raise ValueError("gravity vectors must have non-zero magnitude")
    cosine = float(np.clip(np.dot(reference, current) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def estimate_tilt(
    acceleration_g: ArrayLike,
    sample_rate_hz: float,
    *,
    baseline_gravity_g: ArrayLike = (0.0, 0.0, 1.0),
    lowpass_hz: float = 2.0,
    gravity_norm_tolerance_g: float = 0.05,
    dynamic_rms_limit_g: float = 0.02,
) -> TiltResult:
    """Estimate static tilt and return an explicit validity decision.

    The axis convention in this example is right-handed X/Y/Z with +Z aligned
    with gravity at the installation baseline. The reported direction is the
    azimuth of the horizontal gravity projection in device coordinates. A
    field product must rotate this result into the surveyed slope coordinate
    system before display.
    """

    samples = _xyz_samples(acceleration_g)
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if not 0 < lowpass_hz < sample_rate_hz / 2:
        raise ValueError("lowpass_hz must be between 0 and Nyquist")

    sos = butter(4, lowpass_hz, btype="lowpass", fs=sample_rate_hz, output="sos")
    gravity_trace = sosfiltfilt(sos, samples, axis=0)
    dynamic_trace = samples - gravity_trace

    gravity = np.median(gravity_trace, axis=0)
    gravity_norm = float(np.linalg.norm(gravity))
    dynamic_rms = float(np.sqrt(np.mean(np.sum(dynamic_trace**2, axis=1))))

    reasons: list[str] = []
    if abs(gravity_norm - 1.0) > gravity_norm_tolerance_g:
        reasons.append("gravity_norm_out_of_range")
    if dynamic_rms > dynamic_rms_limit_g:
        reasons.append("dynamic_acceleration_too_high")
    if gravity_norm <= np.finfo(np.float64).eps:
        reasons.append("zero_gravity_vector")

    if gravity_norm <= np.finfo(np.float64).eps:
        unit = np.array([np.nan, np.nan, np.nan])
        roll_x = pitch_y = tilt_vertical = tilt_direction = baseline_change = np.nan
    else:
        unit = gravity / gravity_norm
        roll_x = float(np.degrees(np.arctan2(unit[1], unit[2])))
        pitch_y = float(
            np.degrees(np.arctan2(-unit[0], np.hypot(unit[1], unit[2])))
        )
        tilt_vertical = float(np.degrees(np.arccos(np.clip(unit[2], -1.0, 1.0))))
        horizontal_norm = float(np.hypot(unit[0], unit[1]))
        tilt_direction = (
            0.0
            if horizontal_norm < 1e-12
            else float(np.degrees(np.arctan2(unit[1], unit[0])) % 360.0)
        )
        baseline_change = gravity_vector_angle_deg(baseline_gravity_g, gravity)

    quality = TiltQuality(
        valid=not reasons,
        gravity_norm_g=gravity_norm,
        dynamic_rms_g=dynamic_rms,
        reasons=tuple(reasons),
    )
    return TiltResult(
        gravity_vector_g=tuple(float(value) for value in gravity),
        roll_x_deg=roll_x,
        pitch_y_deg=pitch_y,
        tilt_from_vertical_deg=tilt_vertical,
        tilt_direction_deg=tilt_direction,
        baseline_change_deg=baseline_change,
        quality=quality,
    )
