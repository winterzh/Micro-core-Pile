"""Three-component particle-velocity processing for the geophone + ADS131M04 chain.

The code-to-velocity conversion below is a transparent first-order example.
A production instrument must use the measured transfer function of the full
geophone, analog front end, ADC, digital equalizer, enclosure and mounting
assembly. A scalar sensitivity is not sufficient near the geophone corner
frequency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .vibration import dominant_frequency_hz


ArrayLike = np.ndarray | Iterable[float]


@dataclass(frozen=True)
class PPVResult:
    ppv_axis_cms: tuple[float, float, float]
    ppv_max_cms: float
    ppv_max_axis: str
    ppv_time_s: float
    dominant_frequency_hz: float
    filtered_band_hz: tuple[float, float]
    edge_guard_s: float


def _xyz_samples(values: ArrayLike, name: str) -> np.ndarray:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError(f"{name} must be an N×3 array in X/Y/Z order")
    if samples.shape[0] < 32:
        raise ValueError("at least 32 samples are required")
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{name} contains NaN or infinity")
    return samples


def ads131m04_codes_to_volts(
    signed_codes: ArrayLike,
    *,
    reference_voltage_v: float = 1.2,
    pga_gain: float = 1.0,
    adc_bits: int = 24,
) -> np.ndarray:
    """Convert signed ADC codes to differential input volts.

    Input codes are assumed to have already been sign-extended to normal
    signed integers. The ideal transfer uses ±Vref/gain. Per-channel offset,
    gain and reference measurements must be applied in production.
    """

    codes = np.asarray(signed_codes)
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("signed_codes must contain signed integer ADC codes")
    if adc_bits < 2:
        raise ValueError("adc_bits must be at least 2")
    if reference_voltage_v <= 0 or pga_gain <= 0:
        raise ValueError("reference_voltage_v and pga_gain must be positive")

    minimum = -(2 ** (adc_bits - 1))
    maximum = 2 ** (adc_bits - 1) - 1
    if np.any(codes < minimum) or np.any(codes > maximum):
        raise ValueError(f"codes exceed signed {adc_bits}-bit range")

    full_scale_code = float(2 ** (adc_bits - 1))
    return (
        codes.astype(np.float64)
        * reference_voltage_v
        / (pga_gain * full_scale_code)
    )


def ads131m04_codes_to_velocity_cms(
    signed_codes: ArrayLike,
    *,
    reference_voltage_v: float = 1.2,
    pga_gain: float = 1.0,
    external_analog_gain: float = 1.0,
    geophone_sensitivity_v_per_mps: float | ArrayLike = 31.3,
    channel_scale: ArrayLike = (1.0, 1.0, 1.0),
    channel_offset_cms: ArrayLike = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Convert three ADC channels into a first-order velocity estimate in cm/s.

    This does not implement the frequency-dependent geophone equalizer.
    Replace the scalar conversion with a calibrated complex transfer function
    before using the result for a compliance report.
    """

    codes = np.asarray(signed_codes)
    if codes.ndim != 2 or codes.shape[1] != 3:
        raise ValueError("signed_codes must be an N×3 array")
    if external_analog_gain <= 0:
        raise ValueError("external_analog_gain must be positive")

    sensitivity = np.asarray(geophone_sensitivity_v_per_mps, dtype=np.float64)
    if sensitivity.ndim == 0:
        sensitivity = np.repeat(sensitivity, 3)
    if sensitivity.shape != (3,) or np.any(sensitivity <= 0):
        raise ValueError("geophone sensitivity must be positive scalar or length 3")

    scale = np.asarray(channel_scale, dtype=np.float64)
    offset = np.asarray(channel_offset_cms, dtype=np.float64)
    if scale.shape != (3,) or offset.shape != (3,):
        raise ValueError("channel_scale and channel_offset_cms must have length 3")

    input_volts = ads131m04_codes_to_volts(
        codes,
        reference_voltage_v=reference_voltage_v,
        pga_gain=pga_gain,
    )
    sensor_volts = input_volts / external_analog_gain
    velocity_cms = sensor_volts / sensitivity * 100.0
    return velocity_cms * scale + offset


def compute_ppv(
    velocity_cms: ArrayLike,
    sample_rate_hz: float,
    *,
    analysis_band_hz: tuple[float, float] = (5.0, 315.0),
    edge_guard_s: float | None = None,
) -> PPVResult:
    """Compute per-axis PPV, maximum component PPV and dominant frequency.

    PPV is the maximum absolute value among the three orthogonal components,
    not the peak of the vector magnitude. The default edge guard removes the
    first and last three periods of the high-pass cutoff. With the planned
    five-second pre-trigger and 20-to-30-second post-trigger buffers, the real
    event remains in the valid interior. The exact filter and main-frequency
    method must be frozen against the applicable standard and calibration
    procedure.
    """

    velocity = _xyz_samples(velocity_cms, "velocity_cms")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    low_hz, high_hz = analysis_band_hz
    if not 0 < low_hz < high_hz < sample_rate_hz / 2:
        raise ValueError("analysis band must satisfy 0 < low < high < Nyquist")

    sos = butter(
        4,
        (low_hz, high_hz),
        btype="bandpass",
        fs=sample_rate_hz,
        output="sos",
    )
    filtered = sosfiltfilt(sos, velocity, axis=0)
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

    ppv_axis = np.max(np.abs(analyzed), axis=0)
    axis_index = int(np.argmax(ppv_axis))
    peak_index_interior = int(np.argmax(np.abs(analyzed[:, axis_index])))
    peak_index = peak_index_interior + guard_samples
    dominant = dominant_frequency_hz(
        analyzed[:, axis_index],
        sample_rate_hz,
        min_hz=low_hz,
        max_hz=high_hz,
    )

    return PPVResult(
        ppv_axis_cms=tuple(float(value) for value in ppv_axis),
        ppv_max_cms=float(ppv_axis[axis_index]),
        ppv_max_axis=("X", "Y", "Z")[axis_index],
        ppv_time_s=float(peak_index / sample_rate_hz),
        dominant_frequency_hz=dominant,
        filtered_band_hz=(float(low_hz), float(high_hz)),
        edge_guard_s=float(guard_s),
    )
