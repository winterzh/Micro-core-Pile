"""Small, isolated examples mapped to public patent disclosures.

This module is intentionally separate from the native reference algorithms.
It is for research replay and traceability, not a claim that the examples
fully reproduce every claim limitation or implementation detail.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .tilt import gravity_vector_angle_deg


PATENT_REGISTRY = {
    "gravity_vector_delta_deg": {
        "patent_ids": ("CN115371634A", "CN114485788B"),
        "description": "initial/current gravity-vector angle",
    },
    "peak_slope_log_features": {
        "patent_ids": ("CN104834004B",),
        "description": "educational approximation of peak-neighborhood slope features",
    },
    "strong_event_bucket": {
        "patent_ids": ("CN114485788B",),
        "description": "daily strong-vibration count bucket",
    },
}


def gravity_vector_delta_deg(
    initial_gravity_g: Iterable[float],
    current_gravity_g: Iterable[float],
) -> float:
    """Patent-mapped wrapper around the public gravity-vector angle formula."""

    return gravity_vector_angle_deg(initial_gravity_g, current_gravity_g)


def peak_slope_log_features(
    waveform: Iterable[float],
    *,
    epsilon: float = 1e-12,
) -> tuple[float, ...]:
    """Return seven log-magnitude features around the absolute waveform peak.

    This is an auditable approximation based on the public description of
    CN104834004B: one peak feature plus three pre-peak and three post-peak
    slope features. Exact claim-chart replay must be checked against the full
    patent file before comparing results.
    """

    signal = np.asarray(waveform, dtype=np.float64)
    if signal.ndim != 1 or signal.size < 9:
        raise ValueError("waveform must contain at least nine samples")
    if not np.all(np.isfinite(signal)):
        raise ValueError("waveform contains NaN or infinity")

    peak_index = int(np.argmax(np.abs(signal)))
    if peak_index < 3 or peak_index + 3 >= signal.size:
        raise ValueError("absolute peak must have at least three samples on each side")

    peak = float(signal[peak_index])
    features = [np.log(abs(peak) + epsilon)]
    for distance in (1, 2, 3):
        pre_slope = (peak - float(signal[peak_index - distance])) / distance
        features.append(np.log(abs(pre_slope) + epsilon))
    for distance in (1, 2, 3):
        post_slope = (float(signal[peak_index + distance]) - peak) / distance
        features.append(np.log(abs(post_slope) + epsilon))
    return tuple(float(value) for value in features)


def strong_event_bucket(daily_event_count: int) -> str:
    """Map daily strong-event count to the A/B/C public patent buckets."""

    if daily_event_count < 0:
        raise ValueError("daily_event_count cannot be negative")
    if daily_event_count == 0:
        return "A"
    if daily_event_count <= 2:
        return "B"
    return "C"
