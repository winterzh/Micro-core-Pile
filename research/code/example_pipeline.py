"""Run a synthetic dual-node event through the reference algorithms."""

from __future__ import annotations

from dataclasses import asdict
import json

import numpy as np

from microcore_algorithms import (
    EventEvidence,
    classify_event,
    compute_ppv,
    estimate_hazard_state,
    estimate_tilt,
    extract_vibration_features,
)
from microcore_algorithms.patent_replay import (
    gravity_vector_delta_deg,
    peak_slope_log_features,
    strong_event_bucket,
)


def synthetic_tilt_window(
    angle_deg: float,
    sample_rate_hz: float = 1000.0,
    duration_s: float = 2.0,
) -> np.ndarray:
    sample_count = int(sample_rate_hz * duration_s)
    angle_rad = np.radians(angle_deg)
    gravity = np.array([np.sin(angle_rad), 0.0, np.cos(angle_rad)])
    rng = np.random.default_rng(20260717)
    return np.tile(gravity, (sample_count, 1)) + rng.normal(
        scale=20e-6,
        size=(sample_count, 3),
    )


def synthetic_acceleration_event(
    sample_rate_hz: float = 1000.0,
    duration_s: float = 4.0,
) -> np.ndarray:
    time_s = np.arange(int(sample_rate_hz * duration_s)) / sample_rate_hz
    event_time = time_s - 1.0
    active = event_time >= 0
    envelope = np.zeros_like(time_s)
    envelope[active] = np.exp(-7.0 * event_time[active])
    waveform = envelope * np.sin(2.0 * np.pi * 42.0 * event_time)

    acceleration = np.zeros((time_s.size, 3))
    acceleration[:, 0] = 0.18 * waveform
    acceleration[:, 1] = 0.11 * waveform
    acceleration[:, 2] = 0.05 * waveform
    return acceleration


def synthetic_velocity_event(
    sample_rate_hz: float = 8000.0,
    duration_s: float = 4.0,
) -> np.ndarray:
    time_s = np.arange(int(sample_rate_hz * duration_s)) / sample_rate_hz
    event_time = time_s - 1.0
    active = event_time >= 0
    envelope = np.zeros_like(time_s)
    envelope[active] = np.exp(-4.0 * event_time[active])
    waveform = envelope * np.sin(2.0 * np.pi * 42.0 * event_time)

    velocity_cms = np.zeros((time_s.size, 3))
    velocity_cms[:, 0] = 4.2 * waveform
    velocity_cms[:, 1] = 6.8 * waveform
    velocity_cms[:, 2] = 2.7 * waveform
    return velocity_cms


def main() -> None:
    tilt_samples = synthetic_tilt_window(angle_deg=1.0)
    tilt = estimate_tilt(
        tilt_samples,
        sample_rate_hz=1000.0,
        baseline_gravity_g=(0.0, 0.0, 1.0),
    )

    acceleration = synthetic_acceleration_event()
    vibration = extract_vibration_features(
        acceleration,
        sample_rate_hz=1000.0,
        analysis_band_hz=(5.0, 400.0),
    )

    velocity = synthetic_velocity_event()
    ppv = compute_ppv(
        velocity,
        sample_rate_hz=8000.0,
        analysis_band_hz=(5.0, 315.0),
    )

    classification = classify_event(
        EventEvidence(
            scheduled_blast=True,
            multi_node_coherence=0.91,
            blast_delay_pattern_match=0.86,
            repeated_impact_score=0.08,
            downhill_sequence_score=0.03,
        )
    )
    hazard = estimate_hazard_state(
        tilt_rate_deg_per_hour=0.003,
        residual_tilt_change_deg=0.012,
        multi_node_consistency=0.15,
        rockfall_probability=classification.probabilities["rockfall"],
        data_quality=0.98,
        ppv_limit_exceeded=False,
    )

    centered_x = acceleration[:, 0] - np.mean(acceleration[:, 0])
    patent_replay = {
        "patentIds": [
            "CN115371634A",
            "CN114485788B",
            "CN104834004B",
        ],
        "gravityVectorDeltaDeg": gravity_vector_delta_deg(
            (0.0, 0.0, 1.0),
            tilt.gravity_vector_g,
        ),
        "peakSlopeLogFeatures": peak_slope_log_features(centered_x),
        "strongEventBucket": strong_event_bucket(2),
        "researchOnly": True,
    }

    output = {
        "tiltNode": asdict(tilt),
        "accelerationEvent": asdict(vibration),
        "blastVelocityNode": asdict(ppv),
        "eventClassification": asdict(classification),
        "hazardAssessment": asdict(hazard),
        "patentReplay": patent_replay,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
