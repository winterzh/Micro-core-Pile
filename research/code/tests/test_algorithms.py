from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microcore_algorithms import (  # noqa: E402
    EventEvidence,
    ads131m04_codes_to_velocity_cms,
    classify_event,
    compute_ppv,
    estimate_tilt,
    extract_vibration_features,
)
from microcore_algorithms.patent_replay import (  # noqa: E402
    peak_slope_log_features,
    strong_event_bucket,
)


class TiltTests(unittest.TestCase):
    def test_one_degree_static_tilt(self) -> None:
        sample_rate_hz = 1000.0
        angle_rad = np.radians(1.0)
        gravity = np.array([np.sin(angle_rad), 0.0, np.cos(angle_rad)])
        samples = np.tile(gravity, (2000, 1))

        result = estimate_tilt(samples, sample_rate_hz)

        self.assertTrue(result.quality.valid)
        self.assertAlmostEqual(result.baseline_change_deg, 1.0, places=3)
        self.assertAlmostEqual(result.tilt_from_vertical_deg, 1.0, places=3)

    def test_dynamic_window_is_rejected_for_static_tilt(self) -> None:
        sample_rate_hz = 1000.0
        time_s = np.arange(2000) / sample_rate_hz
        samples = np.zeros((time_s.size, 3))
        samples[:, 2] = 1.0
        samples[:, 0] = 0.08 * np.sin(2.0 * np.pi * 40.0 * time_s)

        result = estimate_tilt(samples, sample_rate_hz)

        self.assertFalse(result.quality.valid)
        self.assertIn("dynamic_acceleration_too_high", result.quality.reasons)


class VelocityTests(unittest.TestCase):
    def test_ads_code_to_velocity_scale(self) -> None:
        target_velocity_mps = 0.01  # 1 cm/s
        sensitivity_v_per_mps = 31.3
        input_voltage = target_velocity_mps * sensitivity_v_per_mps
        code = int(round(input_voltage / 1.2 * (2**23)))
        codes = np.full((64, 3), code, dtype=np.int32)

        velocity = ads131m04_codes_to_velocity_cms(
            codes,
            geophone_sensitivity_v_per_mps=sensitivity_v_per_mps,
        )

        self.assertTrue(np.allclose(velocity, 1.0, atol=1e-5))

    def test_ppv_and_dominant_frequency(self) -> None:
        sample_rate_hz = 8000.0
        time_s = np.arange(int(sample_rate_hz * 2.0)) / sample_rate_hz
        velocity = np.zeros((time_s.size, 3))
        velocity[:, 0] = 4.0 * np.sin(2.0 * np.pi * 42.0 * time_s)
        velocity[:, 1] = 6.8 * np.sin(2.0 * np.pi * 42.0 * time_s)
        velocity[:, 2] = 2.0 * np.sin(2.0 * np.pi * 42.0 * time_s)

        result = compute_ppv(velocity, sample_rate_hz)

        self.assertEqual(result.ppv_max_axis, "Y")
        self.assertAlmostEqual(result.ppv_max_cms, 6.8, delta=0.08)
        self.assertAlmostEqual(result.dominant_frequency_hz, 42.0, delta=0.6)


class VibrationTests(unittest.TestCase):
    def test_acceleration_features_find_frequency(self) -> None:
        sample_rate_hz = 1000.0
        time_s = np.arange(2000) / sample_rate_hz
        samples = np.zeros((time_s.size, 3))
        samples[:, 0] = 0.2 * np.sin(2.0 * np.pi * 40.0 * time_s)

        features = extract_vibration_features(samples, sample_rate_hz)

        self.assertEqual(features.dominant_axis, "X")
        self.assertAlmostEqual(features.dominant_frequency_hz, 40.0, delta=0.6)
        self.assertAlmostEqual(features.peak_axis_g[0], 0.2, delta=0.01)


class ClassificationTests(unittest.TestCase):
    def test_scheduled_coherent_event_is_blast(self) -> None:
        result = classify_event(
            EventEvidence(
                scheduled_blast=True,
                multi_node_coherence=0.9,
                blast_delay_pattern_match=0.85,
            )
        )

        self.assertEqual(result.event_class, "blast")
        self.assertGreater(result.confidence, 0.8)

    def test_ambiguous_event_is_unknown(self) -> None:
        result = classify_event(EventEvidence(multi_node_coherence=0.2))
        self.assertEqual(result.event_class, "unknown")


class PatentReplayTests(unittest.TestCase):
    def test_strong_event_bucket(self) -> None:
        self.assertEqual(strong_event_bucket(0), "A")
        self.assertEqual(strong_event_bucket(2), "B")
        self.assertEqual(strong_event_bucket(3), "C")

    def test_peak_slope_features_have_seven_values(self) -> None:
        waveform = np.array([0, 0, 0, 1, 3, 8, 3, 1, 0, 0, 0], dtype=float)
        features = peak_slope_log_features(waveform)
        self.assertEqual(len(features), 7)
        self.assertTrue(np.all(np.isfinite(features)))


if __name__ == "__main__":
    unittest.main()
