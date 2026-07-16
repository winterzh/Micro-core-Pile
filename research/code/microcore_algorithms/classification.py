"""Auditable reference logic for event class and independent hazard state.

The numbers below are illustrative engineering priors, not field thresholds.
They exist to show data flow, unknown-class rejection and the deliberate
separation of event interpretation from slope-hazard escalation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EventEvidence:
    scheduled_blast: bool = False
    multi_node_coherence: float = 0.0
    blast_delay_pattern_match: float = 0.0
    repeated_impact_score: float = 0.0
    downhill_sequence_score: float = 0.0
    high_frequency_impact_ratio: float = 0.0
    road_sequence_score: float = 0.0
    harmonicity_score: float = 0.0
    symmetric_envelope_score: float = 0.0
    isolated_node_score: float = 0.0
    gravity_jump_score: float = 0.0
    transfer_change_score: float = 0.0


@dataclass(frozen=True)
class ClassificationResult:
    event_class: str
    confidence: float
    probabilities: dict[str, float]
    explanation: tuple[str, ...]


@dataclass(frozen=True)
class HazardResult:
    hazard_state: str
    risk_score: float
    explanation: tuple[str, ...]


def _clamp(value: float) -> float:
    if not np.isfinite(value):
        raise ValueError("evidence values must be finite")
    return float(np.clip(value, 0.0, 1.0))


def classify_event(
    evidence: EventEvidence,
    *,
    minimum_score: float = 1.25,
    minimum_margin: float = 0.35,
) -> ClassificationResult:
    """Classify an event with explicit unknown rejection."""

    coherence = _clamp(evidence.multi_node_coherence)
    delay_match = _clamp(evidence.blast_delay_pattern_match)
    impacts = _clamp(evidence.repeated_impact_score)
    downhill = _clamp(evidence.downhill_sequence_score)
    high_frequency = _clamp(evidence.high_frequency_impact_ratio)
    road = _clamp(evidence.road_sequence_score)
    harmonicity = _clamp(evidence.harmonicity_score)
    symmetric = _clamp(evidence.symmetric_envelope_score)
    isolated = _clamp(evidence.isolated_node_score)
    gravity_jump = _clamp(evidence.gravity_jump_score)
    transfer_change = _clamp(evidence.transfer_change_score)

    scores = {
        "blast": (
            2.2 * float(evidence.scheduled_blast)
            + 1.5 * coherence
            + 1.6 * delay_match
        ),
        "rockfall": 1.7 * impacts + 1.8 * downhill + 0.8 * high_frequency,
        "vehicle": 1.8 * road + 1.4 * harmonicity + 0.8 * symmetric,
        "mount_loose": 1.7 * isolated + 1.8 * gravity_jump + 1.8 * transfer_change,
    }

    labels = tuple(scores)
    raw = np.array([scores[label] for label in labels], dtype=np.float64)
    order = np.argsort(raw)[::-1]
    best_index, second_index = int(order[0]), int(order[1])
    best_score = float(raw[best_index])
    margin = float(raw[best_index] - raw[second_index])

    shifted = raw - np.max(raw)
    probabilities_array = np.exp(shifted) / np.sum(np.exp(shifted))
    probabilities = {
        label: float(probabilities_array[index])
        for index, label in enumerate(labels)
    }

    if best_score < minimum_score or margin < minimum_margin:
        return ClassificationResult(
            event_class="unknown",
            confidence=float(max(0.5, 1.0 - probabilities_array[best_index])),
            probabilities=probabilities,
            explanation=("insufficient_or_ambiguous_evidence",),
        )

    best_label = labels[best_index]
    explanations: list[str] = []
    if best_label == "blast":
        if evidence.scheduled_blast:
            explanations.append("scheduled_blast_window")
        if coherence >= 0.6:
            explanations.append("multi_node_coherence")
        if delay_match >= 0.6:
            explanations.append("delay_pattern_match")
    elif best_label == "rockfall":
        if impacts >= 0.6:
            explanations.append("repeated_impacts")
        if downhill >= 0.6:
            explanations.append("downhill_node_sequence")
        if high_frequency >= 0.6:
            explanations.append("high_frequency_impact_energy")
    elif best_label == "vehicle":
        if road >= 0.6:
            explanations.append("road_node_sequence")
        if harmonicity >= 0.6:
            explanations.append("periodic_harmonics")
        if symmetric >= 0.6:
            explanations.append("vehicle_like_envelope")
    else:
        if isolated >= 0.6:
            explanations.append("isolated_node_only")
        if gravity_jump >= 0.6:
            explanations.append("gravity_direction_jump")
        if transfer_change >= 0.6:
            explanations.append("mount_transfer_function_change")

    return ClassificationResult(
        event_class=best_label,
        confidence=float(probabilities_array[best_index]),
        probabilities=probabilities,
        explanation=tuple(explanations),
    )


def estimate_hazard_state(
    *,
    tilt_rate_deg_per_hour: float,
    residual_tilt_change_deg: float,
    multi_node_consistency: float,
    rockfall_probability: float,
    data_quality: float,
    ppv_limit_exceeded: bool = False,
) -> HazardResult:
    """Return an internal state; project colors/levels are mapped elsewhere.

    A blast classification never automatically forces the slope state back to
    normal. Residual tilt and multi-node evidence remain active after a blast.
    """

    consistency = _clamp(multi_node_consistency)
    rockfall = _clamp(rockfall_probability)
    quality = _clamp(data_quality)
    rate_score = float(np.clip(abs(tilt_rate_deg_per_hour) / 0.02, 0.0, 1.0))
    residual_score = float(np.clip(abs(residual_tilt_change_deg) / 0.10, 0.0, 1.0))

    score = (
        0.25 * rate_score
        + 0.30 * residual_score
        + 0.25 * consistency
        + 0.15 * rockfall
        + 0.05 * float(ppv_limit_exceeded)
    ) * quality

    if score >= 0.85:
        state = "critical"
    elif score >= 0.65:
        state = "high"
    elif score >= 0.40:
        state = "abnormal"
    elif score >= 0.20:
        state = "attention"
    else:
        state = "normal"

    explanation = (
        f"tilt_rate_score={rate_score:.3f}",
        f"residual_tilt_score={residual_score:.3f}",
        f"multi_node_consistency={consistency:.3f}",
        f"rockfall_probability={rockfall:.3f}",
        f"data_quality={quality:.3f}",
        f"ppv_limit_exceeded={ppv_limit_exceeded}",
    )
    return HazardResult(
        hazard_state=state,
        risk_score=float(score),
        explanation=explanation,
    )
