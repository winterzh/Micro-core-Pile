"""Reference algorithms for the Micro-core-Pile research project.

These modules are executable engineering examples. They are not a calibrated
instrument implementation and must not be used to issue safety decisions
without system-level validation.
"""

from .classification import (
    ClassificationResult,
    EventEvidence,
    HazardResult,
    classify_event,
    estimate_hazard_state,
)
from .tilt import (
    TiltQuality,
    TiltResult,
    calibrate_acceleration,
    estimate_tilt,
    gravity_vector_angle_deg,
)
from .velocity import (
    PPVResult,
    ads131m04_codes_to_velocity_cms,
    compute_ppv,
)
from .vibration import VibrationFeatures, extract_vibration_features

__all__ = [
    "ClassificationResult",
    "EventEvidence",
    "HazardResult",
    "PPVResult",
    "TiltQuality",
    "TiltResult",
    "VibrationFeatures",
    "ads131m04_codes_to_velocity_cms",
    "calibrate_acceleration",
    "classify_event",
    "compute_ppv",
    "estimate_hazard_state",
    "estimate_tilt",
    "extract_vibration_features",
    "gravity_vector_angle_deg",
]
