"""微芯桩项目的可运行参考算法。

这些模块用于说明数据流和算法边界。代码尚未完成仪器级校准与系统验证，
不得直接用于安全决策。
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
