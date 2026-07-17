"""与公开专利内容对应的隔离回放示例。

本模块与自主参考算法分开，仅用于研究回放和溯源。示例不表示已完整复现
各项权利要求的全部技术特征或实现细节。
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .tilt import gravity_vector_angle_deg


PATENT_REGISTRY = {
    "gravity_vector_delta_deg": {
        "patent_ids": ("CN115371634A", "CN114485788B"),
        "description": "初始与当前重力向量的夹角",
    },
    "peak_slope_log_features": {
        "patent_ids": ("CN104834004B",),
        "description": "峰值邻域斜率特征的参考近似实现",
    },
    "strong_event_bucket": {
        "patent_ids": ("CN114485788B",),
        "description": "每日强振次数分档",
    },
}


def gravity_vector_delta_deg(
    initial_gravity_g: Iterable[float],
    current_gravity_g: Iterable[float],
) -> float:
    """对应公开重力向量夹角公式的专利映射封装。"""

    return gravity_vector_angle_deg(initial_gravity_g, current_gravity_g)


def peak_slope_log_features(
    waveform: Iterable[float],
    *,
    epsilon: float = 1e-12,
) -> tuple[float, ...]:
    """返回绝对峰值附近的七个对数幅值特征。

    该实现依据 CN104834004B 的公开描述进行可审计近似：一个峰值特征、峰前三个斜率特征、
    峰后三个斜率特征。开展权利要求对照回放前，需根据完整专利文件复核。
    """

    signal = np.asarray(waveform, dtype=np.float64)
    if signal.ndim != 1 or signal.size < 9:
        raise ValueError("波形至少需包含 9 个采样点")
    if not np.all(np.isfinite(signal)):
        raise ValueError("波形中包含 NaN 或无穷大")

    peak_index = int(np.argmax(np.abs(signal)))
    if peak_index < 3 or peak_index + 3 >= signal.size:
        raise ValueError("绝对峰值前后各需至少 3 个采样点")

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
    """按公开专利分档，将每日强振次数映射为 A/B/C。"""

    if daily_event_count < 0:
        raise ValueError("每日事件次数不能为负数")
    if daily_event_count == 0:
        return "A"
    if daily_event_count <= 2:
        return "B"
    return "C"
