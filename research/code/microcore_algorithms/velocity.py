"""检波器＋ADS131M04 采集链的三分量质点速度处理。

码值到速度的换算是可审计的一阶示例。量产仪器需使用检波器、模拟前端、ADC、数字均衡、
壳体和安装组件的整链路实测传递函数。接近检波器拐点频率时，标量灵敏度无法准确表达幅相响应。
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
        raise ValueError(f"{name} 必须是按 X/Y/Z 排列的 N×3 数组")
    if samples.shape[0] < 32:
        raise ValueError("至少需要 32 个采样点")
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{name} 中包含 NaN 或无穷大")
    return samples


def ads131m04_codes_to_volts(
    signed_codes: ArrayLike,
    *,
    reference_voltage_v: float = 1.2,
    pga_gain: float = 1.0,
    adc_bits: int = 24,
) -> np.ndarray:
    """将有符号 ADC 码值换算为差分输入电压。

    输入码值视为已完成符号扩展的常规有符号整数，理想传递范围为 ±Vref/gain。
    量产版还需应用各通道的零偏、增益和参考电压实测值。
    """

    codes = np.asarray(signed_codes)
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("signed_codes 必须包含有符号整数 ADC 码")
    if adc_bits < 2:
        raise ValueError("adc_bits 至少为 2")
    if reference_voltage_v <= 0 or pga_gain <= 0:
        raise ValueError("reference_voltage_v 和 pga_gain 必须大于零")

    minimum = -(2 ** (adc_bits - 1))
    maximum = 2 ** (adc_bits - 1) - 1
    if np.any(codes < minimum) or np.any(codes > maximum):
        raise ValueError(f"码值超出有符号 {adc_bits} 位范围")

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
    """将三路 ADC 码值换算为单位 cm/s 的一阶速度估计。

    本函数没有实现随频率变化的检波器均衡。用于合规报告前，必须使用经过校准的复传递函数
    替换当前标量换算。
    """

    codes = np.asarray(signed_codes)
    if codes.ndim != 2 or codes.shape[1] != 3:
        raise ValueError("signed_codes 必须是 N×3 数组")
    if external_analog_gain <= 0:
        raise ValueError("external_analog_gain 必须大于零")

    sensitivity = np.asarray(geophone_sensitivity_v_per_mps, dtype=np.float64)
    if sensitivity.ndim == 0:
        sensitivity = np.repeat(sensitivity, 3)
    if sensitivity.shape != (3,) or np.any(sensitivity <= 0):
        raise ValueError("检波器灵敏度必须是正标量或长度为 3 的正值数组")

    scale = np.asarray(channel_scale, dtype=np.float64)
    offset = np.asarray(channel_offset_cms, dtype=np.float64)
    if scale.shape != (3,) or offset.shape != (3,):
        raise ValueError("channel_scale 和 channel_offset_cms 的长度必须为 3")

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
    """计算各轴 PPV、三分量最大 PPV 和主频。

    PPV 取三个正交分量绝对值的最大值，不取向量模峰值。默认边缘保护会排除记录首尾
    各三个高通截止频率周期。按计划配置 5 秒触发前缓存和 20～30 秒触发后缓存时，
    实际事件位于有效内区。滤波器和主频算法需按适用标准与校准规程冻结。
    """

    velocity = _xyz_samples(velocity_cms, "velocity_cms")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz 必须大于零")
    low_hz, high_hz = analysis_band_hz
    if not 0 < low_hz < high_hz < sample_rate_hz / 2:
        raise ValueError("分析频带必须满足 0 < low < high < 奈奎斯特频率")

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
        raise ValueError("edge_guard_s 不能为负数")
    guard_samples = int(round(guard_s * sample_rate_hz))
    if guard_samples and 2 * guard_samples >= filtered.shape[0] - 32:
        raise ValueError("事件记录太短，无法满足设定的边缘保护时长")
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
