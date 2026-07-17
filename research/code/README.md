# Python 算法示例

本目录提供双节点算法的可运行参考代码，范围如下：

- ADXL355：加速度标定、静态倾角质量门控、振动特征；
- 三向检波器＋ADS131M04：ADC 码值转换、三向 PPV 和主频；
- 平台侧：爆破/落石/车辆/安装松动的可解释分类；
- 风险侧：事件类别与边坡风险状态分别计算；
- 专利回放：公开算法示例放在独立的 `patent_replay` 模块中。

## 文件

| 路径 | 内容 |
| --- | --- |
| microcore_algorithms/tilt.py | 六面标定参数接口、温度零偏、重力向量和倾角质量门控 |
| microcore_algorithms/vibration.py | 加速度带通、峰值、RMS、峭度、主频和频带能量占比 |
| microcore_algorithms/velocity.py | ADS131M04 码值、检波器速度、PPV 和主频 |
| microcore_algorithms/classification.py | 可解释事件分类、unknown 拒识和独立风险状态 |
| microcore_algorithms/patent_replay.py | 有专利号标记的隔离回放示例 |
| example_pipeline.py | 合成双节点事件端到端示例 |
| tests/test_algorithms.py | 单元测试 |

## 运行

在仓库根目录执行：

    python3 -m pip install -r research/code/requirements.txt
    python3 research/code/example_pipeline.py
    python3 -m unittest discover -s research/code/tests -v

## 使用边界

1. 示例尚未经过整机校准和系统验证，不得直接用于安全决策。
2. ADS131M04 码值换算采用理想传递函数，仅用于演示。生产版必须应用检波器、模拟前端、ADC、数字均衡、结构和安装的整链路校准传递函数。
3. PPV 滤波和主频计算需依据最终采用的标准、检测机构方法和报告规则冻结。
4. 分类权重是说明性参数，必须用按矿区、台阶、日期分组的真实数据训练和验证。
5. `patent_replay` 中的代码附有专利映射，不表示已完整复现全部权利要求要素。
6. `eventClass` 用于解释事件，`hazardState` 用于表示边坡风险。爆破标签不得删除原始数据，也不得自动将风险降为正常。
