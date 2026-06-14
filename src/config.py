# -*- coding: utf-8 -*-
"""
全局参数配置。

模型参数严格取自 Qiu et al. (2022, PNAS) 的"口罩-疫情共演化"网络模型,
并以权威流行病学数据(COVID-19 的 R0、感染期、口罩效力)进行锚定与说明。

参数来源与依据见 README.md 的"参数与数据来源"一节。
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ModelParams:
    # ---- 疾病动力学 (SIR) ----
    # 恢复率 r = 1/9 /天, 对应平均 9 天感染期 (Qiu et al. 2022; 与 COVID-19 感染期估计一致)
    r: float = 1.0 / 9.0
    # 基准逐对传播概率 p (无口罩时); 实验中扫描该参数
    p: float = 0.03

    # ---- 口罩对传播的折减 ----
    alpha: float = 0.3   # 易感者戴口罩: 传播概率 ×0.3 (Qiu et al. 2022)
    beta: float = 0.1    # 感染者戴口罩: 传播概率 ×0.1 (Qiu et al. 2022)
    #   两者都戴: ×alpha×beta = ×0.03
    #   注: 经验 meta 分析 (Li et al. 2021, OR≈0.38, ~60% 风险下降) 与该量级一致

    # ---- 口罩佩戴行为 (三条件阈值规则, 可逆) ----
    tau1_low: float = 0.3    # 同伴压力阈值 ~ U[0.3, 1.0]
    tau1_high: float = 1.0
    tau2_low: float = 0.001  # 恐惧阈值 ~ U[0.001, 0.15]
    tau2_high: float = 0.15
    p_prosocial: float = 0.01  # 利他者比例 (始终戴口罩)

    # ---- 初始条件 ----
    init_infected_frac: float = 0.002  # 初始感染比例 (随机播种)
    init_infected_min: int = 5         # 至少播种节点数

    # ---- 仿真控制 ----
    max_steps: int = 600     # 单次仿真最大时间步 (天)
    rng_seed: int = 20260606


# 网络规模 (合成网络): 论文用 N=30000,本课程论文为本地可复现性缩小至 N=5000,
# 并在正文中说明有限尺寸效应。平均度 <k>=10 与论文一致。
N_SYNTHETIC: int = 5000
MEAN_DEGREE: int = 10

# 真实网络: SocioPatterns 小学接触网, 按累计接触时长稀疏化到目标平均度
REAL_TARGET_DEGREE: float = 12.0
