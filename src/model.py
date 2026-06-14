# -*- coding: utf-8 -*-
"""
口罩佩戴行为 × 疾病传播 的耦合动力学模型 (网络上的随机仿真)。

忠实复现 Qiu et al. (2022, PNAS) "Understanding the coevolution of mask
wearing and epidemics: A network perspective" 的核心机制:

  疾病层 (SIR):
    S --(感染)--> I --(以 r 恢复)--> R
    易感者 i 在一个时间步内被一条 S-I 边感染的概率随双方口罩状态折减:
        p_eff = p * (alpha if i 戴口罩) * (beta if 感染邻居戴口罩)
    i 当步逃逸总概率 = ∏_{感染邻居 j} (1 - p_eff_ij)

  行为层 (口罩, 同步更新, 可逆):
    个体在某步戴口罩 当且仅当 满足以下任一条件:
      (1) 同伴压力: 戴口罩邻居比例 > tau1_i   (tau1_i ~ U[0.3,1.0])
      (2) 恐惧:     当前全局感染比例 > tau2_i  (tau2_i ~ U[0.001,0.15])
      (3) 利他:     个体为利他型 (比例 p_prosocial, 恒戴)

实现采用 scipy 稀疏邻接的矩阵-向量乘法对全网同步更新, 复杂度 O(E)/步,
使普通笔记本即可在数分钟内完成成百上千次仿真。
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class SimResult:
    attack_rate: float          # 最终累计感染比例 (1 - S_end/N)
    prevalence: np.ndarray      # 各步当前感染比例 I(t)/N
    mask_frac: np.ndarray       # 各步戴口罩比例 η(t)
    duration: int               # 流行持续时间 (最后一步 I>0 的时刻)
    peak_prevalence: float      # 感染比例峰值
    n_waves: int                # 感染波数 (峰的个数)


def _count_waves(prevalence, min_prom_frac=0.05, min_height_frac=0.05, abs_floor=0.005):
    """用峰检测统计感染波数。

    峰需同时满足两类阈值: (i) 相对峰值的显著度/高度 (min_*_frac), 以及
    (ii) 一个绝对患病率下限 abs_floor (默认 0.5% 同时在感染)。后者用于避免
    在近乎熄灭的疫情中 (瞬时患病率仅噪声量级) 把随机微扰误计为多个"波"——
    若无此下限, 低传染性下极小的患病率波动会被相对阈值放大成数十个伪波。
    """
    from scipy.signal import find_peaks
    if len(prevalence) < 3 or prevalence.max() <= 0:
        return 0
    peak = prevalence.max()
    if peak < abs_floor:          # 整条轨迹都在噪声量级, 不构成可辨识的波
        return 0
    height = max(min_height_frac * peak, abs_floor)
    prom = max(min_prom_frac * peak, abs_floor)
    peaks, _ = find_peaks(prevalence, prominence=prom, height=height)
    return int(len(peaks))


def simulate(A, params, p=None, seed=0, degree=None):
    """
    在邻接矩阵 A (CSR, 二值对称) 上运行一次耦合仿真。

    A      : scipy.sparse CSR 邻接
    params : ModelParams
    p      : 传播概率 (None 则用 params.p)
    seed   : 随机种子
    degree : 预计算的度向量 (可选, 加速)
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    p = params.p if p is None else p

    if degree is None:
        degree = np.asarray(A.sum(axis=1)).ravel()
    deg_safe = np.where(degree > 0, degree, 1.0)

    # 个体异质阈值与类型 (固定)
    tau1 = rng.uniform(params.tau1_low, params.tau1_high, n)
    tau2 = rng.uniform(params.tau2_low, params.tau2_high, n)
    prosocial = rng.random(n) < params.p_prosocial

    # 初始状态: 0=S, 1=I, 2=R
    status = np.zeros(n, dtype=np.int8)
    n_seed = max(params.init_infected_min, int(params.init_infected_frac * n))
    seeds = rng.choice(n, size=min(n_seed, n), replace=False)
    status[seeds] = 1

    mask = prosocial.copy()  # 初始仅利他者戴口罩

    prevalence_hist = []
    mask_hist = []

    max_steps = params.max_steps
    for t in range(max_steps):
        infected = status == 1
        susceptible = status == 0
        n_inf = infected.sum()
        prev = n_inf / n
        prevalence_hist.append(prev)
        mask_hist.append(mask.mean())

        if n_inf == 0:
            break

        # ---- 行为层: 基于上一步信息同步决定本步口罩 (可逆) ----
        masked_nbr = A.dot(mask.astype(np.float64))
        peer = (masked_nbr / deg_safe) > tau1
        fear = prev > tau2          # 标量与逐节点阈值比较 -> 布尔数组
        mask = peer | fear | prosocial

        # ---- 疾病层: S->I 传播 ----
        inf_masked = (infected & mask).astype(np.float64)
        inf_unmasked = (infected & (~mask)).astype(np.float64)
        n_m = A.dot(inf_masked)     # 戴口罩的感染邻居数
        n_u = A.dot(inf_unmasked)   # 未戴口罩的感染邻居数
        a = np.where(mask, params.alpha, 1.0)   # 易感者自身口罩折减
        # 逃逸概率: 对戴罩感染邻居 (1-p*a*beta), 对未戴罩感染邻居 (1-p*a)
        escape = np.power(1.0 - p * a * params.beta, n_m) * \
                 np.power(1.0 - p * a, n_u)
        prob_inf = 1.0 - escape
        new_inf = susceptible & (rng.random(n) < prob_inf)

        # ---- 疾病层: I->R 恢复 (作用于步初的感染者) ----
        recover = infected & (rng.random(n) < params.r)

        # ---- 同步更新状态 ----
        status[recover] = 2
        status[new_inf] = 1

    prevalence_hist = np.array(prevalence_hist)
    mask_hist = np.array(mask_hist)
    s_end = (status == 0).sum()
    attack = 1.0 - s_end / n
    duration = int(np.max(np.nonzero(prevalence_hist > 0)[0])) if (prevalence_hist > 0).any() else 0

    return SimResult(
        attack_rate=float(attack),
        prevalence=prevalence_hist,
        mask_frac=mask_hist,
        duration=duration,
        peak_prevalence=float(prevalence_hist.max()),
        n_waves=_count_waves(prevalence_hist),
    )


def simulate_many(A, params, p, n_reps=24, base_seed=0):
    """对同一 (网络, p) 重复多次, 返回结果列表。"""
    degree = np.asarray(A.sum(axis=1)).ravel()
    out = []
    for i in range(n_reps):
        out.append(simulate(A, params, p=p, seed=base_seed + i, degree=degree))
    return out
