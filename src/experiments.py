# -*- coding: utf-8 -*-
"""
实验套件。

实验1 (主结果): 三种拓扑 (ER/BA/WS) 上扫描传播率 p 的攻击率曲线,
                附带波数、持续时间、平均口罩率等机制指标。
实验2 (机制):   第一 regime (多波) 与第二 regime (单波) 的代表性时间序列。
实验3 (真实网络): SocioPatterns 小学接触网上的攻击率曲线, 与同规模随机图对照。
实验4 (解耦):   对 BA 做(近似)保度随机化(CM_BA), 隔离度异质性对临界点位置的作用。

结果以 CSV 落盘到 results/data/。
"""
import os
import numpy as np
import pandas as pd

from model import simulate, simulate_many
import networks as nk

RES_DATA = os.path.join(os.path.dirname(__file__), "..", "results", "data")
os.makedirs(RES_DATA, exist_ok=True)


def _summary(results):
    ar = np.array([r.attack_rate for r in results])
    return dict(
        attack_mean=ar.mean(),
        attack_sem=ar.std(ddof=1) / np.sqrt(len(ar)) if len(ar) > 1 else 0.0,
        peak_mean=np.mean([r.peak_prevalence for r in results]),
        waves_mean=np.mean([r.n_waves for r in results]),
        duration_mean=np.mean([r.duration for r in results]),
        mask_mean=np.mean([r.mask_frac.mean() for r in results]),
    )


def exp_attack_rate_vs_p(networks_dict, params, p_values, n_reps=24, base_seed=1000):
    """实验1: 各拓扑下 attack rate / 波数 / 持续期 / 口罩率 vs p。"""
    rows = []
    for name, A in networks_dict.items():
        deg = np.asarray(A.sum(axis=1)).ravel()
        for p in p_values:
            res = simulate_many(A, params, p=p, n_reps=n_reps, base_seed=base_seed)
            s = _summary(res)
            s.update(topology=name, p=p)
            rows.append(s)
            print(f"  [exp1] {name:3s} p={p:.3f}  attack={s['attack_mean']:.3f} "
                  f"waves={s['waves_mean']:.1f} mask={s['mask_mean']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DATA, "exp1_attack_vs_p.csv"), index=False)
    return df


def find_critical_points(df, min_drop=0.10):
    """对每个拓扑, 找攻击率的峰 (p_peak) 及 (若存在) 自限临界点 (p_crit)。

    仅当峰后出现一个**真实低谷**才认定发生了自限临界转变并记其位置为 p_crit:
      (i) 峰后最小值不落在扫描末端 (其后存在回升, 以确认这是低谷而非"还没扫到");
      (ii) 跌幅超过启发式噪声阈值 (drop > max(min_drop, 2*SEM); 此处 SEM 取低谷点, 非正式显著性检验)。
    否则 (如攻击率在考察范围内持续高位/单调饱和) 记 transition=False、p_crit=NaN,
    避免把"扫描截断"误读为"临界转变"。
    """
    out = []
    for name, g in df.groupby("topology"):
        g = g.sort_values("p").reset_index(drop=True)
        i_peak = int(g["attack_mean"].idxmax())
        tail = g.iloc[i_peak:]
        i_min = int(tail["attack_mean"].idxmin())
        drop = float(g.loc[i_peak, "attack_mean"] - g.loc[i_min, "attack_mean"])
        sem_min = float(g.loc[i_min, "attack_sem"]) if "attack_sem" in g.columns else 0.0
        is_transition = (i_min < len(g) - 1) and (drop > max(min_drop, 2.0 * sem_min))
        rec = dict(
            topology=name,
            p_peak=float(g.loc[i_peak, "p"]), attack_peak=float(g.loc[i_peak, "attack_mean"]),
            transition=bool(is_transition),
        )
        if is_transition:
            rec.update(p_crit=float(g.loc[i_min, "p"]),
                       attack_min=float(g.loc[i_min, "attack_mean"]), drop=drop)
        else:
            rec.update(p_crit=float("nan"), attack_min=float("nan"), drop=float("nan"))
        out.append(rec)
    return pd.DataFrame(out)


def exp_timeseries(A, params, p_first, p_second, seed=7):
    """实验2: 两个 regime 的代表性时间序列 (患病率 + 口罩率)。"""
    # 选若干种子, 取一条具代表性 (波数典型) 的轨迹
    def representative(p, want_multi):
        best = None
        for s in range(seed, seed + 12):
            r = simulate(A, params, p=p, seed=s)
            score = r.n_waves if want_multi else -r.n_waves
            if best is None or score > best[0]:
                best = (score, r)
        return best[1]
    r1 = representative(p_first, want_multi=True)
    r2 = representative(p_second, want_multi=False)
    np.savez(os.path.join(RES_DATA, "exp2_timeseries.npz"),
             p_first=p_first, prev1=r1.prevalence, mask1=r1.mask_frac, waves1=r1.n_waves,
             p_second=p_second, prev2=r2.prevalence, mask2=r2.mask_frac, waves2=r2.n_waves)
    return r1, r2


def exp_disentangle(A_ba, params, p_values, n_reps=24, base_seed=3000):
    """
    解耦实验: 对 BA 无标度网络做保度随机化(CM_BA), 比较其攻击率曲线。
    若 CM_BA 仍像 BA 一样早转变, 则证明驱动临界点左移的是"度异质性"本身,
    而非 BA 的聚类/度关联等其他特性。
    """
    A_cm = nk.make_cm_like(A_ba, seed=7)
    rows = []
    for p in p_values:
        res = simulate_many(A_cm, params, p=p, n_reps=n_reps, base_seed=base_seed)
        s = _summary(res); s.update(topology="CM_BA", p=p)
        rows.append(s)
        print(f"  [exp4] CM_BA p={p:.3f}  attack={s['attack_mean']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DATA, "exp4_disentangle.csv"), index=False)
    return df, nk.network_stats(A_cm)


def exp_real_network(A_real, params, p_values, n_reps=24, base_seed=2000):
    """实验3: 真实小学接触网 vs 同规模/同平均度随机图 的攻击率曲线。"""
    n = A_real.shape[0]
    k = float(np.asarray(A_real.sum(axis=1)).ravel().mean())
    A_null = nk.make_er(n, k, seed=42)  # 同规模、同平均度的 ER 随机零模型(仅匹配 N 与平均度)
    nets = {"RealSchool": A_real, "ER_null": A_null}
    rows = []
    for name, A in nets.items():
        for p in p_values:
            res = simulate_many(A, params, p=p, n_reps=n_reps, base_seed=base_seed)
            s = _summary(res); s.update(topology=name, p=p)
            rows.append(s)
            print(f"  [exp3] {name:10s} p={p:.3f}  attack={s['attack_mean']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DATA, "exp3_real_network.csv"), index=False)
    return df, nk.network_stats(A_real), nk.network_stats(A_null)
