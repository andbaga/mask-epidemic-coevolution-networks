# -*- coding: utf-8 -*-
"""
一键复现: 运行全部实验, 生成全部图表与结果 CSV。

    python run_all.py            # 完整运行 (论文所用设置)
    python run_all.py --fast     # 快速冒烟 (小网络/少重复, 验证流程)

输出:
    results/figures/  fig1..fig5  (PNG + PDF)
    results/data/     exp1/exp3 CSV, exp2 时间序列, summary.txt
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from config import ModelParams, N_SYNTHETIC, MEAN_DEGREE, REAL_TARGET_DEGREE
import networks as nk
import experiments as ex
import viz

RES_DATA = os.path.join(os.path.dirname(__file__), "results", "data")


def main(fast=False):
    params = ModelParams()
    if fast:
        N, REPS = 1500, 6
        p_values = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50]
    else:
        N, REPS = N_SYNTHETIC, 24
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12,
                    0.14, 0.16, 0.18, 0.20, 0.22, 0.25, 0.28, 0.32, 0.36,
                    0.42, 0.50, 0.60]
    print(f"== config: N={N}, reps={REPS}, {len(p_values)} p-values, fast={fast} ==")

    # 合成网络
    print("Building synthetic networks ...")
    nets = nk.build_all_synthetic(N, MEAN_DEGREE, seed=1)
    net_stats = {k: nk.network_stats(A) for k, A in nets.items()}
    for k, s in net_stats.items():
        print(f"  {k}: {s}")

    # 实验1: 攻击率 vs p
    print("Experiment 1: attack rate vs p across topologies ...")
    df1 = ex.exp_attack_rate_vs_p(nets, params, p_values, n_reps=REPS)
    crit = ex.find_critical_points(df1)
    print("Critical points:\n", crit.to_string(index=False))

    # 实验4: 保度随机化, 隔离"度异质性"这一因素
    print("Experiment 4: degree-preserving randomization (disentangle heterogeneity) ...")
    df4, cm_stats = ex.exp_disentangle(nets["BA"], params, p_values, n_reps=REPS)
    print("  CM_BA:", cm_stats)

    # 实验2: 时间序列 (用 BA, 第一/第二 regime)
    print("Experiment 2: representative time series (BA) ...")
    ex.exp_timeseries(nets["BA"], params, p_first=0.08, p_second=0.30, seed=7)

    # 实验3: 真实网络
    print("Experiment 3: real primary-school contact network ...")
    A_real = nk.load_real_primary_school(target_degree=REAL_TARGET_DEGREE)
    df3, real_stats, null_stats = ex.exp_real_network(A_real, params, p_values, n_reps=REPS)
    print("  real:", real_stats, "\n  null:", null_stats)

    # 图表
    print("Generating figures ...")
    viz.fig_schematic()
    viz.fig_attack_vs_p(df1, crit)
    viz.fig_timeseries(os.path.join(RES_DATA, "exp2_timeseries.npz"))
    viz.fig_mechanism(df1)
    viz.fig_real_network(df3, A_real)
    het = {k: net_stats[k]["heterogeneity"] for k in ["ER", "BA", "WS"]}
    het["CM_BA"] = cm_stats["heterogeneity"]
    viz.fig_disentangle(df1, df4, het)

    # 汇总
    with open(os.path.join(RES_DATA, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("=== Network statistics ===\n")
        for k, s in net_stats.items():
            f.write(f"{k}: {s}\n")
        f.write(f"CM_BA: {cm_stats}\n")
        f.write(f"RealSchool: {real_stats}\nER_null: {null_stats}\n\n")
        f.write("=== Critical points (attack-rate peak -> self-limiting min) ===\n")
        f.write(crit.to_string(index=False) + "\n")
    print("Done. See results/figures and results/data/summary.txt")
    return df1, crit, df3, net_stats, real_stats, null_stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    main(fast=args.fast)
