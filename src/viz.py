# -*- coding: utf-8 -*-
"""
出版级图表绘制。坐标轴标签用英文 (避免字体问题), 中文图注写在论文正文中。
所有图同时输出 PNG (300 dpi) 与 PDF (矢量)。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = {"ER": "#1f77b4", "BA": "#d62728", "WS": "#2ca02c",
          "CM_BA": "#ff7f0e", "RealSchool": "#9467bd", "ER_null": "#7f7f7f"}
LABELS = {"ER": "ER (random)", "BA": "BA (scale-free)", "WS": "WS (small-world)",
          "CM_BA": "CM (BA degrees, randomized)",
          "RealSchool": "Primary school (real)", "ER_null": "ER null (degree-matched)"}


def _pcrit(df, name, min_drop=0.10):
    """峰后真实低谷(自限临界点)位置;与 experiments.find_critical_points 同口径:
    低谷落在扫描末端或跌幅在噪声内(<=max(min_drop,2*SEM))时视为无真实转变, 返回 (None, None)。"""
    g = df[df.topology == name].sort_values("p").reset_index(drop=True)
    i = int(g["attack_mean"].idxmax())
    j = i + int(g["attack_mean"].iloc[i:].reset_index(drop=True).idxmin())
    drop = float(g.loc[i, "attack_mean"] - g.loc[j, "attack_mean"])
    sem = float(g.loc[j, "attack_sem"]) if "attack_sem" in g.columns else 0.0
    if j >= len(g) - 1 or drop <= max(min_drop, 2.0 * sem):
        return None, None
    return float(g.loc[j, "p"]), float(g.loc[j, "attack_mean"])


def set_style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "legend.fontsize": 9.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 5,
    })


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  [fig] saved {name}.png / .pdf")


# ---------------------------------------------------------------- Fig 1 schematic
def fig_schematic():
    set_style()
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                     linewidth=1.5, edgecolor="black", facecolor=fc, alpha=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=13, fontweight="bold")

    def arrow(x1, y1, x2, y2, text="", color="black", rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     mutation_scale=16, lw=1.8, color=color,
                     connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.28, text, ha="center",
                    fontsize=9.5, color=color)

    # SIR row
    box(0.4, 3.0, 1.5, 1.0, "S", "#9ecae1")
    box(4.0, 3.0, 1.5, 1.0, "I", "#fc9272")
    box(7.6, 3.0, 1.5, 1.0, "R", "#a1d99b")
    arrow(1.9, 3.5, 4.0, 3.5, "infection  p·α·β", "#b30000")
    arrow(5.5, 3.5, 7.6, 3.5, "recovery  r=1/9", "#006d2c")

    # behavior box
    box(2.6, 0.5, 4.6, 1.1, "Mask behavior (reversible):\npeer pressure · fear · prosociality",
        "#fee391")
    # feedback arrows
    arrow(4.75, 3.0, 4.9, 1.6, "", "#7a7a7a", rad=0.0)
    ax.text(5.15, 2.3, "prevalence\n→ fear", fontsize=9, color="#555")
    arrow(4.2, 1.6, 3.0, 3.0, "", "#7a7a7a", rad=0.0)
    ax.text(2.7, 2.35, "masks ↓\ntransmission", fontsize=9, color="#555")

    ax.text(5.0, 4.6, "Coupled mask–epidemic dynamics on a network",
            ha="center", fontsize=12.5, fontweight="bold")
    _save(fig, "fig1_schematic")


# ---------------------------------------------------------------- Fig 2 main result
def fig_attack_vs_p(df, crit=None):
    set_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for name in ["ER", "BA", "WS"]:
        g = df[df.topology == name].sort_values("p")
        m = g["attack_mean"].values
        ci = 1.96 * g["attack_sem"].values
        ax.plot(g["p"], m, "-o", color=COLORS[name], label=LABELS[name])
        ax.fill_between(g["p"], m - ci, m + ci, color=COLORS[name], alpha=0.18)
    if crit is not None:
        for _, r in crit.iterrows():
            # 仅标注存在真实自限转变的拓扑 (WS 在范围内无转变 -> p_crit 为 NaN, 跳过)
            if not bool(r.get("transition", True)) or np.isnan(r.p_crit):
                continue
            ax.scatter([r.p_crit], [r.attack_min], marker="v", s=90,
                       color=COLORS[r.topology], edgecolor="black", zorder=5)
    ax.set_xlabel("Transmission probability per contact, $p$")
    ax.set_ylabel(r"Attack rate $\kappa$ (final fraction ever infected)")
    ax.set_title("Behaviour-induced critical transition shifts with topology")
    ax.legend(frameon=False, loc="lower left")
    ax.set_ylim(0, 1.0)
    ax.annotate("self-limiting\ncollapse (▼ critical $p$)", xy=(0.25, 0.34),
                xytext=(0.33, 0.18), fontsize=9.5, color="#333",
                arrowprops=dict(arrowstyle="->", color="#333"))
    _save(fig, "fig2_attack_vs_p")


# ---------------------------------------------------------------- Fig 3 time series
def fig_timeseries(npz_path):
    set_style()
    d = np.load(npz_path)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=False)
    panels = [("prev1", "mask1", "p_first", "waves1",
               "First regime: multiple waves"),
              ("prev2", "mask2", "p_second", "waves2",
               "Second regime: single self-limiting wave")]
    for ax, (pk, mk, pp, wv, title) in zip(axes, panels):
        prev = d[pk]; mask = d[mk]; t = np.arange(len(prev))
        ax.plot(t, prev, color="#fc4e2a", label="Infectious prevalence $I(t)/N$")
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Prevalence", color="#fc4e2a")
        ax.tick_params(axis="y", labelcolor="#fc4e2a")
        ax.set_title(f"{title}\n($p$={float(d[pp]):.2f}, waves={int(d[wv])})")
        ax2 = ax.twinx(); ax2.grid(False)
        ax2.plot(t, mask, color="#2171b5", ls="--", label="Mask-wearing $\\eta(t)$")
        ax2.set_ylabel("Mask-wearing fraction", color="#2171b5")
        ax2.tick_params(axis="y", labelcolor="#2171b5")
        ax2.set_ylim(0, 1.0)
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], frameon=False,
                  loc="upper right", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig3_timeseries")


# ---------------------------------------------------------------- Fig 4 mechanism
def fig_mechanism(df):
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    metrics = [("waves_mean", "Number of epidemic waves"),
               ("duration_mean", "Epidemic duration (days)"),
               ("mask_mean", "Mean mask-wearing fraction")]
    for ax, (col, ylab) in zip(axes, metrics):
        for name in ["ER", "BA", "WS"]:
            g = df[df.topology == name].sort_values("p")
            ax.plot(g["p"], g[col], "-o", color=COLORS[name], label=LABELS[name])
        ax.set_xlabel("Transmission probability $p$")
        ax.set_ylabel(ylab)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig4_mechanism")


# ---------------------------------------------------------------- Fig 6 disentangle
def fig_disentangle(df1, df_cm, het):
    """
    (a) BA vs 其保度随机化 CM_BA vs ER 的攻击率曲线: 隔离度异质性。
    (b) 临界点 p_crit 随度异质性的变化: BA/CM_BA/ER 共线, WS 为(同质但高聚类)离群点。
    het: dict topology -> 度异质性。
    """
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    # (a)
    ax = axes[0]
    g = df1[df1.topology == "BA"].sort_values("p")
    ax.plot(g["p"], g["attack_mean"], "-o", color=COLORS["BA"], label=LABELS["BA"])
    g = df_cm.sort_values("p")
    ax.plot(g["p"], g["attack_mean"], "--s", color=COLORS["CM_BA"],
            label=LABELS["CM_BA"], markersize=4)
    g = df1[df1.topology == "ER"].sort_values("p")
    ax.plot(g["p"], g["attack_mean"], "-^", color=COLORS["ER"], label=LABELS["ER"])
    ax.set_xlabel("Transmission probability $p$")
    ax.set_ylabel(r"Attack rate $\kappa$")
    ax.set_title("(a) Degree-preserving randomization keeps the early transition")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5); ax.set_ylim(0, 1.0)
    # (b) 仅对存在真实自限转变的网络(ER/BA/CM_BA)画 p_crit vs 度异质性 + 趋势;
    #     WS 同质但高聚类, 在考察范围内无自限转变, 单独标注于顶部(p_crit 不存在)。
    ax = axes[1]
    comb = {**{n: df1 for n in ["ER", "BA"]}, "CM_BA": df_cm}
    trend = []
    for name in ["ER", "BA", "CM_BA"]:
        pc, _ = _pcrit(comb[name], name)
        h = het.get(name, float("nan"))
        ax.scatter([h], [pc], s=130, color=COLORS[name],
                   edgecolor="black", zorder=5, marker="o")
        # BA 与 CM_BA 的 p_crit 相同(0.22)、x 仅微差, 标签需上下错开以免叠印
        off = {"ER": (8, 6), "BA": (6, 10), "CM_BA": (6, -18)}.get(name, (8, 6))
        ax.annotate(name, (h, pc), textcoords="offset points", xytext=off, fontsize=9.5)
        trend.append((h, pc))
    trend.sort()
    xs = [t[0] for t in trend]; ys = [t[1] for t in trend]
    ax.plot(xs, ys, ":", color="#555", lw=1.3, zorder=1)
    # WS: 无自限转变 -> 画在顶部(代表 p_crit 超出考察范围/不存在)并标注
    h_ws = het.get("WS", float("nan"))
    ax.scatter([h_ws], [0.64], s=130, color=COLORS["WS"],
               edgecolor="black", zorder=5, marker="D")
    ax.annotate("WS: no transition\n($\\kappa$ stays high)", (h_ws, 0.64),
                textcoords="offset points", xytext=(6, -4), fontsize=8.5,
                color=COLORS["WS"])
    ax.set_ylim(0.15, 0.70)
    ax.set_xlabel(r"Degree heterogeneity $\langle k^2\rangle/\langle k\rangle^2$")
    ax.set_ylabel(r"Critical point $p_{\mathrm{crit}}$")
    ax.set_title("(b) Within-family, $p_{\\mathrm{crit}}$ falls with heterogeneity;\nWS (homogeneous, high-clustering) shows no transition")
    fig.tight_layout()
    _save(fig, "fig6_disentangle")


# ---------------------------------------------------------------- Fig 5 real network
def fig_real_network(df, A_real):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    # (a) attack vs p
    ax = axes[0]
    for name in ["RealSchool", "ER_null"]:
        g = df[df.topology == name].sort_values("p")
        m = g["attack_mean"].values; ci = 1.96 * g["attack_sem"].values
        ax.plot(g["p"], m, "-o", color=COLORS[name], label=LABELS[name])
        ax.fill_between(g["p"], m - ci, m + ci, color=COLORS[name], alpha=0.18)
    ax.set_xlabel("Transmission probability $p$")
    ax.set_ylabel(r"Attack rate $\kappa$")
    ax.set_title("(a) Real contact network vs degree-matched random graph")
    ax.legend(frameon=False, loc="lower left"); ax.set_ylim(0, 1.0)
    # (b) degree distribution
    ax = axes[1]
    deg = np.asarray(A_real.sum(axis=1)).ravel()
    ax.hist(deg, bins=20, color=COLORS["RealSchool"], alpha=0.8, edgecolor="white")
    ax.axvline(deg.mean(), color="black", ls="--", lw=1.5,
               label=f"mean degree = {deg.mean():.1f}")
    ax.set_xlabel("Node degree $k$"); ax.set_ylabel("Count")
    ax.set_title("(b) Degree distribution of the real network")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "fig5_real_network")
