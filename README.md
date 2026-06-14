# 网络拓扑如何塑造口罩—疫情共演化

> 复杂系统课程论文配套代码库 · 行为-疾病耦合模型中临界转变的拓扑稳健性研究

本项目复现并扩展了 Qiu 等(2022, *PNAS*)提出的"口罩佩戴—疫情共演化"网络模型,
系统考察其涌现的**非单调攻击率临界转变**对网络拓扑的稳健性,并在真实接触网络上验证。

**核心发现:** 该非单调自限临界转变在 **ER、BA 及真实接触网络**上出现,而**均匀但高聚类的
WS 在所考察范围内并未自限**;转变是否发生及其位置**强烈依赖网络拓扑**——度异质性越高
(BA 无标度网络),集体戴口罩响应触发越早、攻击率在更低传染性下即骤降。用**(近似)保度
随机化(配置模型)**做受控解耦,表明在无标度族内是**度异质性**(而非度关联等高阶结构)控制
临界点位置;而 WS 与真实网络(实测聚类显著更高)则**初步、定性地提示聚类/局域性可能是
削弱自限的第二个调制因素**。异质网络的枢纽节点可作为"早期预警放大器"(解释性假说)。
这体现了复杂系统中**结构决定动力学**的核心思想。

---

## 一键复现

```bash
pip install -r requirements.txt

python run_all.py            # 完整运行(论文所用设置: N=5000, 24 次重复, 21 个 p)
python run_all.py --fast     # 快速冒烟(小网络/少重复, 约 1 分钟, 验证流程)
```

运行后产物:

```
results/figures/   fig1..fig6  (PNG 300dpi + PDF 矢量)
results/data/      exp1_attack_vs_p.csv, exp3_real_network.csv,
                   exp4_disentangle.csv, exp2_timeseries.npz, summary.txt
```

> 说明:`results/` 下的图与数据均由 `run_all.py` 自动生成;本仓库已附一份生成结果,便于直接查看与核对。

---

## 模型简述

在网络 G=(V,E) 上同时演化两套动力学:

- **疾病层(SIR):** S →(感染)→ I →(恢复率 r)→ R。易感者 i 当步被一条 S–I 边
  感染的概率受双方口罩状态折减:`P_inf(i) = 1 − Π_{j∈I∩N(i)} [1 − p·a_i·b_j]`,
  其中 a_i=α(i 戴口罩)否则 1;b_j=β(j 戴口罩)否则 1。
- **行为层(可逆,同步):** 个体戴口罩当且仅当满足任一条件——(i)**同伴压力**:
  戴口罩邻居比例 > τ₁;(ii)**恐惧**:全局感染比例 > τ₂;(iii)**利他**:恒戴型。

全网状态以稀疏邻接矩阵的矩阵—向量乘法同步更新,单步复杂度 O(|E|),普通笔记本
即可在数分钟内完成上千次随机仿真。

---

## 目录结构

```
mask_epidemic_project/
├── run_all.py              # 一键编排: 跑全部实验 + 出图
├── requirements.txt
├── README.md
├── src/
│   ├── config.py           # 全局参数(取自原文 + 权威数据锚定)
│   ├── networks.py         # ER/BA/WS 生成器 + 真实网络加载/稀疏化
│   ├── model.py            # 向量化耦合 SIR + 三条件戴口罩模型
│   ├── experiments.py      # 实验1-4 + 临界点检测
│   └── viz.py              # 出版级绘图(fig1-6)
├── data/                   # SocioPatterns 小学接触网(GEXF, 见下方许可)
└── results/
    ├── figures/            # fig1_schematic .. fig6_disentangle
    └── data/               # CSV / npz / summary.txt
```

---

## 实验

| 实验 | 内容 | 图 |
|------|------|----|
| 1 | ER/BA/WS 上扫描 p 的攻击率曲线 + 波数/持续时间/口罩率 | 图2、图4 |
| 2 | 第一/第二 regime 的代表性时间序列(多波 vs 单波自限) | 图3 |
| 3 | 真实小学接触网络上的外部检验,与同规模、同平均度 ER 随机零模型对照 | 图5 |
| 4 | **(近似)保度随机化(配置模型)解耦**:隔离度异质性对临界点位置的作用 | 图6 |

---

## 参数与数据来源(权威锚定)

| 符号 | 取值 | 依据 |
|------|------|------|
| r(恢复率) | 1/9 ≈ 0.111 | Qiu 等 2022;新冠感染期 ≈ 9 天 |
| α(易感者戴罩折减) | 0.30 | Qiu 等 2022 |
| β(感染者戴罩折减) | 0.10 | Qiu 等 2022 |
| τ₁(同伴压力阈值) | U[0.3, 1.0] | Qiu 等 2022 |
| τ₂(恐惧阈值) | U[0.001, 0.15] | Qiu 等 2022 |
| 利他比例 | 0.01 | Qiu 等 2022 |
| p(传播概率) | 扫描 0.01–0.6 | 对应 R₀≈0.9–5+;COVID 祖先株 R₀≈2.5–3 ↔ p≈0.03 |
| 口罩效力(校核) | ≈60% 风险下降(OR 0.38) | Li 等 2021 meta 分析 |

**真实网络数据:** SocioPatterns 法国小学面对面接触网络
(Stehlé et al., *PLoS ONE* 2011)。来源 <http://www.sociopatterns.org/>,
依 **CC BY-NC-SA 3.0** 许可使用,仅用于学术研究。

---

## 主要参考文献

- Qiu Z, et al. Understanding the coevolution of mask wearing and epidemics: A network perspective. *PNAS* 2022, 119(26): e2123355119.（复现对象)
- Stehlé J, et al. High-resolution measurements of face-to-face contact patterns in a primary school. *PLoS ONE* 2011, 6(8): e23176.（真实数据）
- Wang Z, et al. Coupled disease–behavior dynamics on complex networks: A review. *Physics of Life Reviews* 2015, 15: 1-29.

完整参数依据与参考文献见配套课程论文。

---

## 许可

- **代码**:MIT License(见 [`LICENSE`](LICENSE))。
- **数据**(`data/`):SocioPatterns 小学接触网,版权归原作者,依 **CC BY-NC-SA 3.0** 许可,仅供学术研究、非商业使用。
