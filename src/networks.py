# -*- coding: utf-8 -*-
"""
网络生成与加载。

提供三类合成网络 (ER 随机图 / BA 无标度 / WS 小世界) 以及一个真实接触网络
(SocioPatterns 小学面对面接触网, Stehlé et al. 2011, PLOS ONE)。

所有网络统一返回二值、无向的 scipy 稀疏邻接矩阵 (CSR), 便于向量化仿真。
"""
import io
import gzip
import os
import numpy as np
import networkx as nx
import scipy.sparse as sp

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def _to_csr(G):
    """取最大连通分量, 转为二值对称 CSR 邻接矩阵, 并重标号为 0..n-1。"""
    if G.number_of_nodes() == 0:
        raise ValueError("empty graph")
    # 最大连通分量
    lcc = max(nx.connected_components(G), key=len)
    G = G.subgraph(lcc).copy()
    G = nx.convert_node_labels_to_integers(G)
    A = nx.to_scipy_sparse_array(G, dtype=np.float64, format="csr", weight=None)
    A.data[:] = 1.0  # 二值化
    A.setdiag(0)
    A.eliminate_zeros()
    return A.tocsr()


def network_stats(A):
    """返回 (N, E, <k>, 度异质性 <k^2>/<k>^2, 最大度, 平均聚类系数 C)。"""
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    e = int(A.nnz // 2)
    k_mean = deg.mean()
    heterogeneity = (deg ** 2).mean() / (k_mean ** 2)
    clustering = nx.average_clustering(nx.from_scipy_sparse_array(A))
    return dict(N=n, E=e, k_mean=float(k_mean),
                k_max=int(deg.max()), heterogeneity=float(heterogeneity),
                clustering=float(clustering))


def make_er(n, k, seed=0):
    """Erdős–Rényi 随机图 G(n, p), p = k/(n-1)。"""
    p = k / (n - 1)
    G = nx.fast_gnp_random_graph(n, p, seed=seed)
    return _to_csr(G)


def make_ba(n, k, seed=0):
    """Barabási–Albert 无标度网络, m = k/2 → <k> ≈ k。"""
    m = max(1, int(round(k / 2)))
    G = nx.barabasi_albert_graph(n, m, seed=seed)
    return _to_csr(G)


def make_ws(n, k, rewire=0.1, seed=0):
    """Watts–Strogatz 小世界网络。"""
    G = nx.watts_strogatz_graph(n, k, rewire, seed=seed)
    return _to_csr(G)


def _load_gexf_gz(path):
    with gzip.open(path, "rb") as f:
        return nx.read_gexf(io.BytesIO(f.read()))


def load_real_primary_school(target_degree=12.0):
    """
    加载 SocioPatterns 小学接触网 (聚合两日), 按累计接触时长(权重)阈值化,
    稀疏化到接近 target_degree 的平均度, 取最大连通分量返回二值 CSR。

    数据: Stehlé J, et al. (2011) High-Resolution Measurements of Face-to-Face
          Contact Patterns in a Primary School. PLoS ONE 6(8): e23176.
          http://www.sociopatterns.org/
    """
    g1 = _load_gexf_gz(os.path.join(DATA_DIR, "sp_school_day1.gexf.gz"))
    g2 = _load_gexf_gz(os.path.join(DATA_DIR, "sp_school_day2.gexf.gz"))
    U = nx.Graph()
    for g in (g1, g2):
        for u, v, d in g.edges(data=True):
            w = float(d.get("count", d.get("weight", 1)) or 1)
            if U.has_edge(u, v):
                U[u][v]["weight"] += w
            else:
                U.add_edge(u, v, weight=w)
    # 按权重选阈值, 使保留后的平均度 ≈ target_degree
    weights = np.array([d["weight"] for _, _, d in U.edges(data=True)])
    n = U.number_of_nodes()
    target_edges = int(target_degree * n / 2)
    if target_edges < U.number_of_edges():
        thr = np.sort(weights)[::-1][target_edges - 1]
        H = nx.Graph()
        H.add_nodes_from(U.nodes())
        for u, v, d in U.edges(data=True):
            if d["weight"] >= thr:
                H.add_edge(u, v)
    else:
        H = U
    return _to_csr(H)


def make_cm_like(A, seed=0):
    """
    (近似)保度随机化(degree-preserving randomization)。

    取网络 A 的度序列, 用配置模型重新连边, 再化简(去自环/平行边)取最大连通分量。
    结果近似保留原网络的度分布(因而近似保留度异质性 ⟨k²⟩/⟨k⟩²; 化简为简单图会使
    高度节点损失少量连边, 度异质性轻微下降), 同时打乱度关联与其他高阶相关结构。
    注: 对 BA 这类本身聚类已极低的网络, 该操作并非"破坏聚类"(无聚类可破坏),
    其作用主要是打乱度关联; 用于隔离"度异质性"这一因素对动力学的作用。
    """
    deg = np.asarray(A.sum(axis=1)).ravel().astype(int).tolist()
    if sum(deg) % 2 == 1:               # 配置模型要求度和为偶
        deg[int(np.argmax(deg))] += 1
    G = nx.configuration_model(deg, seed=seed)   # 多重图
    G = nx.Graph(G)                              # 合并平行边
    G.remove_edges_from(nx.selfloop_edges(G))    # 去自环
    return _to_csr(G)


def build_all_synthetic(n, k, seed=0):
    """返回 {'ER':A, 'BA':A, 'WS':A}。"""
    return {
        "ER": make_er(n, k, seed=seed),
        "BA": make_ba(n, k, seed=seed),
        "WS": make_ws(n, k, rewire=0.1, seed=seed),
    }
