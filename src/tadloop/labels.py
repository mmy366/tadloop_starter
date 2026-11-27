"""标签：由边界生成区间、两个 caller 的共识 loop、角点 loop 分类、高斯热图。

坐标约定：所有位置都是 5 kb bin 的整数下标；loop 和区间顶点用 (i, j) 表示，i < j。
依赖：numpy、pandas、scipy。
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


# ----------------------------------------------------------------------------- 匹配
def match_points(a: np.ndarray, b: np.ndarray, tol: int = 2) -> list[tuple[int, int]]:
    """一对一匹配两组二维点（Chebyshev 距离 <= tol），先保证匹配数最多，再让总距离最小。

    a: (n, 2)，b: (m, 2)。返回匹配上的下标对 [(ia, ib), ...]。
    只对 tol 范围内有邻居的点建代价矩阵，避免 n×m 过大。
    """
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return []
    tree = cKDTree(b)
    cand = tree.query_ball_point(a, r=tol + 1e-9, p=np.inf)
    rows = [i for i, c in enumerate(cand) if c]
    cols = sorted({j for c in cand for j in c})
    if not rows:
        return []
    col_pos = {j: k for k, j in enumerate(cols)}
    big = tol * min(len(rows), len(cols)) + 1.0
    cost = np.full((len(rows), len(cols)), big)
    for r, i in enumerate(rows):
        for j in cand[i]:
            cost[r, col_pos[j]] = np.max(np.abs(a[i] - b[j]))
    rr, cc = linear_sum_assignment(cost)
    return [(rows[r], cols[c]) for r, c in zip(rr, cc) if cost[r, c] <= tol]


# ----------------------------------------------------------------------------- 区间
def domains_from_boundaries(
    boundaries: dict[int, np.ndarray],
    min_bins: int = 20,
    max_bins: int = 400,
    mask: np.ndarray | None = None,
    max_masked: float = 0.3,
    merge_tol: int = 2,
) -> pd.DataFrame:
    """同一绝缘窗口下相邻两个边界组成一个区间；多个窗口的区间合并（顶点相距 <= merge_tol 视为同一个）。

    boundaries: {窗口(bp): 排好序的边界 bin 下标数组}
    返回列：i（起点边界 bin）、j（终点边界 bin）、windows（支持它的窗口，逗号分隔）。
    min_bins/max_bins 默认对应 100 kb 到 2 Mb（5 kb bin）。
    """
    rows = []
    for w, bs in sorted(boundaries.items()):
        bs = np.unique(np.asarray(bs, dtype=int))
        for i, j in itertools.pairwise(bs):
            if not (min_bins <= j - i <= max_bins):
                continue
            if mask is not None and mask[i : j + 1].mean() > max_masked:
                continue
            rows.append((int(i), int(j), int(w)))
    if not rows:
        return pd.DataFrame(columns=["i", "j", "windows"])
    df = pd.DataFrame(rows, columns=["i", "j", "w"]).sort_values(["w", "i"]).reset_index(drop=True)
    kept: list[list] = []  # [i, j, set(windows)]
    for i, j, w in df.itertuples(index=False):
        for k in kept:
            if abs(k[0] - i) <= merge_tol and abs(k[1] - j) <= merge_tol:
                k[2].add(w)
                break
        else:
            kept.append([i, j, {w}])
    return pd.DataFrame(
        {
            "i": [k[0] for k in kept],
            "j": [k[1] for k in kept],
            "windows": [",".join(str(x) for x in sorted(k[2])) for k in kept],
        }
    )


# ----------------------------------------------------------------------------- loop
def consensus_loops(calls_a: pd.DataFrame, calls_b: pd.DataFrame, tol: int = 2):
    """两个 caller 的共识 loop。输入列：chrom, i, j（bin 下标，i < j）。

    返回 (consensus, single)：consensus 的坐标取两次调用的平均（四舍五入）；
    single 是只被一个 caller 报告的 loop（带 caller 列），训练时屏蔽、评测时忽略。
    """
    cons, single = [], []
    for chrom in sorted(set(calls_a["chrom"]) | set(calls_b["chrom"])):
        a = calls_a.loc[calls_a["chrom"] == chrom, ["i", "j"]].to_numpy()
        b = calls_b.loc[calls_b["chrom"] == chrom, ["i", "j"]].to_numpy()
        pairs = match_points(a, b, tol)
        ua = set(range(len(a))) - {p[0] for p in pairs}
        ub = set(range(len(b))) - {p[1] for p in pairs}
        for ia, ib in pairs:
            i, j = np.rint((a[ia] + b[ib]) / 2.0).astype(int)
            cons.append((chrom, int(i), int(j)))
        single += [(chrom, int(a[k][0]), int(a[k][1]), "A") for k in sorted(ua)]
        single += [(chrom, int(b[k][0]), int(b[k][1]), "B") for k in sorted(ub)]
    return (
        pd.DataFrame(cons, columns=["chrom", "i", "j"]),
        pd.DataFrame(single, columns=["chrom", "i", "j", "caller"]),
    )


def classify_corner(loops: pd.DataFrame, domains: pd.DataFrame, tol: int = 2) -> np.ndarray:
    """loop 两端都落在某个区间顶点 ±tol 内即为角点 loop。两表都需 chrom, i, j 列。返回 bool 数组。"""
    out = np.zeros(len(loops), dtype=bool)
    for chrom in loops["chrom"].unique():
        li = np.flatnonzero(loops["chrom"].to_numpy() == chrom)
        d = domains.loc[domains["chrom"] == chrom, ["i", "j"]].to_numpy(dtype=float)
        if len(d) == 0:
            continue
        dist, _ = cKDTree(d).query(loops.iloc[li][["i", "j"]].to_numpy(dtype=float), k=1, p=np.inf)
        out[li] = dist <= tol
    return out


def corner_stats(loops: pd.DataFrame, domains: pd.DataFrame, tol: int = 2) -> dict:
    """阶段 1 必须交付的两个统计量：角点 loop 占共识 loop 的比例；顶点有 loop 的区间占全部区间的比例。"""
    is_corner = classify_corner(loops, domains, tol)
    has_loop = classify_corner(domains, loops, tol)  # 对称：区间顶点 ±tol 内有 loop
    return {
        "frac_loops_at_corner": float(is_corner.mean()) if len(loops) else float("nan"),
        "frac_domains_with_corner_loop": float(has_loop.mean()) if len(domains) else float("nan"),
    }


# ----------------------------------------------------------------------------- 热图
def heatmap_1d(points, n: int, sigma: float = 1.0) -> np.ndarray:
    """一维高斯热图，关键点处恰为 1（CenterNet 损失依赖这一点）。"""
    out = np.zeros(n, dtype=np.float32)
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    g = np.exp(-(x**2) / (2 * sigma**2)).astype(np.float32)
    for p in np.asarray(points, dtype=int).ravel():
        lo, hi = max(0, p - r), min(n, p + r + 1)
        out[lo:hi] = np.maximum(out[lo:hi], g[lo - (p - r) : hi - (p - r)])
    return out


def heatmap_2d(points, size: int, sigma: float = 1.0) -> np.ndarray:
    """二维高斯热图（只用上三角），关键点处恰为 1。points: (k, 2) 窗口内坐标 (i, j)。"""
    out = np.zeros((size, size), dtype=np.float32)
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    g = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2 * sigma**2)).astype(np.float32)
    for i, j in np.asarray(points, dtype=int).reshape(-1, 2):
        i0, i1 = max(0, i - r), min(size, i + r + 1)
        j0, j1 = max(0, j - r), min(size, j + r + 1)
        out[i0:i1, j0:j1] = np.maximum(out[i0:i1, j0:j1], g[i0 - (i - r) : i1 - (i - r), j0 - (j - r) : j1 - (j - r)])
    return np.triu(out)


def ignore_mask_2d(points, size: int, radius: int = 2) -> np.ndarray:
    """单一 caller 报告的 loop 周围 ±radius 的像素：训练时不计损失。"""
    out = np.zeros((size, size), dtype=bool)
    for i, j in np.asarray(points, dtype=int).reshape(-1, 2):
        out[max(0, i - radius) : i + radius + 1, max(0, j - radius) : j + radius + 1] = True
    return np.triu(out)
