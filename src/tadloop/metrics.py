"""评测：NMS、对象级 AP、像素级 AUPRC、边界与区间 F1、ECE、区块自助法置信区间。

坐标约定：5 kb bin 下标；loop 与区间用 (chrom, i, j) 表示，i < j。
全基因组预测按染色体存成带状矩阵 band[i, d] = p(i, i + d)（见 contacts.py）。
依赖：numpy、pandas、scipy、scikit-learn。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, maximum_filter
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score

from .labels import match_points


# ----------------------------------------------------------------------------- 带状坐标下的邻域
def band_footprint(radius: int) -> np.ndarray:
    """(i, j) 坐标下 Chebyshev 半径 radius 的邻域，在带状坐标 (i, d) 下是一个平行四边形。

    邻居 (i+a, j+b) 对应 (i+a, d+b-a)。返回形状 (2r+1, 4r+1) 的布尔足迹，中心为 (r, 2r)。
    """
    r = radius
    a = np.arange(-r, r + 1)[:, None]
    c = np.arange(-2 * r, 2 * r + 1)[None, :]
    return np.abs(c + a) <= r


def nms_band(prob: np.ndarray, radius: int = 2, thresh: float = 0.0, d_min: int = 4, d_max: int = 300) -> pd.DataFrame:
    """在一条染色体的概率带状矩阵上找局部极大（Chebyshev 半径 radius），返回 i, j, score。"""
    p = np.where(np.isnan(prob), -1.0, prob).astype(np.float32)
    mx = maximum_filter(p, footprint=band_footprint(radius), mode="constant", cval=-1.0)
    d = np.arange(p.shape[1])[None, :]
    keep = (p >= mx) & (p > thresh) & (d >= d_min) & (d <= d_max)
    ii, dd = np.nonzero(keep)
    return pd.DataFrame({"i": ii, "j": ii + dd, "score": p[ii, dd]}).sort_values(
        "score", ascending=False, ignore_index=True
    )


def points_to_band(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(i, j) 点集 → 带状布尔矩阵。"""
    out = np.zeros(shape, dtype=bool)
    pts = np.asarray(points, dtype=int).reshape(-1, 2)
    d = pts[:, 1] - pts[:, 0]
    ok = (d >= 0) & (d < shape[1]) & (pts[:, 0] >= 0) & (pts[:, 0] < shape[0])
    out[pts[ok, 0], d[ok]] = True
    return out


# ----------------------------------------------------------------------------- 对象级 AP（主指标）
def _global(df: pd.DataFrame, offsets: dict[str, int], cols=("i", "j")) -> np.ndarray:
    off = df["chrom"].map(offsets).to_numpy()
    return np.stack([df[c].to_numpy() + off for c in cols], axis=1).astype(float)


def object_ap(pred: pd.DataFrame, true: pd.DataFrame, tol: int = 2, ignore: pd.DataFrame | None = None) -> dict:
    """对象级 AP：预测按分数从高到低，逐个贪心匹配距离 <= tol 的未匹配真值（Chebyshev）。

    pred: chrom, i, j, score；true / ignore: chrom, i, j。
    没匹配上真值、但落在 ignore 点 tol 内的预测既不算 TP 也不算 FP（单一 caller 的 loop）。
    AP = (1/N_true) * Σ_{TP} precision@k；recall@K 中 K = N_true。
    返回 dict，其中 details 用于区块自助法。
    """
    has_ig = ignore is not None and len(ignore) > 0
    chroms = sorted(set(pred["chrom"]) | set(true["chrom"]) | (set(ignore["chrom"]) if has_ig else set()))
    span = (
        1
        + max(
            [int(df[["i", "j"]].to_numpy().max()) for df in (pred, true, ignore if has_ig else pred) if len(df)] or [0]
        )
        + 10 * (tol + 1)
    )
    offsets = {c: k * span for k, c in enumerate(chroms)}
    pred = pred.sort_values("score", ascending=False, ignore_index=True)
    n_true = len(true)
    tp_flag, used = [], []
    if n_true:
        tt = cKDTree(_global(true, offsets))
    ig = cKDTree(_global(ignore, offsets)) if has_ig else None
    matched = np.zeros(n_true, dtype=bool)
    gp = _global(pred, offsets) if len(pred) else np.zeros((0, 2))
    for k in range(len(pred)):
        hit = -1
        if n_true:
            cand = [c for c in tt.query_ball_point(gp[k], r=tol + 1e-9, p=np.inf) if not matched[c]]
            if cand:
                dist = np.max(np.abs(tt.data[cand] - gp[k]), axis=1)
                hit = cand[int(np.argmin(dist))]
        if hit >= 0:
            matched[hit] = True
            tp_flag.append(True)
            used.append(k)
        elif ig is not None and ig.query_ball_point(gp[k], r=tol + 1e-9, p=np.inf):
            continue  # 忽略
        else:
            tp_flag.append(False)
            used.append(k)
    tp = np.asarray(tp_flag, dtype=bool)
    cum_tp = np.cumsum(tp)
    precision = cum_tp / np.arange(1, len(tp) + 1) if len(tp) else np.zeros(0)
    ap = float(precision[tp].sum() / n_true) if n_true else float("nan")
    k = min(n_true, len(tp))
    rec_k = float(cum_tp[k - 1] / n_true) if n_true and k else 0.0
    details = pred.iloc[used].assign(is_tp=tp).reset_index(drop=True)
    return {"ap": ap, "recall_at_k": rec_k, "n_true": n_true, "n_pred": len(tp), "details": details}


# ----------------------------------------------------------------------------- 像素级 AUPRC（次要指标）
def pixel_arrays(
    prob: np.ndarray,
    valid: np.ndarray,
    pos_points,
    ignore_points=None,
    radius: int = 2,
    d_min: int = 4,
    d_max: int = 300,
):
    """返回一条染色体上参与计算的 (y, p)。忽略区 = 正例周围 ±radius（不含正例本身）∪ 单一 caller loop 周围。"""
    pos = points_to_band(pos_points, prob.shape)
    fp = band_footprint(radius)
    ign = binary_dilation(pos, structure=fp) & ~pos
    if ignore_points is not None and len(ignore_points):
        ign |= binary_dilation(points_to_band(ignore_points, prob.shape), structure=fp)
    d = np.arange(prob.shape[1])[None, :]
    use = valid & ~ign & (d >= d_min) & (d <= d_max) & ~np.isnan(prob)
    return pos[use], prob[use]


def pixel_auprc(ys: list[np.ndarray], ps: list[np.ndarray]) -> float:
    """把各染色体的 (y, p) 拼起来算全基因组 AUPRC（真实正负比例）。"""
    y, p = np.concatenate(ys), np.concatenate(ps)
    return float(average_precision_score(y, p)) if y.any() else float("nan")


# ----------------------------------------------------------------------------- 边界与区间
def boundary_f1(pred_bins, true_bins, tol: int = 2) -> dict:
    """一对一匹配（|Δ| <= tol）后的 precision、recall、F1。输入为同一条染色体的 bin 下标。"""
    a = np.c_[np.asarray(pred_bins, dtype=float), np.zeros(len(pred_bins))]
    b = np.c_[np.asarray(true_bins, dtype=float), np.zeros(len(true_bins))]
    tp = len(match_points(a, b, tol))
    p = tp / len(a) if len(a) else 0.0
    r = tp / len(b) if len(b) else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp}


def domain_f1(pred: np.ndarray, true: np.ndarray, tol: int = 2) -> dict:
    """区间两端都在 ±tol 内算命中。pred/true: (k, 2) 的 (起点 bin, 终点 bin)。"""
    tp = len(match_points(pred, true, tol))
    p = tp / len(pred) if len(pred) else 0.0
    r = tp / len(true) if len(true) else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp}


# ----------------------------------------------------------------------------- 校准
def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """等宽分箱的期望校准误差。"""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


# ----------------------------------------------------------------------------- 区块自助法
def bootstrap_ap(
    details_list: list[pd.DataFrame], true: pd.DataFrame, block_bins: int, n_boot: int = 1000, seed: int = 0
) -> np.ndarray:
    """对一个或多个模型做配对的区块自助法：所有模型共用同一组重抽样的区块。

    details_list: 每个模型 object_ap(...)["details"]（含 chrom, i, score, is_tp）；
    true: 真值表（chrom, i, j）；block_bins: 区块大小（bin 数，10 Mb / 5 kb = 2000）。
    返回形状 (n_boot, n_models) 的 AP 样本；模型间差值的分位数即配对差的置信区间。
    """
    rng = np.random.default_rng(seed)
    key = lambda df: list(zip(df["chrom"], (df["i"] // block_bins).astype(int)))
    blocks = sorted(set(key(true)) | {b for d in details_list for b in key(d)})
    bid = {b: k for k, b in enumerate(blocks)}
    true_b = np.bincount([bid[b] for b in key(true)], minlength=len(blocks))
    prepared = []
    for d in details_list:
        d = d.sort_values("score", ascending=False, ignore_index=True)
        prepared.append((np.array([bid[b] for b in key(d)], dtype=int), d["is_tp"].to_numpy(dtype=bool)))
    out = np.zeros((n_boot, len(details_list)))
    for t in range(n_boot):
        w = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks)).astype(float)
        for m, (b, tp) in enumerate(prepared):
            out[t, m] = weighted_ap(b, tp, w, true_b)
    return out


def weighted_ap(block_of_pred: np.ndarray, is_tp: np.ndarray, w: np.ndarray, true_per_block: np.ndarray) -> float:
    """区块权重下的 AP（预测已按分数降序）。w 全为 1 时等于 object_ap 的 AP。

    被抽中 m 次的区块，其中每个预测按 m 份同分预测处理，precision 取加完这一组之后的值（与 sklearn 处理并列分数的方式一致）。
    """
    n_true = float((w * true_per_block).sum())
    if n_true == 0:
        return float("nan")
    wk = w[block_of_pred]
    cum_w, cum_tp = np.cumsum(wk), np.cumsum(wk * is_tp)
    ok = is_tp & (wk > 0)
    return float((wk[ok] * cum_tp[ok] / cum_w[ok]).sum() / n_true)


def bootstrap_pvalue(diff: np.ndarray, margin: float = 0.0, kind: str = "superiority") -> float:
    """由配对自助法差值（模型 − 对照，每次重抽样一个值）得到 p 值。

    kind="superiority"：双侧检验，H0 为差值 = 0，p = 2 × min(P(diff ≤ 0), P(diff ≥ 0))。
    kind="noninferiority"：单侧检验，H0 为差值 ≤ margin（margin 取负数，如 −0.02），p = P(diff ≤ margin)。
    p 值不小于 1 / n（n 为有效重抽样次数），报告时写成 “p < 1/n”。
    """
    d = np.asarray(diff, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    if kind == "superiority":
        p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    elif kind == "noninferiority":
        p = (d <= margin).mean()
    else:
        raise ValueError(f"unknown kind: {kind}")
    return float(min(1.0, max(p, 1.0 / n)))


def holm(pvals) -> np.ndarray:
    """Holm 逐步校正，返回校正后的 p 值（顺序与输入一致）。"""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p, kind="stable")):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
