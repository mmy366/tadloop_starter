"""数据增强：反向互补（四处同步）。

输入通道顺序（与数据处理脚本保持一致，改动时同步修改这里）：
    0 motif_fwd   1 motif_rev   2 atac   3 ctcf   4 mask   5 ctcf_avail（ChIP 是否可用的指示通道）

反向互补必须同时做四件事：
    1. 输入沿位置轴翻转，并交换正、负链 motif 通道；
    2. 一维目标翻转（绝缘分数、边界）；上游锚点与下游锚点互换后再翻转；
    3. 二维目标沿反对角线转置：M_rc[i, j] = M[n-1-j, n-1-i]，即 M[::-1, ::-1].T。
       直接写 M[::-1, ::-1] 会把上三角的标签翻到下三角，这是最常见的 bug；
    4. 掩码与忽略区域按同样规则变换。
依赖：numpy。
"""

from __future__ import annotations

import numpy as np

CH_MOTIF_FWD, CH_MOTIF_REV = 0, 1
ANCHOR_UP, ANCHOR_DOWN = "anchor_up", "anchor_down"


def rc_2d(m: np.ndarray) -> np.ndarray:
    """上三角二维图的反向互补：沿反对角线转置。"""
    return np.ascontiguousarray(m[::-1, ::-1].T)


def reverse_complement(x: np.ndarray, y1d: dict[str, np.ndarray], y2d: dict[str, np.ndarray]):
    """x: (C, L)；y1d: {名称: (n,) 或 (k, n)}；y2d: {名称: (n, n) 或 (k, n, n)}。返回新的 (x, y1d, y2d)。"""
    x_rc = x[:, ::-1].copy()
    x_rc[[CH_MOTIF_FWD, CH_MOTIF_REV]] = x_rc[[CH_MOTIF_REV, CH_MOTIF_FWD]]

    y1 = {k: np.ascontiguousarray(v[..., ::-1]) for k, v in y1d.items()}
    if ANCHOR_UP in y1d and ANCHOR_DOWN in y1d:
        y1[ANCHOR_UP] = np.ascontiguousarray(y1d[ANCHOR_DOWN][..., ::-1])
        y1[ANCHOR_DOWN] = np.ascontiguousarray(y1d[ANCHOR_UP][..., ::-1])

    y2 = {}
    for k, v in y2d.items():
        y2[k] = rc_2d(v) if v.ndim == 2 else np.stack([rc_2d(s) for s in v])
    return x_rc, y1, y2
