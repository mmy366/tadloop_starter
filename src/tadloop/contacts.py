"""接触矩阵：深度统计、按比例降采样、O/E 带状矩阵，以及带状矩阵 ↔ 窗口的转换。

带状矩阵（band）是本项目存二维目标的格式：对一条染色体的 n 个 5 kb bin，
band[i, d] = 值(i, i + d)，d = 0..D-1（D = 400 对应 2 Mb）。窗口切片时不需要读 cooler。

依赖：numpy；带 cooler 的函数另需 cooler、cooltools（在本项目 conda 环境中运行）。
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------- 纯 numpy 部分（已测试）
def band_to_window(band: np.ndarray, start: int, size: int = 400) -> np.ndarray:
    """从带状矩阵取出起点为 start（bin）的 size×size 上三角窗口（含对角线），下三角为 NaN。"""
    if start < 0 or start + size > band.shape[0]:
        raise IndexError("窗口超出染色体范围")
    out = np.full((size, size), np.nan, dtype=np.float32)
    depth = band.shape[1]
    for i in range(size):
        k = min(depth, size - i)
        out[i, i : i + k] = band[start + i, :k]
    return out


def dense_to_band(mat: np.ndarray, depth: int) -> np.ndarray:
    """把 n×n 矩阵（取上三角）转成 n×depth 的带状矩阵；越界处为 NaN。用于测试和小区域。"""
    n = mat.shape[0]
    band = np.full((n, depth), np.nan, dtype=np.float32)
    for d in range(min(depth, n)):
        band[: n - d, d] = np.diagonal(mat, offset=d)
    return band


def band_to_dense(band: np.ndarray) -> np.ndarray:
    """带状矩阵还原成 n×n 上三角矩阵（下三角 NaN）。只用于小区域的检查和画图。"""
    n, depth = band.shape
    out = np.full((n, n), np.nan, dtype=np.float32)
    for d in range(min(depth, n)):
        idx = np.arange(n - d)
        out[idx, idx + d] = band[: n - d, d]
    return out


# ----------------------------------------------------------------------------- 依赖 cooler 的部分（未在起步环境中运行）
def cis_contacts_beyond(clr, min_sep_bp: int = 20_000, nproc: int = 8) -> float:
    """统计距离 >= min_sep_bp 的 cis 接触数（原始计数）。

    cooltools.coverage 的 ignore_diags=k 会丢掉第 0..k-1 条对角线；5 kb 时 k=4 即保留 >=20 kb。
    每个 cis 接触在两端各计一次，所以除以 2。结果应与 4DN 质控里的 "Cis reads (>20kb)" 同量级。
    """
    import cooltools

    k = int(np.ceil(min_sep_bp / clr.binsize))
    cis, _tot = cooltools.coverage(clr, ignore_diags=k, clr_weight_name=None, nproc=nproc)
    return float(np.nansum(cis) / 2.0)


def map_resolution_ok(clr, min_contacts: int = 1_000, frac: float = 0.8, nproc: int = 8) -> tuple[bool, float]:
    """Rao 2014 的图谱分辨率判据：至少 frac 比例的 bin 有 >= min_contacts 条接触。

    只统计有接触的 bin（全 0 的 bin 多为缺口）。返回 (是否通过, 实际比例)。
    """
    import cooltools

    _cis, tot = cooltools.coverage(clr, ignore_diags=0, clr_weight_name=None, nproc=nproc)
    tot = np.asarray(tot, dtype=float)
    tot = tot[tot > 0]
    share = float((tot >= min_contacts).mean())
    return share >= frac, share


def downsample(in_uri: str, out_path: str, frac: float, nproc: int = 8, seed: int = 0) -> None:
    """按比例做二项稀疏化（cooltools.sample, exact=False）。frac = 目标深度 / 当前深度。

    之后用 `cooler zoomify --balance -r 5000,10000` 重建多分辨率文件并重新平衡。
    要完全可复现时用 nproc=1。
    """
    import cooltools

    np.random.seed(seed)
    cooltools.sample(in_uri, out_path, frac=frac, nproc=nproc)


def oe_band(
    clr,
    expected_df,
    view_df,
    chrom: str,
    depth: int = 400,
    block: int = 2_000,
    exp_col: str = "balanced.avg.smoothed.agg",
) -> np.ndarray:
    """计算一条染色体的 log2(O/E) 带状矩阵（n_bins × depth）。

    expected_df 来自 cooltools.expected_cis(clr, view_df=view_df, smooth=True, aggregate_smoothed=True)；
    view_df 为染色体臂（bioframe.make_chromarms 生成，需有 name 列）。跨臂的位点对为 NaN。
    """
    res = clr.binsize
    clen = int(clr.chromsizes[chrom])
    lo, hi = clr.extent(chrom)
    n = hi - lo
    band = np.full((n, depth), np.nan, dtype=np.float32)
    mat = clr.matrix(balance=True)
    for _, arm in view_df[view_df["chrom"] == chrom].iterrows():
        a0, a1 = int(arm["start"]) // res, min(int(np.ceil(int(arm["end"]) / res)), n)
        ex = expected_df[(expected_df["region1"] == arm["name"]) & (expected_df["region2"] == arm["name"])]
        e = np.full(depth, np.nan)
        dist = ex["dist"].to_numpy().astype(int)
        val = ex[exp_col].to_numpy()
        keep = dist < depth
        e[dist[keep]] = val[keep]
        for s in range(a0, a1, block):
            t = min(s + block, a1)
            u = min(t + depth, a1)
            m = mat.fetch((chrom, s * res, min(t * res, clen)), (chrom, s * res, min(u * res, clen)))
            for r in range(t - s):
                seg = m[r, r : r + depth]
                band[s + r, : seg.shape[0]] = seg / e[: seg.shape[0]]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(band).astype(np.float32)
