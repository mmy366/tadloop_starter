"""一维输入轨道：bigWig → 100 bp 分箱数组；FIMO 结果 → CTCF motif 正/负链轨道。

依赖：numpy、pandas；bigwig_to_bins 另需 pyBigWig。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BIN_IN = 100


def bin_mean(values: np.ndarray, bin_size: int = BIN_IN) -> np.ndarray:
    """逐碱基数组按 bin_size 取均值。NaN 视为 0；末尾不足一个 bin 的部分按实际长度取均值。"""
    v = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    n = int(np.ceil(len(v) / bin_size))
    pad = n * bin_size - len(v)
    counts = np.full(n, float(bin_size))
    if pad:
        v = np.concatenate([v, np.zeros(pad)])
        counts[-1] = bin_size - pad
    return (v.reshape(n, bin_size).sum(axis=1) / counts).astype(np.float32)


def bigwig_to_bins(bw_path: str, chrom: str, chrom_len: int, bin_size: int = BIN_IN) -> np.ndarray:
    """读一条染色体的 bigWig 信号并分箱。染色体名必须与 bigWig 内一致（如 chr1）。"""
    import pyBigWig  # 仅在需要时导入

    with pyBigWig.open(bw_path) as bw:
        if chrom not in bw.chroms():
            raise KeyError(f"{chrom} 不在 {bw_path} 中，检查 chr 前缀和组装版本")
        vals = bw.values(chrom, 0, chrom_len, numpy=True)
    return bin_mean(vals, bin_size)


def normalize_tracks(
    tracks: dict[str, np.ndarray], masks: dict[str, np.ndarray], q: float = 99.9, clip: float = 3.0
) -> tuple[dict[str, np.ndarray], float]:
    """log1p 后除以全基因组未屏蔽 bin 的第 q 百分位数，再截断到 [0, clip]。

    tracks: {chrom: (n_bins,)} 同一细胞系、同一轨道的全部常染色体；
    masks:  {chrom: (n_bins,) bool}，True 表示屏蔽（黑名单、缺口）。
    返回 (归一化后的 float16 轨道, scale)。scale 要写进数据清单。
    """
    logged = {c: np.log1p(np.maximum(np.asarray(x, dtype=np.float64), 0.0)) for c, x in tracks.items()}
    pool = np.concatenate([logged[c][~masks[c]] for c in logged])
    scale = float(np.percentile(pool, q))
    if scale <= 0:
        raise ValueError("第 q 百分位数为 0：轨道可能为空或几乎全为 0")
    out = {c: np.clip(x / scale, 0.0, clip).astype(np.float16) for c, x in logged.items()}
    return out, scale


def read_fimo(path: str) -> pd.DataFrame:
    """读取 `fimo --text` 的输出（TSV，坐标 1-based 闭区间）。"""
    df = pd.read_csv(path, sep="\t", comment="#")
    df = df.rename(columns={"sequence_name": "chrom", "p-value": "p"})
    need = {"chrom", "start", "stop", "strand", "p"}
    if not need <= set(df.columns):
        raise ValueError(f"FIMO 列缺失：{need - set(df.columns)}")
    return df


def fimo_to_motif_tracks(
    fimo: pd.DataFrame, chrom_sizes: dict[str, int], p_lo: float = 1e-4, p_hi: float = 1e-8, bin_size: int = BIN_IN
) -> dict[str, np.ndarray]:
    """FIMO 命中 → {chrom: (2, n_bins) float16}，第 0 行正链、第 1 行负链。

    取值：v = clip((-log10 p - (-log10 p_lo)) / (log10 p_lo - log10 p_hi), 0, 1)，
    即 p = p_lo 时为 0、p <= p_hi 时为 1；同一 bin、同一链取最大值；无命中为 0。
    命中按 motif 中心落在哪个 bin 计。
    """
    lo, hi = -np.log10(p_lo), -np.log10(p_hi)
    out: dict[str, np.ndarray] = {}
    for chrom, size in chrom_sizes.items():
        n = int(np.ceil(size / bin_size))
        arr = np.zeros((2, n), dtype=np.float32)
        sub = fimo[fimo["chrom"] == chrom]
        if len(sub):
            centre0 = ((sub["start"].to_numpy() + sub["stop"].to_numpy()) // 2) - 1  # 转 0-based
            b = np.clip(centre0 // bin_size, 0, n - 1).astype(np.int64)
            v = np.clip((-np.log10(sub["p"].to_numpy()) - lo) / (hi - lo), 0.0, 1.0)
            row = np.where(sub["strand"].to_numpy() == "+", 0, 1)
            np.maximum.at(arr, (row, b), v)
        out[chrom] = arr.astype(np.float16)
    return out
