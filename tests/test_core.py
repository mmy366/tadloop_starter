"""起步代码的单元测试（只依赖 numpy、pandas、scipy、scikit-learn）。运行：pytest -q tests/"""

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import maximum_filter
from sklearn.metrics import average_precision_score

from tadloop import augment, contacts, labels, metrics, tracks


# ----------------------------------------------------------------------------- tracks
def test_bin_mean_handles_tail_and_nan():
    v = np.array([1, 1, np.nan, 3, 5], dtype=float)  # bin_size=2 → [1, 1.5, 5]
    np.testing.assert_allclose(tracks.bin_mean(v, 2), [1.0, 1.5, 5.0])


def test_normalize_uses_unmasked_percentile():
    t = {"chr1": np.array([0, 0, 0, 100.0]), "chr2": np.array([0, 1000.0])}
    m = {"chr1": np.array([False, False, False, False]), "chr2": np.array([False, True])}
    out, scale = tracks.normalize_tracks(t, m, q=100, clip=10)
    assert np.isclose(scale, np.log1p(100.0))  # 被屏蔽的 1000 不参与百分位数
    assert np.isclose(float(out["chr1"][3]), 1.0, atol=1e-3)


def test_fimo_to_motif_tracks_strand_and_max():
    fimo = pd.DataFrame(
        {
            "chrom": ["chr1"] * 3,
            "start": [101, 120, 450],
            "stop": [119, 138, 468],
            "strand": ["+", "+", "-"],
            "p": [1e-6, 1e-8, 1e-4],
        }
    )
    tr = tracks.fimo_to_motif_tracks(fimo, {"chr1": 1000})["chr1"].astype(float)
    assert tr.shape == (2, 10)
    assert np.isclose(tr[0, 1], 1.0)  # 两个正链命中落在 bin 1，取较大值（p=1e-8 → 1）
    assert np.isclose(tr[1, 4], 0.0)  # p = p_lo → 0
    assert tr[1].sum() == 0 and tr[0].sum() == pytest.approx(1.0)


# ----------------------------------------------------------------------------- contacts
def test_band_roundtrip_and_window():
    rng = np.random.default_rng(0)
    n, depth = 50, 12
    m = rng.normal(size=(n, n)).astype(np.float32)
    band = contacts.dense_to_band(m, depth)
    dense = contacts.band_to_dense(band)
    iu = np.triu_indices(n)
    near = (iu[1] - iu[0]) < depth
    np.testing.assert_allclose(dense[iu][near], m[iu][near])
    w = contacts.band_to_window(band, 10, size=20)
    assert w[0, 5] == m[10, 15] and np.isnan(w[0, 15]) and np.isnan(w[5, 0])


# ----------------------------------------------------------------------------- labels
def test_match_points_one_to_one():
    a = np.array([[10, 50], [11, 51], [100, 200]])
    b = np.array([[10, 51], [300, 400]])
    pairs = labels.match_points(a, b, tol=2)
    assert len(pairs) == 1 and pairs[0][1] == 0


def test_domains_and_corner_stats():
    bnd = {100_000: np.array([0, 30, 60, 500]), 250_000: np.array([0, 61])}
    dom = labels.domains_from_boundaries(bnd, min_bins=20, max_bins=400)
    got = sorted(map(tuple, dom[["i", "j"]].to_numpy()))
    assert got == [(0, 30), (0, 61), (30, 60)]  # (60, 500) 超过 2 Mb 被丢弃
    dom = dom.assign(chrom="chr1")
    loops = pd.DataFrame({"chrom": ["chr1", "chr1"], "i": [1, 200], "j": [59, 260]})
    st = labels.corner_stats(loops, dom, tol=2)
    assert st["frac_loops_at_corner"] == 0.5
    assert np.isclose(st["frac_domains_with_corner_loop"], 1 / 3)  # 只有 (0,61) 与 loop (1,59) 距离 <= 2


def test_consensus_loops():
    a = pd.DataFrame({"chrom": ["chr1", "chr1"], "i": [10, 100], "j": [50, 150]})
    b = pd.DataFrame({"chrom": ["chr1", "chr2"], "i": [12, 5], "j": [51, 40]})
    cons, single = labels.consensus_loops(a, b, tol=2)
    assert cons[["i", "j"]].to_numpy().tolist() == [[11, 50]] or cons[["i", "j"]].to_numpy().tolist() == [[11, 51]]
    assert len(single) == 2


def test_heatmaps_peak_exactly_one():
    h1 = labels.heatmap_1d([5], 20)
    assert h1[5] == 1.0 and h1[4] < 1.0
    h2 = labels.heatmap_2d([[3, 10]], 20)
    assert h2[3, 10] == 1.0 and np.all(np.tril(h2, -1) == 0)


# ----------------------------------------------------------------------------- augment
def _toy_sample(n=40, per=5):
    L = n * per
    x = np.zeros((6, L), dtype=np.float32)
    i, j = 8, 30
    x[0, i * per + 2] = 1.0  # 上游锚点：正链 motif
    x[1, j * per + 1] = 1.0  # 下游锚点：负链 motif（相向）
    x[2] = np.linspace(0, 1, L)
    up, dn = np.zeros(n, np.float32), np.zeros(n, np.float32)
    up[i], dn[j] = 1, 1
    loop = labels.heatmap_2d([[i, j]], n)
    return x, {"anchor_up": up, "anchor_down": dn, "bnd": np.arange(n, dtype=np.float32)}, {"loop": loop}, (i, j)


def test_reverse_complement_is_involution():
    x, y1, y2, _ = _toy_sample()
    x2, y12, y22 = augment.reverse_complement(*augment.reverse_complement(x, y1, y2))
    np.testing.assert_array_equal(x, x2)
    for k in y1:
        np.testing.assert_array_equal(y1[k], y12[k])
    np.testing.assert_array_equal(y2["loop"], y22["loop"])


def test_reverse_complement_keeps_convergent_loop_consistent():
    n, per = 40, 5
    x, y1, y2, (i, j) = _toy_sample(n, per)
    xr, y1r, y2r = augment.reverse_complement(x, y1, y2)
    ir, jr = n - 1 - j, n - 1 - i
    assert y2r["loop"][ir, jr] == 1.0 and np.all(np.tril(y2r["loop"], -1) == 0)  # 仍在上三角
    assert y1r["anchor_up"][ir] == 1 and y1r["anchor_down"][jr] == 1  # 锚点互换
    assert xr[0, ir * per : (ir + 1) * per].max() == 1.0  # 新的上游锚点是正链 motif
    assert xr[1, jr * per : (jr + 1) * per].max() == 1.0  # 新的下游锚点是负链 motif
    bad = x[:, ::-1]  # 只翻转不交换通道：方向错
    assert bad[0, ir * per : (ir + 1) * per].max() == 0.0


# ----------------------------------------------------------------------------- metrics
def test_band_footprint_matches_dense_neighbourhood():
    rng = np.random.default_rng(1)
    n, depth, r = 60, 25, 2
    m = np.triu(rng.random((n, n))).astype(np.float32)
    band = contacts.dense_to_band(m, depth)
    found = metrics.nms_band(band, radius=r, d_min=0, d_max=depth - 1)
    # 稠密坐标下的参照实现
    dense = np.where(np.triu(np.ones((n, n), bool)), m, -1.0)
    mx = maximum_filter(dense, size=2 * r + 1, mode="constant", cval=-1.0)
    ii, jj = np.nonzero(
        (dense >= mx)
        & (dense > 0)
        & (np.subtract.outer(np.arange(n), np.arange(n)) <= 0)
        & (np.subtract.outer(np.arange(n), np.arange(n)) > -depth)
    )
    ref = set(zip(ii.tolist(), jj.tolist()))
    # 带状矩阵看不到 d >= depth 的像素，排除参照实现中邻域跨过 depth 的点后再比较
    ref = {(i, j) for i, j in ref if j - i <= depth - 1 - 2 * r}
    got = {(i, j) for i, j in zip(found.i, found.j) if j - i <= depth - 1 - 2 * r}
    assert got == ref


def test_object_ap_perfect_and_ignore():
    true = pd.DataFrame({"chrom": ["chr1"] * 3, "i": [10, 50, 90], "j": [40, 80, 120]})
    pred = true.assign(score=[0.9, 0.8, 0.7])
    assert metrics.object_ap(pred, true)["ap"] == pytest.approx(1.0)
    fp = pd.DataFrame({"chrom": ["chr1"], "i": [200], "j": [260], "score": [0.95]})
    res = metrics.object_ap(pd.concat([fp, pred]), true)
    assert res["ap"] == pytest.approx((1 / 2 + 2 / 3 + 3 / 4) / 3)
    ign = pd.DataFrame({"chrom": ["chr1"], "i": [201], "j": [259]})
    assert metrics.object_ap(pd.concat([fp, pred]), true, ignore=ign)["ap"] == pytest.approx(1.0)


def test_object_ap_matches_sklearn_when_no_duplicates():
    rng = np.random.default_rng(2)
    true = pd.DataFrame({"chrom": "chr1", "i": np.arange(0, 1000, 20), "j": np.arange(0, 1000, 20) + 30})
    keep = true.sample(frac=0.7, random_state=0)
    fps = pd.DataFrame({"chrom": "chr1", "i": np.arange(5000, 5600, 20), "j": np.arange(5000, 5600, 20) + 30})
    pred = pd.concat([keep, fps], ignore_index=True)
    pred["score"] = rng.random(len(pred))
    res = metrics.object_ap(pred, true)
    y = np.r_[np.ones(len(keep)), np.zeros(len(fps))]
    sk = average_precision_score(y, pred["score"]) * len(keep) / len(true)  # 漏检的真值把 AP 按比例拉低
    assert res["ap"] == pytest.approx(sk)


def test_weighted_ap_equals_object_ap_with_unit_weights():
    true = pd.DataFrame({"chrom": ["chr1"] * 4, "i": [10, 3000, 6000, 9000], "j": [40, 3030, 6030, 9030]})
    pred = pd.DataFrame(
        {
            "chrom": ["chr1"] * 5,
            "i": [10, 3000, 7000, 9000, 100],
            "j": [40, 3031, 7030, 9029, 130],
            "score": [0.9, 0.4, 0.8, 0.3, 0.1],
        }
    )
    res = metrics.object_ap(pred, true)
    d = res["details"].sort_values("score", ascending=False)
    blocks = sorted(set(zip(true.chrom, true.i // 2000)) | set(zip(d.chrom, d.i // 2000)))
    bid = {b: k for k, b in enumerate(blocks)}
    tb = np.bincount([bid[b] for b in zip(true.chrom, true.i // 2000)], minlength=len(blocks))
    pb = np.array([bid[b] for b in zip(d.chrom, d.i // 2000)])
    assert metrics.weighted_ap(pb, d.is_tp.to_numpy(), np.ones(len(blocks)), tb) == pytest.approx(res["ap"])
    boots = metrics.bootstrap_ap([res["details"]], true, block_bins=2000, n_boot=200, seed=0)
    assert boots.shape == (200, 1) and np.nanmin(boots) >= 0 and np.nanmax(boots) <= 1


def test_pixel_auprc_ignores_neighbours():
    n, depth = 50, 30
    prob = np.full((n, depth), 0.01, dtype=np.float32)
    valid = np.ones_like(prob, dtype=bool)
    pos = np.array([[10, 30]])
    prob[10, 20] = 0.9  # 正例
    prob[11, 20] = 0.95  # 紧邻的像素（忽略区）分数更高，不应拉低 AUPRC
    y, p = metrics.pixel_arrays(prob, valid, pos, radius=2, d_min=0, d_max=depth - 1)
    assert metrics.pixel_auprc([y], [p]) == pytest.approx(1.0)


def test_boundary_and_domain_f1_and_ece():
    r = metrics.boundary_f1([10, 52, 90], [11, 50, 70], tol=2)
    assert r["tp"] == 2 and r["f1"] == pytest.approx(2 / 3)
    d = metrics.domain_f1(np.array([[0, 30], [30, 61]]), np.array([[1, 31], [31, 70]]), tol=2)
    assert d["tp"] == 1
    assert metrics.ece(np.array([0.2, 0.2, 0.8, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.2)


def test_holm_and_bootstrap_pvalue():
    adj = metrics.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    rng = np.random.default_rng(0)
    d = rng.normal(0.05, 0.01, 1000)
    assert metrics.bootstrap_pvalue(d) == 1 / 1000  # 全部 > 0
    assert metrics.bootstrap_pvalue(d - 0.05) > 0.5  # 以 0 为中心
    assert metrics.bootstrap_pvalue(d - 0.05, margin=-0.02, kind="noninferiority") < 0.05
