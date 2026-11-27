"""损失函数（PyTorch）。注意：本文件没有在起步环境中运行过，在任务 T2.5 中先用单元测试跑通。

耦合输出的概率分解（详见方案第 8 章 T3.1）：
    P_dom    = σ(u)
    P_corner = σ(u)·σ(v)                 角点 loop：位于区间顶点的 loop
    P_other  = (1 − σ(u))·σ(w)           其他 loop
    P_loop   = P_corner + P_other
    1 − P_loop = σ(u)(1 − σ(v)) + (1 − σ(u))(1 − σ(w))
全部在对数空间计算，避免 log(0)。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_logspace(
    logp: torch.Tensor,
    log1mp: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor | None = None,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """CenterNet 式 penalty-reduced focal loss。gt 为高斯热图，关键点处恰为 1；按正例数归一化。"""
    p = logp.exp()
    pos = (gt >= 1.0 - 1e-6).float()
    neg = 1.0 - pos
    if mask is not None:
        m = mask.float()
        pos, neg = pos * m, neg * m
    pos_loss = -((1.0 - p) ** alpha) * logp * pos
    neg_loss = -((1.0 - gt) ** beta) * (p**alpha) * log1mp * neg
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


def coupled_log_probs(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor) -> dict[str, torch.Tensor]:
    lu, lnu = F.logsigmoid(u), F.logsigmoid(-u)
    lv, lnv = F.logsigmoid(v), F.logsigmoid(-v)
    lw, lnw = F.logsigmoid(w), F.logsigmoid(-w)
    log_corner = lu + lv
    log_other = lnu + lw
    return {
        "log_dom": lu,
        "log_nodom": lnu,
        "log_corner": log_corner,
        "log_other": log_other,
        "log_loop": torch.logaddexp(log_corner, log_other),
        "log_noloop": torch.logaddexp(lu + lnv, lnu + lnw),
    }


def total_loss(
    out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor], weights: dict[str, float] | None = None
) -> tuple[torch.Tensor, dict[str, float]]:
    """out 来自 model.forward；tgt 字段见下。返回 (总损失, 各项数值)。

    tgt:
        ins (B,3,N) 绝缘分数，NaN 处不计；mask1d (B,N) 一维监督范围（未屏蔽且离窗口两端 >= 250 kb）
        bnd, anc_up, anc_dn (B,N) 一维高斯热图
        dom, loop (B,N,N) 二维高斯热图；corner (B,N,N) 共识 loop 像素上的类型（1 角点 / 0 其他）
        mask2d (B,N,N) 二维监督范围（上三角、距离 20 kb–1.5 Mb、两端未屏蔽）
        ignore (B,N,N) 单一 caller loop 周围，不计 loop 损失
        oe (B,N,N) log2(O/E)，NaN 处不计
    """
    wt = {"ins": 1.0, "bnd": 1.0, "anc": 0.5, "dom": 1.0, "loop": 1.0, "type": 0.5, "oe": 0.5, "cons": 0.1}
    if weights:
        wt.update(weights)
    parts: dict[str, torch.Tensor] = {}

    m1 = tgt["mask1d"].bool()
    ins_ok = m1[:, None, :] & ~torch.isnan(tgt["ins"])
    parts["ins"] = (
        F.huber_loss(out["ins"][ins_ok], tgt["ins"][ins_ok], delta=1.0) if ins_ok.any() else out["ins"].sum() * 0
    )

    lb = F.logsigmoid(out["b"]), F.logsigmoid(-out["b"])
    parts["bnd"] = focal_logspace(*lb, tgt["bnd"], m1)
    la_up = F.logsigmoid(out["a_up"]), F.logsigmoid(-out["a_up"])
    la_dn = F.logsigmoid(out["a_dn"]), F.logsigmoid(-out["a_dn"])
    parts["anc"] = 0.5 * (focal_logspace(*la_up, tgt["anc_up"], m1) + focal_logspace(*la_dn, tgt["anc_dn"], m1))

    lp = coupled_log_probs(out["u"], out["v"], out["w"])
    m2 = tgt["mask2d"].bool()
    parts["dom"] = focal_logspace(lp["log_dom"], lp["log_nodom"], tgt["dom"], m2)
    parts["loop"] = focal_logspace(lp["log_loop"], lp["log_noloop"], tgt["loop"], m2 & ~tgt["ignore"].bool())

    at_loop = m2 & (tgt["loop"] >= 1.0 - 1e-6)
    if at_loop.any():
        c = tgt["corner"][at_loop].float()
        log_pc = (lp["log_corner"] - lp["log_loop"])[at_loop]
        log_po = (lp["log_other"] - lp["log_loop"])[at_loop]
        parts["type"] = -(c * log_pc + (1 - c) * log_po).mean()
    else:
        parts["type"] = out["u"].sum() * 0

    oe_ok = m2 & ~torch.isnan(tgt["oe"])
    parts["oe"] = F.mse_loss(out["oe"][oe_ok], tgt["oe"][oe_ok].clamp(-2, 2)) if oe_ok.any() else out["oe"].sum() * 0

    p_loop = lp["log_loop"].exp()
    anchor_min = torch.minimum(torch.sigmoid(out["a_up"])[:, :, None], torch.sigmoid(out["a_dn"])[:, None, :])
    parts["cons"] = F.relu(p_loop - anchor_min)[m2].mean() if m2.any() else p_loop.sum() * 0

    total = sum(wt[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
