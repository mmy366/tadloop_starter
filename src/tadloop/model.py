"""模型骨架（PyTorch）：共享编码器 + 一维头 + 二维头 + 概率耦合。

本文件没有在起步环境中运行过（起步环境没有 PyTorch）。任务 T2.5 的第一步就是：
构造随机输入跑一次 forward，检查输出形状与显存，然后对单个批次过拟合。

形状（默认参数，B 为批大小）：
    输入 x            (B, 6, 20000)    100 bp
    卷积干输出        (B, 256, 400)    5 kb
    一维头            (B, 6, 400)      ins×3, b, a_up, a_dn
    成对表征 z        (B, 64, 400, 400)
    二维头            (B, 4, 400, 400) g_dom, g_dot, g_oth, oe
耦合：u = b_i + b_j + g_dom；v = a_up_i + a_dn_j + g_dot；w = a_up_i + a_dn_j + g_oth。
coupled=False 时去掉 b、a 的注入（"联合但不耦合"消融）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ResBlock1d(nn.Module):
    def __init__(self, c: int, k: int = 9, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        pad = dilation * (k // 2)
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation),
        )

    def forward(self, x):
        return x + self.net(x)


class Stem(nn.Module):
    """3 个残差卷积块，下采样步长 2、5、5，通道 64、128、256：20,000 → 400。"""

    def __init__(self, c_in: int = 6, chans=(64, 128, 256), strides=(2, 5, 5)):
        super().__init__()
        layers = [nn.Conv1d(c_in, chans[0], 15, padding=7)]
        c_prev = chans[0]
        for c, s in zip(chans, strides):
            layers += [ResBlock1d(c_prev), nn.Conv1d(c_prev, c, kernel_size=s, stride=s)]
            c_prev = c
        layers += [ResBlock1d(c_prev)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class RelPosAttention(nn.Module):
    """带可学习相对位置偏置的多头注意力（每个头一张 2N-1 长的偏置表）。"""

    def __init__(self, d: int, heads: int, n_pos: int, dropout: float = 0.0):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(heads, 2 * n_pos - 1))
        self.n_pos, self.dropout = n_pos, dropout

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        idx = torch.arange(N, device=x.device)
        rel = (idx[None, :] - idx[:, None]) + self.n_pos - 1  # (N, N)
        attn_bias = self.bias[:, rel].unsqueeze(0).to(q.dtype)  # (1, H, N, N)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).reshape(B, N, D))


class TransformerLayer(nn.Module):
    def __init__(self, d: int = 256, heads: int = 8, n_pos: int = 400, ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = RelPosAttention(d, heads, n_pos, dropout)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.att(self.n1(x)))
        return x + self.drop(self.ff(self.n2(x)))


class ResBlock2d(nn.Module):
    def __init__(self, c: int = 64, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation),
        )

    def forward(self, x):
        return x + self.net(x)


class TadLoopNet(nn.Module):
    def __init__(
        self,
        c_in: int = 6,
        n_out: int = 400,
        d: int = 256,
        layers: int = 8,
        heads: int = 8,
        pair_dim: int = 32,
        c2d: int = 64,
        dilations=(1, 2, 4, 8, 16, 32),
        dropout: float = 0.1,
        coupled: bool = True,
    ):
        super().__init__()
        assert 2 * pair_dim == c2d, "成对表征通道 = 上游 + 下游投影维度"
        self.coupled, self.n = coupled, n_out
        self.stem = Stem(c_in)
        self.encoder = nn.ModuleList([TransformerLayer(d, heads, n_out, 4 * d, dropout) for _ in range(layers)])
        self.head1d = nn.Sequential(nn.Conv1d(d, 128, 5, padding=2), nn.GELU(), nn.Conv1d(128, 6, 1))
        self.left, self.right = nn.Linear(d, pair_dim), nn.Linear(d, pair_dim)
        self.dist = nn.Embedding(n_out, c2d)
        self.trunk2d = nn.Sequential(*[ResBlock2d(c2d, dl) for dl in dilations])
        self.head2d = nn.Conv2d(c2d, 4, 1)

    def forward(self, x):
        h = self.stem(x)  # (B, 256, N)
        t = h.transpose(1, 2)  # (B, N, 256)
        for layer in self.encoder:
            t = layer(t)
        h = t.transpose(1, 2)
        o1 = self.head1d(h)  # (B, 6, N)
        ins, b, a_up, a_dn = o1[:, 0:3], o1[:, 3], o1[:, 4], o1[:, 5]

        B, N, _ = t.shape
        zl, zr = self.left(t), self.right(t)  # (B, N, 32)：上游位点 i、下游位点 j 用不同投影，保留方向
        z = torch.cat([zl[:, :, None, :].expand(B, N, N, -1), zr[:, None, :, :].expand(B, N, N, -1)], dim=-1)
        idx = torch.arange(N, device=x.device)
        z = z + self.dist((idx[None, :] - idx[:, None]).abs())[None]
        g = self.head2d(self.trunk2d(z.permute(0, 3, 1, 2).contiguous()))  # (B, 4, N, N)

        if self.coupled:
            u = b[:, :, None] + b[:, None, :] + g[:, 0]
            anc = a_up[:, :, None] + a_dn[:, None, :]
            v, w = anc + g[:, 1], anc + g[:, 2]
        else:
            u, v, w = g[:, 0], g[:, 1], g[:, 2]
        return {"ins": ins, "b": b, "a_up": a_up, "a_dn": a_dn, "u": u, "v": v, "w": w, "oe": g[:, 3]}
