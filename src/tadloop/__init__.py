"""TAD-loop 联合预测项目的起步代码（starter kit）。

模块：
    tracks    一维输入轨道（bigWig、FIMO → 100 bp 数组）
    contacts  接触矩阵（深度统计、降采样、O/E 带状矩阵）
    labels    标签（区间、共识 loop、角点分类、高斯热图）
    augment   数据增强（反向互补的四处同步）
    metrics   评测（NMS、对象级 AP、像素 AUPRC、边界 F1、ECE、区块自助法）
    losses    损失函数（PyTorch）
    model     模型骨架（PyTorch）
"""

BIN_IN = 100  # 输入分辨率（bp）
BIN_OUT = 5_000  # 输出分辨率（bp）
WINDOW = 2_000_000
N_IN = WINDOW // BIN_IN  # 20,000
N_OUT = WINDOW // BIN_OUT  # 400
