# TAD-loop 联合预测 · 起步代码

配合《TAD–loop 联合预测执行方案》使用。

## 目录

```
env/environment.yml      主 conda 环境（Mustache 与各接触图基线另建独立环境，见方案 T0.1、T4.3）
scripts/encode_query.py  用 ENCODE REST API 列候选细胞系和文件（T0.3、T0.4）
src/tadloop/tracks.py    bigWig、FIMO → 100 bp 输入轨道（T1.2、T1.3）
src/tadloop/contacts.py  深度统计、降采样、O/E 带状矩阵、窗口切片（T1.4、T2.2）
src/tadloop/labels.py    区间、共识 loop、角点分类、高斯热图（T1.6、T1.7、T2.2）
src/tadloop/augment.py   反向互补的四处同步（T2.2）
src/tadloop/metrics.py   NMS、对象级 AP、像素 AUPRC、F1、ECE、区块自助法、Holm 校正（T2.3、T4.9）
src/tadloop/losses.py    CenterNet 式 focal loss 与耦合概率（T3.1）
src/tadloop/model.py     模型骨架（T2.5、T3.1）
tests/test_core.py       单元测试
```

## 测试状态（交付时）

- `tracks`（除 `bigwig_to_bins`）、`contacts` 的带状矩阵函数、`labels`、`augment`、`metrics`：
  在 numpy/pandas/scipy/scikit-learn 环境下用合成数据测试，`PYTHONPATH=src pytest -q tests/` 共 17 项通过。
- `contacts` 中依赖 cooler/cooltools 的函数、`tracks.bigwig_to_bins`、`losses.py`、`model.py`、
  `scripts/encode_query.py`：只做过语法检查，没有运行过。T1.4、T2.5 的第一步是在真实环境里把它们跑通并补测试。

## 第一次运行

```bash
mamba env create -f env/environment.yml
conda activate tadloop
# PyTorch 按方案 T0.1 单独安装（与本机 CUDA 匹配）
pip install -e .
pytest -q tests/
```
