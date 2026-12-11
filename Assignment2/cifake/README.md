# Assignment 2 - CIFAKE 真伪图像检测


## 提交内容

- `cifake_real_vs_fake.ipynb`：15 处实现、全部执行输出、Part 5 五题分析和 MLP/CNN 对比明细。
- `output/`：实验图片、`results.csv` 和保存完整训练曲线及环境信息的 `experiment_details.json`。

## 复现

使用 Python、PyTorch、torchvision 和 matplotlib，在 notebook 所在目录运行全部单元。
本次环境为 PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124，GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU。
从 [CIFAKE 官方 Kaggle 数据页面](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) 下载数据，解压为：

```
data/cifake/train/REAL/*.jpg
data/cifake/train/FAKE/*.jpg
data/cifake/test/REAL/*.jpg
data/cifake/test/FAKE/*.jpg
```

首次读取后缓存为 `data/cifake.pt`；本机已准备完整数据和缓存。
压缩包按要求不包含数据集、下载归档和缓存。
默认设置保持为 `N_TRAIN=None`、`N_CLASSIC=20000`、`VAL=5000`、`EPOCHS=10`、`BATCH=256`、`SEED=0`。
实现直接填入课程提供的标记区域；分析使用本次真实结果，未将准确率、聚类一致率和 AUROC 混作同一种指标。
不同硬件、库版本或 CUDA 非确定性算子可能造成小幅数值差异。
