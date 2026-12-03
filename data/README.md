# data/ —— 数据目录（内容不纳入版本控制）

本目录存放所有数据集与由数据派生的产物。**其中的实际数据文件不会提交到 git**
（见仓库根目录 `.gitignore` 中的 `data/` 规则）。唯一被跟踪的文件是本说明。

原因：CIFAR-10 与 CIFAR-10-C 合计约 3–12 GB，既不应该进 git，也可以完全由脚本重建。

---

## 目录布局

```
data/
├── README.md                  # 本文件（唯一入库的文件）
│
├── cifar-10-python.tar.gz     # 官方压缩包（约 170 MB，torchvision 下载）
├── cifar-10-batches-py/       # 解压后的原始数据（torchvision 自动解压）
│
├── CHECKSUMS.txt              # 下载后自行计算的 SHA-256（T3 生成）
│
├── cifar10c_mirror/           # 官方 CIFAR-10-C 的第三方镜像，约 2.0 GB
│   └── data/*.parquet         #   19 个文件，每个对应一种腐蚀
│
├── cifar10c_ours/             # 用官方 Apache-2.0 代码自行生成
│   ├── seed0/                 #   每个"实现"约 2.9 GB
│   ├── seed1/
│   └── seed2/
│
└── norm_stats.json            # 归一化均值/标准差（只由训练划分计算）
```

> 注意：CIFAR-10 直接落在 `data/` 根下（`data/cifar-10-batches-py/`），
> 这是 torchvision `CIFAR10(root="data")` 的行为，配置中的 `data.root: data` 即指此目录。

---

## 如何获取（计划在 T3 实现）

### CIFAR-10（干净数据）

- 官方来源：`https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`（实测可达，170,498,071 字节）
- 规模：50,000 训练 + 10,000 测试，32×32 RGB，10 类
- 获取方式：`torchvision.datasets.CIFAR10(root="data/cifar10", download=True)`
- **必须记录校验和**：torchvision 不校验哈希，下载被截断或篡改时训练仍会"跑起来"。

### CIFAR-10-C（腐蚀数据）

三条路线（协议 §2.2.2）：

| 路线 | 可行性 | 用途 |
|---|---|---|
| 官方 Zenodo 包 | ❌ 本机 `zenodo.org` 解析为 `0.0.0.0`，被阻断 | — |
| `hf-mirror.com` 第三方镜像 | ✅ 实测 19 个 parquet，约 2.01 GB | 主结果（与文献可比），需校验 |
| 用官方代码自行生成 | ✅ 代码 Apache-2.0，可从 GitHub 获取 | 可控多实现；镜像失效时的备选 |

**镜像版在使用前必须通过 8 项校验（协议 §2.2.4 的 D1–D8）**，包括行数、
标签一致性、取值范围、与自生成版的分布统计对比、以及人工看图。
不通过则不得使用。

---

## 一条重要的一手发现

官方生成脚本 `make_cifar_c.py` **全文没有任何 `np.random.seed(...)` 调用**，
14 处随机抽样全部依赖未设种子的全局 NumPy RNG。因此：

> **官方发布的 CIFAR-10-C 无法用官方脚本重新生成。** 它是"一次抽样的产物"，
> 而不是"一个可复现函数的输出"。

这带来两个后果：

1. 我们自己实现的生成器**必须显式接受 seed**（相对官方实现的有意偏离，需在
   `THIRD_PARTY_NOTICES.md` 与报告 limitations 中声明）；
2. "换一批腐蚀实现会不会改变结论"这个问题**是真实的、可测量的**——
   这构成了本项目"评测噪声"分析（协议 §17）的动机。

详见 [docs/experimental_protocol.md](../docs/experimental_protocol.md) §2.2.3。

---

## 注意

- **不要把数据提交到 git。** 若 `git status` 里出现 `data/` 下的数据文件，
  说明 `.gitignore` 被改坏了。
- **不要手工修改数据文件。** 所有派生数据必须由 `scripts/` 下的脚本生成，
  否则无法复现。
- **归一化统计量只从训练划分（45,000 张）计算**，绝不能包含验证或测试数据（协议 §15 检查 1）。
