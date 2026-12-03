# Robustness of Deep Learning Models Under Image Corruptions

> 在 CIFAR-10 上训练 ResNet-18，比较四种训练策略（无增强 / 基础增强 / MixUp / AugMix）
> 对模型在 **CIFAR-10-C** 图像腐蚀下的鲁棒性影响。每一项结论都附带不确定度与可复现产物。

**当前状态：训练管线已跑通（C1/C2/C3），正在跑 200 epoch 完整实验；CIFAR-10-C 数据层进行中。**
腐蚀指标（MCA / mCE / ECE-on-corrupted）尚待数据层完成后补齐。

---

## 研究问题

> **不同数据增强策略能否提高 ResNet 模型面对图像损坏时的鲁棒性？**

四个实验条件（嵌套设计，便于分离效应）：

| 条件 | 图像层面变换 | 批次层面 | 作用 |
|---|---|---|---|
| **C1** 基础训练 | `ToTensor + Normalize` | — | 纯 ERM 对照 |
| **C2** 基础数据增强 | `RandomCrop(32, pad=4) + HFlip` | — | CIFAR 最小标准增强 |
| **C3** MixUp | 同 C2 | 凸组合样本与标签 | 隔离 MixUp 的增量 |
| **C4** AugMix | 同 C2 | 混合增强链 + JSD 一致性损失 | 隔离 AugMix 的增量 |

`C1 → C2` 回答"有没有增强"；`C2 → C3/C4` 回答"哪种增强"。

### 诚实声明

这个问题在文献中**已有部分答案**（R20 AugMix、R12 噪声增强、R14 自动增强均报告过正向效果）。
本项目的定位不是"首次发现增强有用"，而是：

1. 在 **CIFAR-10 / ResNet-18** 这一受控设置下独立复现，并为每个差异附上**置信区间**；
2. 提供**完整可复现**的产物（配置指纹、数据校验和、环境指纹）；
3. 附带一个一手发现：官方 CIFAR-10-C 生成脚本**没有设置随机种子**，因此发布的那一份数据无法被重新生成。

详见 [docs/experimental_protocol.md](docs/experimental_protocol.md) §0。

---

## 项目进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| T0 | 环境审计、项目规则、路线图 | ✅ |
| T1 | 环境固化（CUDA PyTorch、缓存重定向） | ✅ |
| T2 | 文献调研（24 篇，元数据逐条核验） | ✅ |
| T2.6 | 实验协议 v1.0（预注册） | ✅ |
| — | 项目结构、模块骨架、数据层（CIFAR-10 + 泄漏审计） | ✅ |
| — | 训练管线、Baseline(C2)、MixUp(C3)、ECE | ✅ |
| — | 短跑验证（5 epoch，见 `results/metrics/`） | ✅ |
| T3 | CIFAR-10-C 获取与 8 项校验 | 🟡 下载中 |
| T4–T5 | 200 epoch 完整实验（C1/C2/C3） | 🟡 运行中 |
| T6 | AugMix（C4） | ⬜ 超参待核实 |
| T7–T10 | 腐蚀评测、消融、分析、报告 | ⬜ |

---

## 目录结构

```
.
├── README.md                  # 本文件
├── PROJECT_RULES.md           # 项目最高约束（工作规则 + 执行细则）
├── ROADMAP.md                 # 实施路线图
├── ENVIRONMENT_REPORT.md      # 环境审计事实
├── NOTES.md                   # 实验日志（含负结果与待核实清单）
├── pyproject.toml             # 打包元数据（pip install -e .）
├── requirements-cu126.txt     # CUDA 版 torch（必须先装）
├── requirements.txt           # 其余直接依赖（精确版本）
├── requirements.lock.txt      # 完整环境快照
├── pytest.ini                 # 测试配置
├── .gitignore / .gitattributes / .editorconfig
│
├── configs/                   # 实验配置（YAML，继承 base.yaml）
│   ├── base.yaml              # 四条件共享的超参（唯一来源）
│   ├── c1_none.yaml
│   ├── c2_basic.yaml
│   ├── c3_mixup.yaml
│   └── c4_augmix.yaml
│
├── src/                       # 可复用代码（可安装为包）
│   ├── __init__.py
│   ├── config.py              # 配置加载 / 继承合并 / 指纹
│   ├── utils.py               # 种子 / 环境指纹 / 日志 / CSV·JSON 落盘
│   ├── data.py                # 数据划分 / 归一化统计 / 变换（腐蚀加载待 T3）
│   ├── models.py              # ResNet-18 (CIFAR 变体)
│   ├── metrics.py             # MCA / mCE_raw / rCE / Wilson CI / bootstrap
│   ├── train.py               # 训练入口（骨架，dry-run 可用）
│   └── evaluate.py            # 评测入口（骨架，dry-run 可用）
│
├── tests/                     # pytest
│   ├── test_smoke.py          # 环境冒烟（CUDA、绘图、依赖）
│   ├── test_config.py         # 配置继承 / 指纹 / 错误处理
│   ├── test_data.py           # 划分泄漏、分层、变换确定性
│   ├── test_model.py          # 参数量、形状、logits、初始化复现
│   └── test_metrics.py        # 指标数学正确性
│
├── scripts/                   # 一次性/环境类脚本
│   ├── 00_setup_env.ps1       # 幂等的环境安装
│   ├── 01_probe_env.py        # 环境探针（TFLOPS、种子、依赖）
│   └── 02_verify_refs.py      # 文献元数据核验
│
├── docs/                      # 研究文档
│   ├── literature_review.md
│   ├── reference_list.md
│   ├── research_gaps.md
│   └── experimental_protocol.md
│
├── data/                      # 数据（不入库，见 data/README.md）
├── results/
│   ├── figures/               # 图表
│   ├── metrics/               # 结构化指标（JSON/CSV）
│   └── env_probe.json         # 环境指纹实测值
├── notebooks/                 # 探索性分析（非复现流程的一部分）
└── reports/                   # 报告草稿
    └── research_report.md
```

---

## 安装

> ⚠️ **顺序很重要。** 先装 CUDA 版 torch，再装其余依赖，最后装本包。
> 若先用 `pip install .` 或 `pip install torch`，会装上 **CPU 版 torch**，
> 而 `import torch` 依然成功 —— 这个错误只在 `torch.cuda.is_available()` 为 `False` 时才暴露。

### 1. 创建虚拟环境

```powershell
python -m venv .venv
```

### 2. 安装 CUDA 版 PyTorch（约 2.6 GB）

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cu126.txt
```

- 默认使用 SJTU 镜像（`https://mirror.sjtu.edu.cn/pytorch-wheels/cu126`）。
- 备用源：`https://mirrors.nju.edu.cn/pytorch/whl/cu126`
- 目标：`torch==2.11.0+cu126` + `torchvision==0.26.0+cu126`（wheel 标签 `cp312`，对应 Python 3.12）

### 3. 安装其余依赖与本包

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

### 4. 验证安装

```powershell
# 环境探针：GPU、TFLOPS、种子可复现性、依赖健康度
.\.venv\Scripts\python.exe scripts\01_probe_env.py

# 测试套件
.\.venv\Scripts\python.exe -m pytest tests -q
```

期望：探针退出码 0；测试全部通过（当前 119 项）。

> 也可以直接运行 `.\scripts\00_setup_env.ps1`，它把上面第 1–3 步全部包进去，且可重复执行。
> 注意该脚本必须保存为 **UTF-8 with BOM**（PowerShell 5.1 会用系统代码页解析无 BOM 的脚本）。

---

## 运行

当前阶段（骨架）可用的命令：

```powershell
# 打印某个条件的完整运行计划（读配置、建模型、统计参数量；不训练）
.\.venv\Scripts\python.exe -m src.train --config configs/c4_augmix.yaml --dry-run

# 打印评测计划（不加载数据与检查点）
.\.venv\Scripts\python.exe -m src.evaluate --config configs/c4_augmix.yaml --dry-run
```

**必须用 `python -m src.train`，不要用 `python src\train.py`**：前者把仓库根目录加入 `sys.path`，
后者会因 `src` 不在路径上而 `ModuleNotFoundError`（源码里已做兼容处理，但 `-m` 是推荐用法）。

训练循环将在 T4 实现。现在直接运行（不加 `--dry-run`）会明确抛出 `NotImplementedError`。

---

## 配置系统

配置文件分两层：

```
base.yaml            ← 四个条件共享的全部超参（epochs、lr、batch、数据划分…）
   ↑ extends
c1_none.yaml         ← 只写与 base 不同的部分
c2_basic.yaml
c3_mixup.yaml
c4_augmix.yaml
```

**为什么用继承而不是复制**：如果四个条件各抄一份完整配置，那么"改一个共享超参"时很容易漏掉某个条件——
而不公平往往就是这么产生的。继承保证共享部分**在物理上只有一份**，并且有测试守着
（`tests/test_config.py::test_inherits_shared_hyperparameters_from_base`）。

每份配置会被计算一个**指纹**（`config_fingerprint`），写入 run 目录。
评测前要求 git 工作区干净、指纹与训练时一致（协议 §18 的门禁）。

---

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q          # 全部
.\.venv\Scripts\python.exe -m pytest tests -v          # 详细
.\.venv\Scripts\python.exe -m pytest tests\test_metrics.py -q   # 单个文件
```

测试不是"覆盖率装饰"，每条都对应一个具体的失败模式。例如：

- `test_data.py::test_disjoint_and_covering` —— 训练/验证集相交就是**数据泄漏**；
- `test_model.py::test_parameter_count_matches_cifar_variant` —— 参数量写死 11,173,962，
  用来保证用的是 CIFAR 变体而不是 ImageNet 版 ResNet-18；
- `test_metrics.py::test_rejects_percentage_scale` —— 把 95.0 当 0.95 传进来必须报错；
- `test_config.py::test_c4_parameters_are_explicitly_null` —— 防止有人把猜测的 AugMix 超参当成定稿值。

---

## 数据

数据文件**不入库**（见 `.gitignore`）。获取方式与校验流程见 [data/README.md](data/README.md)。

---

## 文档

| 文档 | 内容 |
|---|---|
| [PROJECT_RULES.md](PROJECT_RULES.md) | 工作规则与执行细则（每轮对话结构、证据标签、不可逆操作清单） |
| [ROADMAP.md](ROADMAP.md) | 任务分解、计算预算、风险登记 |
| [ENVIRONMENT_REPORT.md](ENVIRONMENT_REPORT.md) | 硬件/软件/网络实测事实与环境指纹 |
| [docs/literature_review.md](docs/literature_review.md) | 24 篇论文评述（区分作者结论与我的分析） |
| [docs/reference_list.md](docs/reference_list.md) | 参考文献元数据与核验状态 |
| [docs/research_gaps.md](docs/research_gaps.md) | 研究缺口与项目重定位 |
| [docs/experimental_protocol.md](docs/experimental_protocol.md) | **实验协议 v1.0（预注册）** |
| [NOTES.md](NOTES.md) | 实验日志、负结果、待核实清单 |

---

## 许可证

**待定。** 发布前需要决定本项目代码的许可证。

第三方组件将在 T3 vendor 官方腐蚀实现时处理，届时补充 `THIRD_PARTY_NOTICES.md`：
- `hendrycks/robustness` —— Apache-2.0
- `google-research/augmix` —— Apache-2.0

---

## 引用

本项目的参考文献见 [docs/reference_list.md](docs/reference_list.md)。
若使用本项目代码，请引用其中标注为本项目原创的部分（正式引用格式待发布时确定）。
