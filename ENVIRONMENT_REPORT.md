# ENVIRONMENT_REPORT.md — 环境审计报告

> 审计日期：2026-12-03
> 审计目的：在写任何一行模型代码之前，确认本项目在这台机器上**能不能做**、**能做什么规模**、**有哪些必须先修的坑**。
> 本文件只记录**实际执行命令得到的真实输出**，不含推测性描述。推测部分单独标注 `[INFERENCE]`。

---

## 1. 审计方法

本报告的事实来自以下命令的实际运行结果：

| 目的 | 命令 |
|---|---|
| 工作区内容 | `Get-ChildItem -Force` |
| Python 版本 | `python --version`、`py --list`、`where.exe python` |
| 已装包 | `python -m pip list`、`python -m pip --version` |
| 导入健康度 | `python _env_probe.py`（逐个 import 关键库） |
| CUDA 可用性 | `python -c "import torch; torch.cuda.is_available()"` |
| 显卡与驱动 | `nvidia-smi`、`nvidia-smi --query-gpu=...` |
| 硬件规格 | `Get-CimInstance Win32_Processor` / `Win32_VideoController` / `Win32_OperatingSystem` |
| 磁盘 | `Get-PSDrive -PSProvider FileSystem` |
| 网络可达性 | `Resolve-DnsName`、`Invoke-WebRequest -Method Head`、`curl.exe -I` |
| git | `git --version` |

---

## 2. 硬件事实

| 项目 | 实测值 | 对本项目的含义 |
|---|---|---|
| 操作系统 | Microsoft Windows 11 家庭版 中文版，版本 10.0.26200，64-bit | 多进程 DataLoader 必须用 `if __name__ == "__main__"` 保护（Windows 用 spawn 而非 fork） |
| CPU | 13th Gen Intel Core i5-13500HX，**14 核 / 20 逻辑线程** | 数据腐蚀生成可并行到 ~12–16 进程；CPU 训练不可行（见 §5） |
| 内存 | **15.7 GB** | 不能把整个 CIFAR-10-C 多份 realizations 一次性读进内存；须按 corruption 分块加载 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU | 唯一的训练算力来源 |
| GPU 计算能力 | **compute_cap = 8.9**（Ada Lovelace，sm_89） | 支持 fp16/bf16 Tensor Core；CUDA 12.x/13.x 的官方 wheel 都覆盖 sm_89 |
| GPU 显存 | **6141 MiB 总量；闲置时已用 1470 MiB；空闲 4451 MiB** | ⚠️ 实际可用约 **4.3 GB**（桌面/壁纸/浏览器长期占用约 1.5 GB） |
| 显卡驱动 | 592.27，driver-reported CUDA 13.1 | 向下兼容 cu12x / cu13x 运行时 |
| 核显 | Intel UHD Graphics | 不参与 CUDA 计算 |

`[INFERENCE]` 关于显存的判断：
- 4.3 GB 可用显存 ⇒ **只能做 CIFAR 规模（32×32）训练**，配合 AMP（混合精度）与 batch ≤ 256。
- ImageNet 规模的训练（ResNet-50 / 224×224 / batch 256）需要 ≥ 11 GB，**本项目明确不做**。
- 这恰好把项目逼成一个**聚焦、可辩护**的题目，而不是"什么数据集都碰一下"。

---

## 3. 软件事实

### 3.1 解释器

| 项目 | 值 |
|---|---|
| 主解释器 | `F:\python\python.exe` —— **Python 3.12.9** |
| 次解释器 | `C:\Users\pipi2\AppData\Local\Microsoft\WindowsApps\python.exe`（Windows Store 占位，勿用） |
| 安装形态 | **系统级安装，不是虚拟环境** ⚠️ |
| pip | 24.3.1 |
| git | 2.45.1.windows.1 ✅ |

### 3.2 已安装的关键库与**健康度**

用 `_env_probe.py` 逐个真实 `import`，结果如下（13 个库中 **11 个可用，2 个损坏**）：

| 库 | 版本 | 状态 |
|---|---|---|
| numpy | 2.4.6 | ✅ |
| pandas | 3.0.3 | ✅ |
| scipy | 1.17.1 | ✅ |
| **matplotlib** | **3.8.2** | ❌ **ImportError: numpy.core.multiarray failed to import** |
| **seaborn** | **0.13.2** | ❌ 同上（依赖 matplotlib） |
| scikit-learn | 1.9.0 | ✅ |
| scikit-image | 0.26.0 | ✅ |
| opencv-python | 4.13.0.92 | ✅ |
| **torch** | **2.11.0+cpu** | ⚠️ 可导入，但 **CPU-only 构建** |
| **torchvision** | **0.26.0+cpu** | ⚠️ 同上 |
| PyYAML | 6.0.3 | ✅ |
| tqdm | 4.67.3 | ✅ |
| Pillow | 12.1.1 | ✅ |

**损坏原因（实测报错原文）**：`matplotlib 3.8.2` 是针对 NumPy 1.x 编译的，而当前 NumPy 是 2.4.6，ABI 不兼容：
> `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.4.6 as it may crash.`

**影响**：**现在无法出任何图**。而本项目的核心交付物就是图表（腐蚀误差曲线、相关矩阵、PCA）。这是必须先修的。

### 3.3 缺失的库

以下库当前**未安装**，本项目会用到的已标出：

| 库 | 用途 | 是否需要 |
|---|---|---|
| `pytest` | 单元测试 / 冒烟测试 | ✅ 需要（规则 9 要求"运行了什么测试"） |
| `timm` | 现成模型库 | ❌ 不需要（我们用自己实现的 CIFAR 版网络，更可控、更适合讲清楚） |
| `einops` | 张量重排 | ⭕ 可选 |
| `ipykernel` / `notebook` | Jupyter | ⭕ 可选（分析用脚本 + matplotlib 即可，不必引入 notebook） |
| `protobuf` | TensorBoard 依赖 | ⭕ 可选（`tensorboard` 已装，但本项目用 `metrics.json` + 日志即可） |
| `numba` | 加速腐蚀生成 | ⭕ 可选（先用并行进程解决） |

### 3.4 CUDA 状态（**阻塞级问题**）

```
torch 2.11.0+cpu
cuda available: False
cuda build: None
```

`nvidia-smi` 显示 GPU 正常在线（RTX 4050，6141 MiB，驱动 592.27），但 **PyTorch 是 CPU 构建，`torch.cuda.is_available()` 返回 False**。
`[INFERENCE]` 这意味着当前所有训练都会跑在 20 个 CPU 线程上。详见 §5 的量化估算——这会直接让整个实验计划从"两周"变成"半年"。

---

## 4. 网络可达性事实

| 目标 | 结果 | 说明 |
|---|---|---|
| pypi.org | ✅ 200 | |
| pypi.tuna.tsinghua.edu.cn | ✅ 200 | 国内 PyPI 镜像可用 |
| github.com / raw.githubusercontent.com / api.github.com | ✅ 200 | 官方代码与仓库元数据可取 |
| www.cs.toronto.edu | ✅ 200（`cifar-10-python.tar.gz`，170,498,071 字节） | **CIFAR-10 原始数据可下载** |
| download.pytorch.org | ⚠️ 不稳定 | 同一 URL 时通时断，`pip` 报 `ConnectionResetError(10054)` |
| **zenodo.org** | ❌ **DNS 解析为 `0.0.0.0`** | **官方 CIFAR-10-C / CIFAR-100-C 的 Zenodo 下载被阻断** |
| huggingface.co | ❌ 超时 | 直连不可用 |
| **hf-mirror.com** | ✅ 200 | **HF 镜像可用，且其 dataset API 可查询** |
| mirror.sjtu.edu.cn (pytorch-wheels) | ✅ 200 | 有 `torch-2.11.0+cu126-cp312-cp312-win_amd64.whl` 与 `+cu128`，以及 `torchvision-0.26.0+cu126` |
| mirrors.nju.edu.cn (pytorch whl) | ✅ 200 | 同上，作为备份源 |
| www.modelscope.cn | ✅ 200 | 备用数据源 |

### 4.1 关于 CIFAR-10-C 的可获得性（已核查，非推测）

官方 CIFAR-10-C 在 Zenodo（被阻断）。在 `hf-mirror.com` 的 dataset API 上实测搜到多个镜像，其中：

**`xinlinzz/cifar-10-c`** 的 `data/` 目录实际列出的文件为 **19 个 parquet**，总计 **2.01 GB**，文件名与官方 CIFAR-10-C 的 19 种腐蚀完全对应：

```
brightness, contrast, defocus_blur, elastic_transform, fog, frost,
gaussian_blur, gaussian_noise, glass_blur, impulse_noise, jpeg_compression,
motion_blur, pixelate, saturate, shot_noise, snow, spatter,
speckle_noise, zoom_blur
```

**已核实（2026-12-03，查证记录见下）**：CIFAR-10-C 的官方设定为 **19 种腐蚀 × 5 个 severity × 10,000 张 = 950,000 张测试图**，与上述 19 个文件完全对应。许可为 **CC BY 4.0**，官方发布页为 Zenodo record **2535967**（本机被阻断），对应论文为 *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*（Hendrycks & Dietterich，ICLR 2019）。
> 查证方式：读取 stable-datasets 项目的 CIFAR-10-C 数据集文档页（该页明确列出 19 种腐蚀名、950,000 张、5 个 severity，并给出论文题名、作者、会议与 Zenodo 记录号的引用块）。

**注意：这是第三方镜像，不是官方发布渠道** ⇒ 必须做完整性校验后才能用于论文级实验（详见 ROADMAP 的 T3）。

`[PENDING]` **仍未核实**（属于"记忆中的数字"，核实前禁止使用）：
- ImageNet-C 的腐蚀数量是否为 15 种，以及 CIFAR 版相比 ImageNet 版具体多出哪几种；
- 腐蚀的四大族（噪声 / 模糊 / 天气 / 数字）的**精确成员归属** —— 已发现二手资料在 `brightness` 与 `spatter` 的归类上不一致。

以上两项在 T2 从论文原文核实后才可写入报告。

---

## 5. 磁盘与计算力

### 5.1 磁盘

| 盘 | 已用 | 空闲 |
|---|---|---|
| C: | 186.6 GB | **12.9 GB** ⚠️ |
| D: | 98.6 GB | 44.9 GB |
| E: | 99.4 GB | 32.4 GB |
| **F:（项目所在盘）** | 1017.5 GB | **845.5 GB** ✅ |

**结论**：数据和 checkpoint 全部放 F:。同时必须把 pip 缓存、torch hub 缓存从 C: 挪到 F:，否则 12.9 GB 的 C: 会在装完 CUDA 版 torch 后被吃光。

### 5.2 CPU-only 与 GPU 的耗时对比估算 `[INFERENCE]`

CIFAR-10 上的 CIFAR 版 ResNet-18，200 epoch，batch 128，约 5 万训练图：

| 设备 | 单次训练耗时（估算） | 24 次训练的矩阵实验 |
|---|---|---|
| 20 线程 CPU | **10–20 小时** | 10–20 天（不可接受） |
| RTX 4050（AMP, batch 128） | **45–90 分钟** | **约 1 天** |

这个估算基于：CIFAR 版 ResNet-18 单图前向约 0.5 GFLOPs 量级、训练约为前向 3 倍、4050 有效吞吐按 10–15 TFLOPS 计。**该数字是估算，必须在 T4 用一次真实计时校准**，校准结果要回写到 ROADMAP。

---

## 6. 关键发现汇总（按优先级）

| 编号 | 级别 | 发现 | 处理任务 |
|---|---|---|---|
| **B1** | 🔴 阻塞 | PyTorch 是 CPU-only，GPU 不可用；不修则训练慢 10–20 倍 | T1 |
| **B2** | 🔴 阻塞 | matplotlib/seaborn 在当前 numpy 2.4.6 下 import 失败，无法出图 | T1 |
| **B3** | 🟠 重要 | 系统级 Python 无虚拟环境，且 numpy 2.4.6 / pandas 3.0.3 过新，混装风险高 | T1 |
| **B4** | 🟠 重要 | Zenodo 被 DNS 阻断，官方 CIFAR-10-C 无法直接下载 | T3 |
| **B5** | 🟡 注意 | 显存仅 4.3 GB 可用 ⇒ 项目规模必须锁定在 CIFAR-32×32 | 已写入 ROADMAP 范围 |
| **B6** | 🟡 注意 | C: 仅剩 12.9 GB ⇒ 所有缓存必须重定向到 F: | T1 |

---

## 7. 可行性结论

**可行**。判断依据：

1. RTX 4050（sm_89, 4.3 GB 可用）**足以**完成 CIFAR-10 / CIFAR-100 规模的多模型、多训练策略矩阵实验。这正好覆盖本项目需要的全部实验。
2. CIFAR-10 原始数据（170 MB）与官方腐蚀代码（Apache-2.0）都可访问；官方 CIFAR-10-C 有经验证的镜像路径 + 自行重生成两条互补路线。
3. 全部依赖都能从国内镜像拿到，其中包括 CUDA 版 PyTorch 与匹配的 torchvision。

**必须放弃的方向**（写在这里是为了以后不要反复讨论）：
- ImageNet / ImageNet-C 规模训练与评测（显存与时间都不允许）；
- 大规模对抗训练（PGD 需要数十倍算力）；
- 任何需要从零预训练的模型（如 ViT / CLIP）；
- 依赖闭源 API 或付费算力的实验。

**修复 B1/B2/B3 之后**，这台机器就是一个合格的、可以做严肃小规模实证研究的平台。

---

## 8. 本报告不覆盖的内容

- 未验证 Python 3.12 与各库的完整兼容矩阵（只验证了实际用到的 13 个库）。
- 未下载任何数据集，未生成任何腐蚀数据。
- 未创建虚拟环境，未安装任何包。
- 未做任何训练或推理。

> ⚠️ 以上是 T1 **之前**的状态。T1 已在同一天完成并改变了环境，见 §9。

---

## 9. T1 之后的机器状态（2026-12-03 更新）

> §1–§8 记录的是 T1 **之前**的原始状态，作为审计留证保留、不再修改。
> 本节记录 T1 修复后的实测结果。两者对照，即可看出 T1 究竟改了什么。

### 9.1 阻塞项状态

| 编号 | 状态 | 证据（实测） |
|---|---|---|
| **B1** | ✅ **已解决** | `torch 2.11.0+cu126`，`cuda_available = true`，CUDA build `12.6`，cuDNN `91002` |
| **B2** | ✅ **已解决** | `matplotlib 3.11.2` 可导入，且能完整走完"建图 → 渲染 → 存 png"（测试通过） |
| **B3** | ✅ **已解决** | 独立 venv 位于 `.venv`；直接依赖锁定在 `requirements.txt`，完整环境锁定在 `requirements.lock.txt` |
| **B6** | ✅ **已解决** | 缓存重定向到 `<repo>\.cache`（pip / matplotlib / torch / huggingface 四个子目录） |
| **B4** | ⏳ 未处理 | 属 T3 范畴（Zenodo 仍被阻断） |
| **B5** | ✅ 已确认 | 实测显存 **6.0 GiB 总量 / 4.95 GiB 空闲** |

### 9.2 关键实测数字

来源：`results/env_probe.json`（由 `scripts/01_probe_env.py` 生成，2026-12-03T13:37:14）

| 项目 | 实测值 |
|---|---|
| Python（venv） | 3.12.9 @ `F:\deep learning\.venv\Scripts\python.exe` |
| torch / torchvision | 2.11.0+cu126 / 0.26.0+cu126 |
| CUDA build / cuDNN | 12.6 / 91002 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU，capability **8.9**，**20** 个 SM |
| 显存 | 6.0 GiB 总 / 4.95 GiB 空闲 |
| bf16 支持 | **True** |
| `tf32_matmul_enabled` | **False**（torch 2.11 对矩阵乘默认关闭 TF32） |
| torch 线程数 | 14（= 物理核数） |
| **matmul fp32** | 25.24 ms / 次 ⇒ **5.45 TFLOPS** |
| **matmul fp16** | 6.45 ms / 次 ⇒ **21.33 TFLOPS** |
| **matmul bf16** | 6.90 ms / 次 ⇒ **19.92 TFLOPS** |
| 种子可复现 | torch ✅ / numpy ✅ |

### 9.3 对 ROADMAP 算力估算的校准意义

ROADMAP §4.3 的耗时估算建立在"有效吞吐 10–15 TFLOPS"这一 `[INFERENCE]` 假设上。现在有了实测依据：

- **fp16 矩阵乘实测 21.33 TFLOPS** —— 这是**矩阵乘峰值**，卷积训练的实际有效吞吐会低于它（受限于卷积实现、数据加载、内存带宽）。
- **fp32 只有 5.45 TFLOPS，是 fp16 的约 1/4** ⇒ **混合精度（AMP）不是可选项，而是必需品**。若用纯 fp32 训练，耗时约为 fp16 的 4 倍。
- 因此 ROADMAP 的 "45–90 分钟 / 次" 仍在合理区间内，**但最终数字必须由 T4 的一次真实训练确定**，本报告不替代 T4 的实测。

### 9.4 T1 过程中新发现的注意事项（会影响后续任务）

1. **`tf32_matmul_enabled = false`**：torch 2.11 默认对矩阵乘关闭 TF32。我们主要用 fp16/bf16 AMP，影响有限，但**必须在每次实验的 `env.txt` 中记录这个状态**（它影响数值结果的可复现性）。
2. **PowerShell 是 5.1 而不是 7**：`$PSVersionTable.PSVersion` = 5.1.26100。因此：
   - `.ps1` 文件**必须存为 UTF-8 with BOM**，否则 5.1 会用 GBK 解析含中文的脚本并报语法错误（本报告写作过程中真实踩到过一次）。
   - 脚本**生成**的 `pip.ini` 却必须**无 BOM**，否则 Python 的 `configparser` 会把首行读成 `\ufeff[global]`，使 `index-url` 静默失效。
   - 两个方向相反的要求已写入 `.editorconfig` 与脚本的 `.NOTES` 段。
3. **中文 stdout 编码**：Python 按系统代码页（GBK）输出到管道。把输出**重定向到文件**时会出现编码不一致，因此 **T4 的日志必须用 `logging.FileHandler(encoding="utf-8")` 显式写 UTF-8**，而不是依赖 shell 重定向。
4. **pip 索引可用性**：`download.pytorch.org` 不稳定（连接被重置），但 SJTU 镜像 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu126` 是**标准 PEP 503 索引**，`--index-url` 可直接使用；NJU 为备用源。

### 9.5 环境指纹（可直接用于论文 "Experimental Setup" 一节）

```
CPU      : Intel Core i5-13500HX (14 cores / 20 threads)
RAM      : 15.7 GB
GPU      : NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM, sm_89, 20 SMs
Driver   : 592.27
OS       : Windows 11 (10.0.26200), 64-bit
Python   : 3.12.9
PyTorch  : 2.11.0+cu126 (CUDA 12.6, cuDNN 91002)
```

> 说明：以上均为 `results/env_probe.json` 中的实测值，可直接引用；若更换机器，必须重跑 `scripts/01_probe_env.py` 并更新此节。
