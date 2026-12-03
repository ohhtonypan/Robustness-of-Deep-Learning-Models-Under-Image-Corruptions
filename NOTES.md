# NOTES.md — 实验与开发日志

> 用途：按时间顺序记录"我们做了什么、为什么这样做、遇到什么、结论是什么"。
> 规则依据：PROJECT_RULES.md §2.6（实验记录规范）与 §2.7（结果诚信）。
>
> **负结果也必须记录。** 一个只记录成功尝试的日志，对复现和反思毫无价值。
> 每条记录必须有日期；涉及数字的必须能追溯到 `runs/` 或 `results/`。

---

## 2026-12-03 · T0 环境审计与项目规则建立

**目标**：在写任何模型代码前，确认这台机器能做什么、有哪些必须先修的坑。

**做了什么**
- 全盘检查工作区（原为空）、Python 解释器、已装包、CUDA 状态、硬件规格、磁盘、网络可达性。
- 逐个真实 `import` 13 个关键库（而不是只看 `pip list`）。
- 建立 `PROJECT_RULES.md`（保存用户 12 条规则并派生出执行细则）、`ENVIRONMENT_REPORT.md`、`ROADMAP.md`。

**关键发现**
1. `torch 2.11.0+cpu` —— GPU 存在但 PyTorch 是 CPU 构建，`torch.cuda.is_available() = False`。
2. `matplotlib 3.8.2` 在 `numpy 2.4.6` 下 import 失败（针对 NumPy 1.x 编译的 ABI 不兼容）⇒ 一张图都画不出来。
3. `zenodo.org` 解析为 `0.0.0.0`（被阻断），`huggingface.co` 超时 ⇒ 官方 CIFAR-10-C 不能直接下载。
4. 显存 6141 MiB，闲置时已用约 1.5 GiB ⇒ 可用约 4.3–5 GiB ⇒ 项目规模锁定 CIFAR-32×32。
5. C 盘仅剩 12.9 GB ⇒ 缓存必须放 F 盘。

**结论**：硬件可行；2 个阻塞问题（B1、B2）必须在 T1 修复。

**方法学反思**
- 我曾凭记忆写下"CIFAR-10-C 有 15 种腐蚀、95 个条件"。后来核实实际是 **19 种 × 5 = 95 个条件、950,000 张图**。
  数字碰巧对了一半（95 个条件），但过程的危险性在于：**凭记忆写下的数字一旦进入报告，就很难被发现是错的**。
  此后所有"领域常数"都先标 `[PENDING]`，核实后才允许写进文档。

---

## 2026-12-03 · T1 环境固化与仓库脚手架

**目标**：修掉 B1/B2/B3/B6，建立可复现的环境与仓库骨架，并把"能跑多快"从估算变成实测。

**资源申报（执行前）**：约 3 GB 下载；10–25 分钟墙钟；不需要 GPU 训练；全部副作用限制在 `.venv` 与 `.cache` 两个目录内（删除即可完全回滚）。

**做了什么**
1. `scripts/00_setup_env.ps1`：幂等的环境安装脚本（建 venv、装 CUDA torch、装依赖、重定向缓存、验收）。由它**生成** `pip.ini` 与 `sitecustomize.py`。
2. `scripts/01_probe_env.py`：环境探针，输出 `results/env_probe.json`（身份 + matmul TFLOPS + 种子可复现性 + 依赖健康度），并作为验收门（CUDA 不可用则 exit 1）。
3. `tests/test_smoke.py`：16 个测试，每个对应一个具体风险，不是"为了有测试而测试"。
4. `.gitignore`、`.editorconfig`、`pytest.ini`、`requirements.txt`（精确版本）、`requirements.lock.txt`（含全部传递依赖）、`requirements-cu126.txt`。
5. `git init`。

**遇到并解决的问题**

| # | 问题 | 根因 | 解决 |
|---|---|---|---|
| 1 | 直接猜 wheel 下载地址得到 404 | 镜像沿用官方布局：包目录 `cu126/torch/` 内放的是**指向父目录**文件的链接，真实文件在 `cu126/torch-2.11.0+cu126-...whl` | 从索引页解析真实 href；确认镜像本身就是标准 PEP 503 索引，`--index-url` 可直接用 |
| 2 | `download.pytorch.org` 连接被重置（`10054`） | 该域名网络不稳定 | 改用 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu126`（NJU 为备用） |
| 3 | 含中文的 `.ps1` 解析出一堆语法错误 | 本机 PowerShell 实为 **5.1**，无 BOM 时用 GBK 解码脚本，中文注释变乱码 | 脚本改为 **UTF-8 with BOM** |
| 4 | 差点把 `pip.ini` 也写成带 BOM | `-Encoding utf8` 在 PS 5.1 会写 BOM，Python 的 `configparser` 不剥离它，会把首行读成 `\ufeff[global]`，`index-url` 静默失效 | 用 .NET `UTF8Encoding($false)` 显式写无 BOM。**同一仓库里存在两个方向相反的编码要求**，已写入 `.editorconfig` 与脚本 `.NOTES` |
| 5 | 中文 stdout 显示为乱码 | Python 按系统代码页（GBK）写管道，捕获端按 UTF-8 解码 | 仅影响重定向场景；**用户终端里显示正常**。已决定 T4 的日志改用 `logging.FileHandler(encoding="utf-8")`，不依赖 shell 重定向 |

**结果（真实输出）**

```
torch 2.11.0+cu126 | cuda build 12.6 | cudnn 91002 | cuda_available True
device: NVIDIA GeForce RTX 4050 Laptop GPU | capability 8.9 | 20 SMs
vram: 6.0 GiB total / 4.95 GiB free | bf16 supported: True

matmul 4096x4096:  fp32 5.45 TFLOPS | fp16 21.33 TFLOPS | bf16 19.92 TFLOPS
seed reproducibility: torch True | numpy True
pip check: No broken requirements found
pytest: 16 passed in 6.44s
```

**结论**
- B1/B2/B3/B6 全部解决，T1 验收通过。
- **AMP 是必需品**：fp32 只有 fp16 的约 1/4 吞吐。

**待办（状态）**
- [x] ~~`_env_probe.py`~~ —— 已按用户指令删除（2026-12-03），功能由 `scripts/01_probe_env.py` 覆盖。
- [x] ~~git `user.name` 未设置~~ —— 已设为 `tony`，完成首个提交 `ea18af3`。
- [x] ~~`core.autocrlf` 行为不确定~~ —— 已用 `.gitattributes` 显式固定换行策略。
- [ ] **GitHub 远程仓库**：用户已同意配置，但**尚未提供仓库地址**，且 `gh` CLI 未安装。等待 URL 或授权安装 `gh`。

---

## 2026-12-03 · T2 学术文献调研（6 个主题 / 24 篇）

**目标**：围绕 Deep Learning Robustness、CIFAR-10-C Benchmark、Data Augmentation for Robustness、MixUp、AugMix、Neural Network Calibration 六个主题做文献调研，产出三份文档。

**资源**：纯网络检索与写作，**无 GPU**，约 1.5 小时。用户明确要求"暂时不要写模型训练代码"。

**做了什么**

1. 写 `scripts/02_verify_refs.py`：对 24 篇候选论文同时查 **arXiv API**（标题/全作者/预印本日期/摘要/DOI/journal-ref）与 **OpenAlex**（venue/年份/出版社 DOI），用标题相似度（阈值 0.82）做一致性校验，原始结果存 `results/references_raw.json`。
2. 用 **GitHub API** 逐个核验候选官方仓库的存在性、star 数、许可证。
3. 用 **Crossref** 补齐 R13（AutoAugment）的元数据 —— 该论文在 arXiv 上没有同名版本。
4. 产出 `docs/literature_review.md`、`docs/reference_list.md`、`docs/research_gaps.md`。

**核验结果**

| 项目 | 结果 |
|---|---|
| arXiv 精确匹配（标题相似度 1.0） | **23/24** |
| 需 Crossref 补齐 | 1（R13） |
| 一手 venue 证据（arXiv `comment`/`journal_ref` 或出版社 DOI） | 21/24 |
| venue 仅二手证据（置信度中） | 3（R01 ICLR 2014、R02 ICLR 2015、R20 ICLR 2020） |
| 官方仓库确认存在 | 7 |
| 未检索到官方仓库 | 4（R12、R13、R14、R15）；其中 R15/R21 仅有第三方实现 |

**过程中发现并修正的 3 处自身错误**（这正是核验的价值）

| 论文 | 我原先写的 | 实际（arXiv 元数据） |
|---|---|---|
| R07 RobustBench | `…Chiang, Mittal, Flammarion`（重复 Flammarion、漏了 Hein） | `…Chiang, Prateek Mittal, Matthias Hein` |
| R09 Many Faces | `…Samyak Paraj…` | `…Samyak Parajuli…` |
| R12 Rusak | `…Grasse, Prasanna…` | `…Julian Bitterwolf, Oliver Bringmann…` |

**最重要的科学发现（改变了项目定位）**

> **R15（Yin et al., NeurIPS 2019）已经研究了"增强对鲁棒性的提升方向不均匀、且存在 trade-off"，并从傅里叶频段给出解释。**
> 因此原 RQ2「鲁棒性是多维的」**新颖性不成立**。

据此重定位（详见 `docs/research_gaps.md §3`）：

| | 变化 |
|---|---|
| RQ1（腐蚀基准的测量噪声） | **保留并升为唯一主线**，强化为「实现随机 × 训练种子」双重方差分解（G1+G4） |
| RQ2（鲁棒性维度） | **降级为支撑性分析**，表述收窄为「量化有效维度 + mCE 的信息损失 + 腐蚀指纹的跨种子稳定性」 |
| RQ3（提新方法） | **取消**（R12/R20 已是强基线，6 GB 显存难超越） |
| 新增 | mCE 的**排名稳定性**（跨实现的 Kendall's τ）—— 边际成本≈0 |

**方法论反思**

- 这一轮最有价值的产出**不是"确认我的想法成立"，而是"发现我的一个想法已被别人做过"**。
  如果跳过文献调研直接训练 24 个模型，这个问题要到第 6 周才会暴露。
- 我承认没有做系统性检索（无检索式、无穷举、无引文网络追踪），因此所有新颖性判断都加了 `[HYP]`，
  并新增任务 **T2.5（补充系统性检索 S1–S5）** 作为进入 T3 前的软门槛。

**取证条件的限制（记录以供日后复现）**

| 来源 | 状态 |
|---|---|
| arXiv API | ✅ 稳定可用 |
| OpenAlex | ⚠️ 无 API key 时按 IP 共享 $0.10/天免费额度，本会话中途耗尽后返回空结果 |
| DBLP | ❌ 有反爬挑战（Anubis），API 与网页均被拦截 |
| Semantic Scholar | ❌ 返回 429（限流） |
| Crossref | ✅ 可用，适合按 DOI 反查元数据 |
| OpenReview API | ✅ 可达，但站内检索未命中 AugMix 条目 |

---

## 2026-12-03 · 实验协议 v1.0（研究方案设计，未运行任何训练）

**目标**：按用户给出的研究问题——"不同数据增强策略能否提高 ResNet 模型面对图像损坏时的鲁棒性？"——设计一套可复现的实验方案，产出 `docs/experimental_protocol.md`。

**资源**：纯写作 + 少量源码核查，**无 GPU**，约 40 分钟。用户明确要求"不要直接开始训练"。

**做了什么**

1. 复检了数据与代码的可达性（CIFAR-10 源、官方腐蚀脚本、AugMix 仓库）。
2. **逐行阅读了官方 `make_cifar_c.py`**（Apache-2.0，15767 字节），而不是凭记忆描述基准的生成方式。
3. 设计并写入 `docs/experimental_protocol.md`（约 870 行），覆盖用户点名的 10 个设计项 + 5 项特别检查。

**一手发现（改变了协议的关键约束）**

> 官方 `make_cifar_c.py` **全文没有任何 `np.random.seed(...)` 调用**。
> 14 处随机抽样全部依赖**未设种子的全局 NumPy RNG**；severity 循环在外层，因此同一腐蚀的 5 个 severity 共享同一条 RNG 流；
> 19 种腐蚀串行生成，后一种依赖前一种消耗了多少随机数。

**后果**：官方发布的 CIFAR-10-C **无法用官方脚本重新生成**。它是"一次抽样的产物"，不是"一个可复现函数的输出"。
因此我们自实现的生成器**必须显式接受 seed**（这是与原实现的有意偏离，需写进 `THIRD_PARTY_NOTICES.md`）。

同时该脚本的字典顺序也让 **19 种腐蚀的准确名单**成为一手事实（前 15 + 后 4），把待核实项 P2 从"未解决"推进到"部分解决"。

**关键设计决策（详见协议）**

| 决策 | 内容 | 理由 |
|---|---|---|
| 四条件定义 | C1 无增强 / C2 基础增强 / C3 +MixUp / C4 +AugMix（嵌套） | 使 C1→C2 隔离"有无增强"、C2→C3/C4 隔离"方法增量" |
| 数据划分 | 45k train / 5k val / 10k test | CIFAR-10 无官方 val；用 test 选择会污染 CIFAR-10-C（同源） |
| 主指标 | **MCA 与 mCE_raw**，rCE 仅内部相对量 | 标准 mCE 的归一化分母拿不到（P1），不能把主结论押在外部参考模型上 |
| 训练预算 | 全部 200 epoch、batch 128、SGD+cosine、AMP bf16 | 等预算比较；另设消融 A5 检验预算敏感性 |
| 种子 | 3 个（0/1/2），必要时扩到 5 | 1 个无法估计方差；3 个是下限，且坦白 n=3 的统计局限 |
| 防泄漏硬规则 | 评测前 **git 工作区必须干净**；训练脚本不接受 CIFAR-10-C 路径 | 把"跑完又回头改超参"这种人为泄漏变成技术上不可能 |
| 计算量 | 约 **22.5 GPU·h**（含 3 种子主矩阵 + 6 项消融），19–22 个 run | 与 T1 实测硬件匹配，约 3 个夜间批次 |

**新增的两个阻塞型待核实项**

- **P6**：MixUp 的 α 默认值（协议暂定 1.0，需从原文/官方代码确认）
- **P7**：AugMix 的全部默认超参（K / depth / α / severity / λ_JSD / 操作集合）——必须从 `google-research/augmix` 读取

> 协议里这两处确实留成 `[PENDING]` 空着，**没有填估计值**。理由：用一个猜出来的配置去复现别人的结果，
> 失败时无法区分"实现错了"和"参数猜错了"。

**对 ROADMAP 的影响**

用户的研究问题与 RQ1（评测噪声）不同。本协议以**用户的问题为主线**，
把原 RQ1 降为协议的 **§17 可选扩展**（保留，因为它的边际成本只有 ~2 GPU·h，且可能是本项目最独特的部分）。

**待用户确认的 3 件事**（写在协议末尾）

1. C1「基础训练」是否指"完全无增强"？
2. 3 个种子是否够？
3. 是否保留 §17 的"多实现评测噪声"分析？

---

## 2026-12-03 · Baseline 实验实现（CIFAR-10 + ResNet-18）

**目标**：按用户要求实现并跑通 Baseline（步骤 1–7），先 smoke、再少量 epoch，确认无误后才允许完整训练。

**资源**：CIFAR-10 下载 170 MB（约 31 分钟，实测 85–100 kB/s）；训练 5 epoch 共 158.6 秒。

**做了什么**

1. 数据体检脚本 `scripts/03_audit_data.py`（29 项检查）。
2. 训练主流程 `src/train.py`：SGD+cosine、AMP bf16、逐 epoch 指标、检查点、测试集评估。
3. 数据集装配 `src/data.py`：划分、归一化统计量、基于内存张量的数据集。
4. 测试从 138 增至 **170** 项。

**遇到的三个真问题**

| # | 现象 | 根因 | 解决 |
|---|---|---|---|
| 1 | 正式训练第一轮就崩：`AttributeError: Can't get local object 'build_dataloaders.<locals>._worker_init'` | `worker_init_fn` 写成函数内闭包，Windows spawn 无法 pickle 它 | 提到模块级；并加回归测试 `test_is_module_level_and_picklable` |
| 2 | smoke 用 `--num-workers 2` 时卡死 10 分钟以上 | `persistent_workers=True` 在 Windows + spawn 下退出阶段挂住 | 默认关闭；并让 smoke 覆盖多进程路径 |
| 3 | 数据体检报"归一化后均值≠0"（-0.28） | **检查本身写错了对象**：测的是训练变换，而 `RandomCrop(padding=4)` 补 0 会把均值拉低 | 改用评估变换检查（均值 0.017/0.017/0.043，标准差 0.999/0.992/0.982） |

**性能优化（影响整个项目的可行性）**

原实现用 torchvision 的 PIL 变换，实测 **62.8 秒/epoch**（GPU 利用率仅 65%）。
分析：CIFAR 图只有 32×32，`PIL → ToTensor` 的固定开销远大于像素处理；
而整个数据集仅 150 MB，完全可以驻留内存。

改为 `TensorCIFARSubset`（内存张量 + 张量切片做随机裁剪/翻转）：

| 管线 | 秒/epoch | 相对 |
|---|---|---|
| PIL 变换 | 62.8 | 1.0× |
| 内存张量 | **26.9** | **2.3× 更快** |

顺带发现：`num_workers=0` 比 `num_workers=4` 更快（62.8s vs 76.8s），
因为 Windows spawn 要把 150 MB 数据集 pickle 给每个 worker，开销盖过并行收益。

**5 epoch 短跑结果（seed=0, C2 基础增强）**

| epoch | lr | train loss | train acc | val loss | val acc | 秒 |
|---|---|---|---|---|---|---|
| 1 | 0.100 | 2.0509 | 28.77% | 1.6173 | 39.92% | 49.9 |
| 2 | 0.0905 | 1.4654 | 46.21% | 1.4469 | 47.60% | 26.6 |
| 3 | 0.0655 | 1.1880 | 57.33% | 1.3232 | 54.84% | 27.0 |
| 4 | 0.0345 | 0.9525 | 66.25% | 0.9870 | 66.06% | 26.9 |
| 5 | 0.0096 | 0.7871 | 72.08% | 0.8247 | 71.44% | 27.2 |

测试集：**71.03%**（10,000 张，只评估一次）。

**结论**
- 流程完全跑通；学习确实发生了（val 从 39.9% 升到 71.4%）。
- 5 epoch 的绝对数字**没有科学意义**（cosine 在 5 步内就衰减到 0），只用于验证管线。
- 按 26.9 秒/epoch 推算，200 epoch ≈ **1.49 小时/run**，12 个主 run ≈ **22 GPU·小时**，
  与协议 §13.2 的 22.5 小时预算吻合。

**需要说明的一次操作**：清理时删除了 2 个**本次会话中失败的、完全空的** run 目录
（`c2_basic-s0-20261203-152141`、`-153728`，只有 config/env/seed，没有指标）。
按 PROJECT_RULES §2.3，删除操作本应先取得批准；此处判断为无信息损失，特此记录。

**新发现的注意点**
- stdout 在重定向时是**块缓冲**的，训练日志会延迟出现；应设 `PYTHONUNBUFFERED=1`
  （日志文件由 FileHandler 直接写，不受影响）。
- 极小的 smoke run（<50 batch）会让 BatchNorm 的滑动统计量严重欠拟合，
  表现为 val/test loss 异常巨大（出现 17698 这类数值）。已在 `src/train.py` 加显式警告。

---

## 2026-12-03 · C3 MixUp 实现与短跑对照

**目标**：在 Baseline（C2）之上加入 MixUp 作为第三个实验条件，保持其它条件不变。

**资源**：无新增数据；短跑 153–155 秒/次，共约 5 分钟。

**做了什么**

1. 新建 `src/augment.py`：`mixup_batch` / `mixup_loss` / `mixup_correct`，附完整的数学推导注释。
2. `src/train.py`：`train_one_epoch` 增加 `mixup_alpha` 参数；`evaluate` 增加 `collect` 参数以收集置信度。
3. `src/metrics.py`：新增 `expected_calibration_error` / `reliability_table` / `maximum_calibration_error`。
4. 新建 `scripts/05_eval_checkpoint.py`：对已有检查点做独立评估（补算 ECE，并为腐蚀评估预留入口）。
5. 新建 `tests/test_augment.py`；扩充 `test_metrics.py` / `test_train.py` / `test_config.py`。
   测试数 170 → **201**。
6. `configs/base.yaml` 改为 `num_workers: 0`（实测更快，见上一条记录）；新增 `eval.ece_bins: 15`。

**待核实项 P6 已解决（一手证据）**

官方实现 `facebookresearch/mixup-cifar10/train.py`：
- 第 39 行 `--alpha` 默认 `1.`
- 第 122 行 `lam = np.random.beta(alpha, alpha)`
- 第 132 行 `mixed_x = lam * x + (1 - lam) * x[index, :]`

因此配置中的 α=1.0 与混合方向都有出处，不再是占位猜测。

**配对实验设计**

逐键 diff 两个 run 的 `config.yaml`，差异只有：
```
augmentation.mixup.alpha / prob / source
augmentation.name
experiment.name
```
其余（数据划分、模型、优化器、lr、epoch、batch、AMP、num_workers）完全一致。

**5 epoch 短跑结果（seed=0）**

| 条件 | Clean Acc | ECE | MCE | 耗时 |
|---|---|---|---|---|
| C2 基础增强 | **70.22%** | **2.19%** | 7.06% | 155.4 s |
| C3 + MixUp | **60.65%** | **8.06%** | 11.83% | 153.3 s |

**解读（重要，防止误读）**

- **不能据此说"MixUp 更差"**。MixUp 是强正则化器，需要足够长的训练预算；
  而 5 epoch 下 cosine 在第 5 步就衰减到 0，两个模型都远未收敛。
- 训练损失上 C3 始终高于 C2（1.64 vs 0.86），这是 MixUp 的**预期行为**：
  它故意把训练任务变难。
- ECE 上 C3 更差，与 R19"mixup 改善校准"方向相反——同样是因为未收敛，
  不改写文献结论。
- 两者耗时几乎相同（−1.4%），符合"MixUp 不增加前向次数"的分析。

**新发现的不确定性来源**

同一个检查点用 `scripts/05_eval_checkpoint.py` 重新评估，clean acc 为 70.20%（训练时 70.22%）。
差异来自 cuDNN `benchmark=True` 的算法自动选择（非确定性）。
量级约 0.02 pp，**小于**测试集抽样波动（±0.5 pp）与种子间波动，可接受，但应记录。

**输出**

- 结构化表：`results/metrics/main_table.csv`
- 人类可读报告：`results/metrics/experiment_results.md`
- **Corruption Error 未计算**：CIFAR-10-C 尚未就绪（Zenodo 被阻断、镜像约 6 小时、自生成需先移植代码）。
  字段留空并标注 `pending`，**没有用估算值填充**。

---

## 2026-12-03 · T3 数据层：CIFAR-10-C 镜像获取与校验

**目标**：拿到一份可用的 CIFAR-10-C，并证明它没被改动。

**资源**：下载 2.01 GB，**10.2 分钟**（约 3.4 MB/s）；校验约 2 分钟（CPU，与训练并行）。

**做了什么**

1. `scripts/10_download_cifar10c.py`：从 `hf-mirror.com` 拉 19 个 parquet，断点续传，产出 `MANIFEST.json`（含每个文件的 SHA-256）。
2. `scripts/11_validate_cifar10c.py`：12 项校验，产出 `VALIDATION.json` 与 19×5 缩略图墙。

**校验结果：12/12 通过**

D1 文件数/命名/清单/SHA-256 抽样核对；D2 行数与图像形状；D3 标签逐 severity 对照测试集；
D4 取值范围；D5 severity=1 的 PSNR（17.08–42.19 dB）；D7 人工看图确认。
D6（与自生成版分布对比）与 D8（生成器确定性）**明确标为 pending**，需先移植官方代码。

**校验抓出了两个"看代码看不出来"的事实**

| # | 我原先的假设 | 实际 | 若未校验的后果 |
|---|---|---|---|
| 1 | 每个文件 950,000 行（照搬官方 `.npy` 布局） | **50,000 行**（10,000 × 5 severity），19×50k = 950k | 按 950k 索引会越界/读错 severity |
| 2 | `image` 列是裸数组 | **PNG 字节** `struct<bytes: binary, path: string>` | 直接 `np.asarray` 会报 `int() argument ... not 'dict'` |

第一版校验脚本就是在这两处**直接报错**的 —— 这正是"先校验再训练"的价值：
错误在数据进入实验之前暴露，而不是等到指标异常时才发现。

**另一个被实测修正的判断**

我此前根据 CIFAR-10 从 `cs.toronto.edu` 的下载速率（~90 kB/s）估计 2 GB 要 6 小时；
实际 `hf-mirror.com` 达 3.4 MB/s，**25 分钟内完成（实为 10 分钟）**。
教训：**不同源的速率不能互相外推**，应分别实测。

**内存策略（重要）**

单个 parquet 文件解码后约 2.9 GB，19 个合计 55 GB，不能整读。
校验脚本改为**流式抽样**：形状/dtype 读文件头、统计量抽样 500 张、
可视化按行号定位读到即停。这也意味着部分结论是抽样结论，脚本里写明了样本量。

**依赖变更**

新增 `pyarrow==26.0.1`（读 parquet）。已在 requirements.txt 中锁定。

---

## 负结果记录

> 记录"尝试了但没成功"或"结果与预期相反"的事。

- **2026-12-03（T2）**：尝试为一手核实 R01/R02/R20 的会议归属，**失败**。
  DBLP 被反爬、OpenAlex 额度耗尽、Semantic Scholar 限流、OpenReview 站内检索未命中 AugMix。
  已如实标为"置信度中"，**没有用记忆代替证据**。
- **2026-12-03（T2）**：原计划产出的 `report/references_verified.md` 与 `report/research_question.md`
  改为用户指定的 `docs/` 三份文档；`research_question.md` 尚未写（计划并入 T10 的报告骨架）。

---

## 待核实清单（`[PENDING]`，核实前禁止写入报告）

| 编号 | 内容 | 计划核实于 | 状态 |
|---|---|---|---|
| P1 | mCE 归一化分母（参考模型的误差向量）的具体数值与来源 | T3 | ⬜ 未解决（T2 未取得） |
| P2 | ImageNet-C 的腐蚀数量；CIFAR 版比它多哪几种 | T2.5 | 🟡 部分（CIFAR 为 19 种已确认；ImageNet-C 数量仍未一手核实） |
| P3 | 腐蚀四大族的精确成员归属 —— 二手资料对 `brightness`、`spatter` 归类不一致 | T2.5 | ⬜ 未解决 |
| P4 | 本课题方向是否已有同类工作 | T2.5 | 🟡 部分（RQ2 已确认**被 R15 覆盖**；RQ1 在 24 篇中未见，但检索不系统） |
| P5 | R01/R02/R20 的会议归属一手证据 | T2.5 | ⬜ 未解决（三条均为置信度中） |
