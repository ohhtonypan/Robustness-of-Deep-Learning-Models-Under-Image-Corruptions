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

**新增待办（需要用户批准才能做）**
- [ ] `_env_probe.py`（T0 的临时诊断脚本，位于仓库根目录）建议移到 `scripts/diagnostics/` 或删除。属"移动/删除"操作，等待批准。
- [ ] git 全局 `user.name` 未设置；`user.email` 已设置（**具体地址不记录在此文件，避免公开后泄露个人信息**）。
      首次提交前需你确认用什么名字：`git config user.name "你的名字"`。我不会替你编造身份。
- [ ] 是否配置 GitHub 远程仓库 / 何时推送 —— 按规则 10，必须你明确批准，且不在 T1 范围。

---

## 负结果记录

> 记录"尝试了但没成功"或"结果与预期相反"的事。截至 T1 尚无。

（暂无）

---

## 待核实清单（`[PENDING]`，核实前禁止写入报告）

| 编号 | 内容 | 计划核实于 |
|---|---|---|
| P1 | mCE 归一化分母（参考模型的误差向量）的具体数值与来源 | T2 |
| P2 | ImageNet-C 的腐蚀数量；CIFAR 版比它多哪几种 | T2 |
| P3 | 腐蚀四大族（噪声/模糊/天气/数字）的精确成员归属 —— 二手资料对 `brightness`、`spatter` 归类不一致 | T2 |
| P4 | 本课题方向（基准测量噪声 / 鲁棒性低维结构）是否已有同类工作 | T2 |
