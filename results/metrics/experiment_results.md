# 实验结果：Baseline（C2）vs MixUp（C3）

> 生成日期：2026-12-03
> 状态：**短跑（5 epoch）阶段结果 —— 不是最终实验结论**
> 结构化数据：[main_table.csv](main_table.csv) · 协议：[docs/experimental_protocol.md](../../docs/experimental_protocol.md)

---

## 0. 一句话结论（避免误读）

> 在 **5 个 epoch** 的预算下，MixUp（C3）的干净准确率 **低于** Baseline（C2）
> （60.65% vs 70.22%），ECE 也更差（8.06% vs 2.19%）。
>
> **这不是"MixUp 无效"的证据。** MixUp 是强正则化器，它的收益需要足够长的训练预算才能体现；
> 而本次 5 epoch 的学习率调度（cosine, T_max=5）在第 5 步就衰减到 0，模型远未收敛。
> 结论必须等到 200 epoch 的完整实验才能得出。

---

## 1. 实验配置

### 1.1 两个 run 的配置对照（由 `config.yaml` 逐键 diff 得到）

| 配置项 | C2 基础增强 | C3 + MixUp | 是否相同 |
|---|---|---|---|
| 数据集 | CIFAR-10，45,000 / 5,000 / 10,000 | 同左 | ✅ |
| 数据划分种子 | 0（固定，与实验种子解耦） | 同左 | ✅ |
| 模型 | ResNet-18 (CIFAR 变体)，11,173,962 参数 | 同左 | ✅ |
| 优化器 | SGD(momentum 0.9, Nesterov) | 同左 | ✅ |
| 学习率 / 调度 | 0.1，cosine → 0 | 同左 | ✅ |
| Weight decay | 5e-4（BN 的 γ/β 与 bias 除外） | 同左 | ✅ |
| Batch size | 128 | 同左 | ✅ |
| Epochs | 5（短跑） | 同左 | ✅ |
| 混合精度 | bfloat16 | 同左 | ✅ |
| num_workers | 0 | 同左 | ✅ |
| **图像层面增强** | RandomCrop(32, pad=4) + HFlip | 同左 | ✅ |
| **批次层面混合** | 无 | **MixUp, α=1.0** | ❌ **唯一差异** |
| 配置指纹 | `ac9221cc3e3a` | `14a10fd478c7` | — |

> 逐键 diff 结果（仅列出不同项）：
> ```
> augmentation.mixup.alpha : C2=None   C3=1.0
> augmentation.mixup.prob  : C2=None   C3=1.0
> augmentation.mixup.source: C2=None   C3=facebookresearch/mixup-cifar10/train.py:39 (--alpha default=1.)
> augmentation.name        : C2=c2_basic  C3=c3_mixup
> experiment.name          : C2=c2_basic  C3=c3_mixup
> ```
> 也就是说，除"批次是否混合"外，两个实验的训练条件完全相同。

### 1.2 MixUp 超参的来源（不是凭记忆）

`α = 1.0` 取自官方参考实现 `facebookresearch/mixup-cifar10/train.py`：
- 第 39 行：`parser.add_argument('--alpha', default=1., type=float, ...)`
- 第 122 行：`lam = np.random.beta(alpha, alpha)`
- 第 132 行：`mixed_x = lam * x + (1 - lam) * x[index, :]`

---

## 2. 随机种子

| 项目 | 值 |
|---|---|
| 实验种子（模型初始化、数据顺序、MixUp 的 λ 与置换） | **0** |
| 数据划分种子（固定，与实验种子解耦） | 0 |
| 说明 | 每个 run 只有 1 个种子；**正式实验需要 3 个种子**（协议 §11.1），当前结果不含种子间方差 |

---

## 3. 训练时间

| 条件 | 总耗时 | 稳定后 s/epoch | GPU·小时 | 备注 |
|---|---|---|---|---|
| C2 基础增强 | **155.4 s** | 25.8–27.3 s | 0.0432 | 第 1 个 epoch 48.5 s 含 CUDA 预热 |
| C3 + MixUp | **153.3 s** | 25.0–26.3 s | 0.0426 | 混合在 batch 内完成，**不增加前向次数** |

> 与预期一致：MixUp 只改变输入与标签，不增加计算量，因此两者耗时基本相同（差异 < 2%，属波动）。

---

## 4. 主要结果

| 指标 | C2 基础增强 | C3 + MixUp | 差值（C3 − C2） |
|---|---|---|---|
| **Clean Accuracy** | **70.22%** | **60.65%** | **−9.57 pp** |
| Clean loss | 0.8269 | 1.1472 | +0.3203 |
| **ECE**（15 bins） | **2.19%** | **8.06%** | **+5.87 pp** |
| MCE（最差分箱） | 7.06% | 11.83% | +4.77 pp |
| Best val accuracy | 70.40%（epoch 5） | 59.52%（epoch 5） | −10.88 pp |

### 4.1 逐 epoch 曲线

| epoch | C2 val acc | C3 val acc | C2 train loss | C3 train loss |
|---|---|---|---|---|
| 1 | 34.70% | 34.70% | 2.2449 | 2.2908 |
| 2 | 44.96% | 41.14% | 1.5971 | 1.9393 |
| 3 | 52.84% | 48.44% | 1.3250 | 1.8302 |
| 4 | 65.36% | 54.04% | 1.0596 | 1.7288 |
| 5 | 70.40% | 59.52% | 0.8590 | 1.6358 |

第 1 个 epoch 两者 val 准确率恰好相同（34.70%）是巧合；从第 2 个 epoch 起 MixUp 的曲线明显更低，
且**训练损失更高**——这正是 MixUp 的预期表现：它在训练集上"故意让任务变难"。

### 4.2 关于 ECE 的读数

MixUp 的 ECE 更差（8.06% vs 2.19%），与 R19（Thulasidasan et al., NeurIPS 2019）"mixup 改善校准"的结论方向相反。
**但这不构成反驳**：R19 训练到收敛，而这里只有 5 个 epoch。一个尚未收敛的模型，
其置信度分布本身就是畸形的（倾向于过度自信），ECA 自然很差。

### 4.3 Corruption Error

> **未计算，值为空。** 这不是遗漏，而是数据尚未就绪。

| 项目 | 状态 |
|---|---|
| CIFAR-10-C 官方包 | ❌ 本机 `zenodo.org` 解析为 `0.0.0.0`（DNS 阻断） |
| `hf-mirror.com` 第三方镜像 | 实测存在（19 个 parquet，2.01 GB），但本机下行约 90 kB/s ⇒ 约 6 小时；且需先做 8 项校验（协议 §2.2.4 D1–D8） |
| 用官方 Apache-2.0 代码自行生成 | 需要先把 Python 2 风格代码移植到 Python 3（T3 任务） |

**不会用估算值或代理指标填充该字段。** 一旦 T3 完成数据层，所有模型将用同一段代码
（`scripts/05_eval_checkpoint.py` 的腐蚀分支）统一评估，届时回填。

---

## 5. 可复现性信息

| 项目 | C2 基础增强 | C3 + MixUp |
|---|---|---|
| run_id | `c2_basic-s0-20261203-160831` | `c3_mixup-s0-20261203-160541` |
| 配置文件 | `configs/c2_basic.yaml` | `configs/c3_mixup.yaml` |
| 配置指纹 | `ac9221cc3e3a` | `14a10fd478c7` |
| **日志文件** | `runs/c2_basic-s0-20261203-160831/train.log` | `runs/c3_mixup-s0-20261203-160541/train.log` |
| 逐 epoch 指标 | `runs/.../epoch_metrics.csv` | `runs/.../epoch_metrics.csv` |
| 结构化指标 | `runs/.../metrics.json` | `runs/.../metrics.json` |
| 环境快照 | `runs/.../env.txt` | 同左 |
| 检查点 | `runs/.../ckpt_best.pth` | 同左 |
| 复现命令 | `python -m src.train --config configs/c2_basic.yaml --max-epochs 5` | `... --config configs/c3_mixup.yaml --max-epochs 5` |

> `runs/` 已被 `.gitignore` 排除（体积大），因此上述路径指向**本地**产物；
> 仓库里只保留聚合后的 [main_table.csv](main_table.csv)。

---

## 6. 已知的不确定性（必须一并读）

| 来源 | 量级 | 说明 |
|---|---|---|
| **只有 1 个种子** | 未知 | 无法估计种子间方差。协议要求 3 个种子，当前结果**不足以支撑任何"谁更好"的判断** |
| **只有 5 个 epoch** | 很大 | 两种方法都远未收敛；结论对训练预算高度敏感 |
| GPU 评估的非确定性 | ≈0.02 pp | 同一检查点用 `scripts/05_eval_checkpoint.py` 重评得到 70.20%（训练时 70.22%），差异来自 cuDNN `benchmark=True` 的算法自动选择 |
| 测试集抽样 | ≈±0.5 pp | N=10,000 的二项抽样波动 |

---

## 7. 下一步

1. **不据此下结论**。当前数据只说明"管线正确、MixUp 已生效、两者耗时相当"。
2. 完整实验（200 epoch × 3 种子）才是判定依据；预算约 22 GPU·小时。
3. Corruption Error 依赖 T3（CIFAR-10-C 获取与校验）。

---

## 修订记录

| 日期 | 变更 |
|---|---|
| 2026-12-03 | 初版：C2 / C3 的 5-epoch 短跑结果；Corruption Error 挂起并说明原因 |
