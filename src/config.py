"""src/config.py —— 配置加载、继承合并与指纹

为什么需要这个模块
------------------
实验的可复现性很大程度上取决于"这一次跑的超参到底是什么"。
如果超参散落在代码里、命令行参数里、以及某个被注释掉的默认值里，
半年后没有人能说清楚那次跑的是什么。

所以本项目的配置遵循三条规则：

1. **单一来源**：所有超参只写在 `configs/*.yaml`，代码里不设隐式默认值。
   （唯一的例外是会写进 config 的、由程序推导的值，例如数据路径。）
2. **继承而非复制**：`base.yaml` 存放四个条件共享的部分；
   每个条件文件用 `extends: base.yaml` 只写差异。
   这样改一个共享超参不会漏掉某个条件——这正是"公平比较"的技术保障。
3. **可指纹化**：整份配置能被规范化成字符串并哈希。
   实验协议要求"评测前冻结配置"，指纹就是冻结的证据。

YAML 文件结构（示例）
---------------------
``configs/c4_augmix.yaml``::

    extends: base.yaml
    experiment:
      name: c4_augmix
    augmentation:
      name: augmix
      augmix:
        k: <从官方仓库读取>

用法
----
>>> cfg = load_config("configs/c4_augmix.yaml")
>>> cfg["train"]["epochs"]
200
>>> config_fingerprint(cfg)
'3f9a1c2b7d40'
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

# 这六个顶层键是实验协议的骨架。缺任何一个都说明配置文件不完整，
# 与其在训练到一半时 KeyError，不如在加载时立刻报错。
REQUIRED_TOP_LEVEL: tuple[str, ...] = (
    "experiment",
    "data",
    "model",
    "train",
    "augmentation",
    "eval",
)

# 允许出现在配置里、但**不会被合并**的元键
META_KEYS: tuple[str, ...] = ("extends",)


class ConfigError(ValueError):
    """配置文件不合法时抛出。"""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并两个字典，`override` 优先。

    与 `dict.update` 的区别：嵌套字典会被**逐键**合并，而不是整块替换。
    例如 base 里有 `train: {epochs: 200, lr: 0.1}`，override 只写
    `train: {lr: 0.05}`，结果是 `train: {epochs: 200, lr: 0.05}`。
    这样条件配置只需要写"与基线不同的部分"。

    参数
    ----
    base : 被合并的字典（不会被修改）
    override : 覆盖用的字典（不会被修改）

    返回
    ----
    新的字典。输入对象保持不变——避免调用方拿到被悄悄改过的配置。
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是映射（mapping）: {path}")
    return data


def load_config(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """读取 YAML 配置，并递归解析 `extends` 继承链。

    参数
    ----
    path : 配置文件路径。相对路径按**当前工作目录**解析。
    _seen : 内部使用，记录已经展开过的文件，用于检测循环继承。

    返回
    ----
    合并后的配置字典（不含 `extends` 键）。

    抛出
    ----
    ConfigError
        文件不存在、YAML 格式错误、出现循环继承、或缺少必需的顶层键。
    """
    path = Path(path).resolve()
    if path in _seen:
        chain = " -> ".join(str(p.name) for p in (*_seen, path))
        raise ConfigError(f"检测到循环继承: {chain}")

    raw = _read_yaml(path)

    parent_name = raw.get("extends")
    if parent_name:
        # 继承路径相对**当前文件所在目录**解析，便于任意工作目录下调用
        parent_path = (path.parent / str(parent_name)).resolve()
        parent_cfg = load_config(parent_path, (*_seen, path))
        own = {k: v for k, v in raw.items() if k not in META_KEYS}
        cfg = deep_merge(parent_cfg, own)
    else:
        cfg = {k: v for k, v in raw.items() if k not in META_KEYS}

    missing = [key for key in REQUIRED_TOP_LEVEL if key not in cfg]
    if missing:
        raise ConfigError(
            f"配置 {path.name} 缺少必需的顶层键: {', '.join(missing)}"
        )
    return cfg


def resolve_paths(cfg: dict[str, Any], repo_root: str | Path) -> dict[str, Any]:
    """把配置中的相对路径改写为绝对路径（不修改输入）。

    为什么单独一步而不是在加载时做：
        配置需要能被哈希与比较（用于"配置冻结"），
        而绝对路径会把机器相关的信息混进指纹里。
        所以先哈希、后解析路径。
    """
    root = Path(repo_root).resolve()
    out = copy.deepcopy(cfg)

    data_cfg = out.get("data", {})
    if "root" in data_cfg:
        data_cfg["root"] = str((root / data_cfg["root"]).resolve())

    exp_cfg = out.get("experiment", {})
    if "output_dir" in exp_cfg:
        exp_cfg["output_dir"] = str((root / exp_cfg["output_dir"]).resolve())

    eval_cfg = out.get("eval", {})
    for key in ("corruption_dir", "metrics_dir", "figures_dir"):
        if key in eval_cfg:
            eval_cfg[key] = str((root / eval_cfg[key]).resolve())

    return out


def config_fingerprint(cfg: dict[str, Any], length: int = 12) -> str:
    """计算配置的稳定指纹（SHA-256 前缀）。

    用于：
        * 在 `runs/<run_id>/config.yaml` 里互相核对；
        * 事后证明"评测时使用的配置与训练时一致"；
        * 报告里引用"这是配置指纹 abc123 的结果"。

    规范化方式：按键排序的 JSON，`ensure_ascii=False`（中文说明文字不会导致指纹抖动）。
    """
    canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    """把配置写成 YAML（用于归档到 run 目录）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)


def describe(cfg: dict[str, Any]) -> str:
    """生成一段人类可读的配置摘要，用于训练开始前打印到日志。"""
    exp = cfg.get("experiment", {})
    train = cfg.get("train", {})
    aug = cfg.get("augmentation", {})
    lines = [
        f"experiment   : {exp.get('name')}",
        f"seed         : {exp.get('seed')}",
        f"condition    : {aug.get('name')}",
        f"epochs/batch : {train.get('epochs')} / {train.get('batch_size')}",
        f"optimizer    : {train.get('optimizer')} lr={train.get('lr')} "
        f"wd={train.get('weight_decay')} sched={train.get('schedule')}",
        f"amp          : {train.get('amp')} ({train.get('amp_dtype')})",
        f"fingerprint  : {config_fingerprint(cfg)}",
    ]
    return "\n".join(lines)
