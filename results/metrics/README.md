# 由训练/评测脚本写入，命名建议：

- `main_table.csv`        主结果表（每行一个 run）
- `metrics_<run_id>.json` 单次 run 的结构化指标
- `norm_stats.json`       训练集通道均值/标准差
- `env_probe.json`        环境指纹（由 scripts/01_probe_env.py 生成）

约定：
* JSON 供脚本聚合，CSV 供人看与画图；
* 每个数字都必须能追溯到 `runs/<run_id>/`；
* 不要手工编辑这些文件，重跑脚本生成。
