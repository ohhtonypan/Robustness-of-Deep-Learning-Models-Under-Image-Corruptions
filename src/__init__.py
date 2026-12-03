"""src/__init__.py

本项目所有可复用代码的根包。

为什么用 `src/` 作为包名而不是 `icr/` 之类：
    保持与项目目录约定（`src/data.py`、`src/models.py` …）完全一致，
    使文件路径与文档中的描述一一对应，降低初学者的理解成本。

导入方式（在仓库根目录执行，或已 `pip install -e .`）::

    from src.config import load_config
    from src.models import build_resnet18_cifar
    from src.metrics import mean_corruption_accuracy

设计约定：
    * 本包内的模块**不得在导入时产生副作用**（不读文件、不建目录、不联网）。
      这样测试可以安全地 import 任意模块。
    * 所有"入口"逻辑放在 `if __name__ == "__main__":` 或显式的 `main()` 函数里。
"""

__version__ = "0.1.0"
