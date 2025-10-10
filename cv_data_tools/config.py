# coding: utf-8
"""
config.py
全局配置模块：支持 JSON 配置文件加载 + 环境变量覆盖 + 默认值。
"""

import os
import json
from pathlib import Path
from datetime import datetime
from venv import logger

# =====================
# 📦 默认配置
# =====================
_DEFAULT_CONFIG = {
    "log": {"dir": str(Path.home() / ".cv_data_tools_logs"), "level": "INFO"},
    "video": {"interval": 10, "prefix": "frame_", "ext": ".jpg"},
    "dataset": {"split_ratio": {"train": 0.8, "val": 0.2, "test": 0.0}},
    "debug": False,
}


# =====================
# 🔍 配置加载函数
# =====================
def load_json_config():
    """尝试从以下路径加载 JSON 配置文件"""
    possible_paths = [
        Path(__file__).parent / "config/config.json",
        Path.cwd() / "config.json",
        Path(__file__).resolve().parents[2] / "config.json",
        Path.home() / ".cv_data_tools/config.json",
    ]
    for path in possible_paths:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                print(f"✅ Loaded config from {path}")
                return data
            except Exception as e:
                print(f"⚠️ Failed to load {path}: {e}")
    print("⚠️ No external config.json found, using defaults.")
    return {}


def merge_config(base, override):
    """递归合并 JSON 配置"""
    for key, value in override.items():
        if isinstance(value, dict) and key in base:
            base[key] = merge_config(base[key], value)
        else:
            base[key] = value
    return base


# =====================
# 🧩 组装配置
# =====================
CONFIG = merge_config(_DEFAULT_CONFIG.copy(), load_json_config())

# 读取日志路径与文件
LOG_DIR = Path(CONFIG["log"]["dir"])
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_LEVEL = os.getenv("CVTOOLS_LOG_LEVEL", CONFIG["log"]["level"]).upper()

LOG_FILE = LOG_DIR / f"cvtools_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

# 其他配置项
VIDEO_DEFAULTS = CONFIG["video"]
DATASET_SPLIT_RATIO = CONFIG["dataset"]["split_ratio"]
DEBUG = CONFIG["debug"]


# =====================
# 🧠 工具函数
# =====================
def show_config():
    """打印当前配置"""
    print("\n📦 [CV-Data-Tools Config]")
    print(json.dumps(CONFIG, indent=4, ensure_ascii=False))
    print(f"LOG_FILE: {LOG_FILE}")
    print(f"DEBUG: {DEBUG}")


if __name__ == "__main__":
    show_config()
