"""数据集准备状态。"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_IN = PROJECT_ROOT / "data" / "in"

DATASETS: dict[str, dict[str, Any]] = {
    "shakespeare_char": {
        "title": "Tiny Shakespeare · 字符级",
        "description": "约 1MB 的莎士比亚文本，按字符建模。适合在 MacBook 上快速训练和调试。",
        "download": "约 1MB",
        "required_free": 0,
    },
    "shakespeare": {
        "title": "Tiny Shakespeare · BPE",
        "description": "同一份莎士比亚文本，使用 GPT-2 BPE 分词。适合微调 GPT-2。",
        "download": "约 1MB",
        "required_free": 0,
    },
    "openwebtext": {
        "title": "OpenWebText",
        "description": "GPT-2 预训练使用的网页文本数据集。下载和分词非常耗时，需要大量磁盘空间。",
        "download": "约 54GB 缓存 + 约 17GB 输出",
        "required_free": 65 * 1024**3,
    },
}

OUTPUT_FILES = ("input.txt", "train.bin", "val.bin", "meta.pkl")


def scan_datasets() -> dict[str, Any]:
    free = shutil.disk_usage(PROJECT_ROOT).free
    total = shutil.disk_usage(PROJECT_ROOT).total
    result = []
    for name, info in DATASETS.items():
        data_dir = DATA_IN / name
        files = []
        sizes: dict[str, int] = {}
        for filename in OUTPUT_FILES:
            path = data_dir / filename
            exists = path.is_file()
            size = path.stat().st_size if exists else 0
            sizes[filename] = size
            files.append({"name": filename, "exists": exists, "size": size})
        train_size = sizes.get("train.bin", 0)
        val_size = sizes.get("val.bin", 0)
        ready = train_size > 0 and val_size > 0
        blocked = bool(info["required_free"]) and free < info["required_free"]
        result.append({
            "name": name,
            "title": info["title"],
            "description": info["description"],
            "download": info["download"],
            "path": f"data/in/{name}",
            "ready": ready,
            "files": files,
            "tokens": {
                "train": train_size // 2 if train_size else 0,
                "val": val_size // 2 if val_size else 0,
            },
            "meta_available": (data_dir / "meta.pkl").is_file(),
            "script_exists": (data_dir / "prepare.py").is_file(),
            "required_free": info["required_free"],
            "blocked": blocked,
            "block_reason": (
                f"需要约 {info['required_free'] / 1024**3:.0f}GB 可用空间，"
                f"当前剩余 {free / 1024**3:.1f}GB"
                if blocked
                else None
            ),
        })
    return {
        "datasets": result,
        "disk": {"free": free, "total": total},
    }
