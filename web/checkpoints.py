"""扫描和读取 nanoGPT 检查点元数据。"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "web",
    "assets",
    ".trash",
}


def _sanitize(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize(item) for item in value]
    return str(value)


def iter_checkpoint_paths(root: Path):
    """扫描 data/out，并兼容根目录下旧的 out-* 输出目录。"""
    root = Path(root)
    scan_roots: list[Path] = []
    data_out = root / "data" / "out"
    if data_out.is_dir():
        scan_roots.append(data_out)
    try:
        scan_roots.extend(
            sorted(
                path
                for path in root.iterdir()
                if path.is_dir() and path.name.startswith("out")
            )
        )
    except OSError:
        pass

    seen: set[Path] = set()
    for scan_root in scan_roots:
        for dirpath, dirnames, filenames in os.walk(scan_root):
            current = Path(dirpath)
            dirnames[:] = [
                name
                for name in dirnames
                if name not in SKIP_DIRS and not name.startswith(".") and name != ".tmp"
            ]
            if "ckpt.pt" in filenames:
                path = current / "ckpt.pt"
                if path not in seen:
                    seen.add(path)
                    yield path


class CheckpointStore:
    def __init__(self, root: Path, runs_dir: Path):
        self.root = Path(root).resolve()
        self.runs_dir = Path(runs_dir).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.runs_dir / "checkpoint-cache.json"
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            items = data.get("items") if isinstance(data, dict) else None
            if isinstance(items, dict):
                self._cache = items
        except Exception:
            self._cache = {}

    def _save_cache(self) -> None:
        try:
            tmp = self.cache_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps({"version": 1, "items": self._cache}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, self.cache_path)
        except Exception:
            pass

    def _load_meta(self, rel_id: str, path: Path, stat: os.stat_result) -> dict[str, Any]:
        cache_key = rel_id
        cached = self._cache.get(cache_key)
        if (
            cached
            and cached.get("mtime_ns") == stat.st_mtime_ns
            and cached.get("size") == stat.st_size
        ):
            return cached

        meta: dict[str, Any] | None = None
        error: str | None = None
        try:
            import torch  # 延迟导入，避免服务启动时加载 torch

            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            config = checkpoint.get("config") or {}
            model_args = checkpoint.get("model_args") or {}
            dataset = config.get("dataset") or ""
            best = checkpoint.get("best_val_loss")
            if hasattr(best, "item"):
                best = best.item()
            meta_path = self.root / "data" / "in" / str(dataset) / "meta.pkl" if dataset else None
            meta = {
                "iter": int(checkpoint.get("iter_num") or 0),
                "best_val_loss": _safe_float(best),
                "model_args": _sanitize(model_args),
                "config": _sanitize(config),
                "dataset": str(dataset),
                "tokenizer": "char" if meta_path and meta_path.is_file() else "gpt2",
                "meta_available": bool(meta_path and meta_path.is_file()),
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        entry = {
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "meta": meta,
            "error": error,
        }
        self._cache[cache_key] = entry
        return entry

    def scan(self, active_out_dirs: list[str] | None = None) -> list[dict[str, Any]]:
        active = set()
        for value in active_out_dirs or []:
            try:
                active.add((self.root / value).resolve())
            except Exception:
                active.add(self.root / value)

        with self._lock:
            items = []
            changed = False
            for path in iter_checkpoint_paths(self.root):
                try:
                    stat = path.stat()
                    rel_dir = path.parent.relative_to(self.root).as_posix()
                except Exception:
                    continue
                before = self._cache.get(rel_dir)
                entry = self._load_meta(rel_dir, path, stat)
                if entry is not before:
                    changed = True
                try:
                    resolved_dir = path.parent.resolve()
                except Exception:
                    resolved_dir = path.parent
                items.append({
                    "id": rel_dir,
                    "dir": rel_dir,
                    "path": str(path),
                    "size": stat.st_size,
                    "mtime": stat.st_mtime,
                    "active": resolved_dir in active,
                    "meta": entry.get("meta"),
                    "meta_error": entry.get("error"),
                })
            if changed:
                self._save_cache()
            items.sort(key=lambda item: item["mtime"], reverse=True)
            return items

    def resolve(self, checkpoint_id: str) -> Path:
        raw = str(checkpoint_id or "").strip()
        if not raw:
            raise ValueError("检查点不能为空")
        path = Path(raw)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("检查点路径不合法")
        resolved = (self.root / path).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("检查点必须位于项目目录内") from exc
        ckpt = resolved / "ckpt.pt"
        if not ckpt.is_file():
            raise ValueError(f"检查点不存在: {raw}/ckpt.pt")
        return ckpt

    def delete(self, checkpoint_id: str, active_out_dirs: list[str] | None = None) -> dict[str, Any]:
        ckpt = self.resolve(checkpoint_id)
        resolved_dir = ckpt.parent
        for value in active_out_dirs or []:
            try:
                if (self.root / value).resolve() == resolved_dir:
                    raise ValueError("该检查点正在被训练任务使用，无法删除")
            except ValueError:
                raise
            except Exception:
                continue
        size = 0
        try:
            size = ckpt.stat().st_size
        except Exception:
            pass
        ckpt.unlink()
        rel_dir = resolved_dir.relative_to(self.root).as_posix()
        with self._lock:
            self._cache.pop(rel_dir, None)
            self._save_cache()
        return {"id": rel_dir, "freed_bytes": size}


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return result
