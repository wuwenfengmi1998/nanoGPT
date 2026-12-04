"""nanoGPT Web 控制台后端。"""
from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import shutil
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from web import configlib, datasets
from web.checkpoints import CheckpointStore
from web.manager import (
    RunConflict,
    RunManager,
    RunValidationError,
)
from web.sampling import SampleConflict, SampleError, SampleManager

VERSION = "1.0.0"
STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = Path(os.environ.get("NANOGPT_RUNS_DIR", str(ROOT / "data" / "out" / "runs"))).resolve()
RUNS_DIR.mkdir(parents=True, exist_ok=True)

manager = RunManager(ROOT, RUNS_DIR)
checkpoint_store = CheckpointStore(ROOT, RUNS_DIR)
sample_manager = SampleManager(ROOT, RUNS_DIR, checkpoint_store, manager)


@asynccontextmanager
async def lifespan(app: FastAPI):
    manager.startup()
    try:
        yield
    finally:
        await sample_manager.shutdown()
        manager.shutdown()


app = FastAPI(title="nanoGPT 控制台", version=VERSION, lifespan=lifespan)


@app.middleware("http")
async def no_stale_assets(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/api/") or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------------------
# 请求模型
# ---------------------------------------------------------------------------
class RunStartRequest(BaseModel):
    name: str | None = None
    config_file: str | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    allow_existing_out_dir: bool = False
    resumed_from: str | None = None


class StopRequest(BaseModel):
    force: bool = False


class ConfigCreateRequest(BaseModel):
    name: str
    content: str


class ConfigUpdateRequest(BaseModel):
    content: str


class ConfigValidateRequest(BaseModel):
    content: str


class PrepareRequest(BaseModel):
    force: bool = False


class CheckpointDeleteRequest(BaseModel):
    id: str
    confirm: str


class SampleRequest(BaseModel):
    checkpoint: str
    prompt: str = ""
    num_samples: int = Field(default=1, ge=1, le=20)
    max_new_tokens: int = Field(default=200, ge=1, le=4000)
    temperature: float = Field(default=0.8, gt=0, le=5)
    top_k: int = Field(default=200, ge=0, le=5000)
    seed: int = 1337
    device: str = "auto"
    dtype: str = "auto"


# ---------------------------------------------------------------------------
# 通用
# ---------------------------------------------------------------------------
def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, RunConflict):
        return HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)})
    if isinstance(exc, RunValidationError):
        return HTTPException(status_code=400, detail={"code": exc.code, "message": str(exc)})
    return HTTPException(status_code=400, detail={"code": "error", "message": str(exc)})


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "version": VERSION, "time": time.time()}


@app.get("/api/system")
async def system_info() -> dict[str, Any]:
    return await asyncio.to_thread(_collect_system_info)


def _collect_system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "version": VERSION,
        "project_root": str(ROOT),
        "runs_dir": str(RUNS_DIR),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "worker": manager.python,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cpu_count": os.cpu_count(),
        "torch": None,
        "memory": None,
        "disk": None,
    }

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        cuda_devices = []
        if cuda_available:
            try:
                cuda_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            except Exception:
                cuda_devices = []
        mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        recommended = "mps" if mps_available else ("cuda" if cuda_available else "cpu")
        info["torch"] = {
            "version": torch.__version__,
            "mps": mps_available,
            "cuda": cuda_available,
            "cuda_devices": cuda_devices,
            "recommended_device": recommended,
        }
    except Exception as exc:
        info["torch"] = {"error": f"{type(exc).__name__}: {exc}", "mps": False, "cuda": False, "recommended_device": "cpu"}

    try:
        import psutil

        mem = psutil.virtual_memory()
        info["memory"] = {"total": mem.total, "available": mem.available, "used": mem.used}
    except Exception:
        pass

    try:
        usage = shutil.disk_usage(ROOT)
        info["disk"] = {"total": usage.total, "used": usage.used, "free": usage.free}
    except Exception:
        pass

    runs = manager.list_runs()
    info["runs"] = {
        "total": len(runs),
        "active": sum(1 for run in runs if run.get("status") in ("running", "stopping")),
    }
    return info


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@app.get("/api/configs")
async def list_configs() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(configlib.full_config_for_ui)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"code": "config_error", "message": str(exc)}) from exc


@app.post("/api/configs/validate")
async def validate_config(req: ConfigValidateRequest) -> dict[str, Any]:
    return configlib.validate_config_content(req.content)


@app.get("/api/configs/{name}")
async def get_config(name: str):
    try:
        return configlib.get_config(name)
    except configlib.ConfigError as exc:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": str(exc)}) from exc


@app.post("/api/configs")
async def create_config(req: ConfigCreateRequest):
    try:
        return await asyncio.to_thread(configlib.save_config, req.name, req.content, overwrite=False)
    except configlib.ConfigError as exc:
        raise HTTPException(status_code=400, detail={"code": "config_error", "message": str(exc)}) from exc


@app.put("/api/configs/{name}")
async def update_config(name: str, req: ConfigUpdateRequest):
    try:
        return await asyncio.to_thread(configlib.save_config, name, req.content, overwrite=True)
    except configlib.ConfigError as exc:
        raise HTTPException(status_code=400, detail={"code": "config_error", "message": str(exc)}) from exc


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------
@app.get("/api/datasets")
async def list_datasets() -> dict[str, Any]:
    data = await asyncio.to_thread(datasets.scan_datasets)
    active_jobs = {job["dataset"]: job for job in manager.active_prepare_jobs() if job.get("dataset")}
    all_prepare = manager.list_runs(kind="prepare")
    latest_jobs: dict[str, dict[str, Any]] = {}
    for job in all_prepare:
        dataset = job.get("dataset")
        if dataset and dataset not in latest_jobs:
            latest_jobs[dataset] = job
    for item in data["datasets"]:
        item["job"] = active_jobs.get(item["name"])
        item["last_job"] = latest_jobs.get(item["name"])
    return data


@app.post("/api/datasets/{name}/prepare")
async def prepare_dataset(name: str, req: PrepareRequest):
    try:
        job = await asyncio.to_thread(manager.start_prepare, name, req.force)
        return {"run": job}
    except (RunConflict, RunValidationError) as exc:
        raise _http_error(exc) from exc


# ---------------------------------------------------------------------------
# 训练运行
# ---------------------------------------------------------------------------
@app.get("/api/runs")
async def list_runs(kind: str | None = Query(default=None)) -> dict[str, Any]:
    return {"runs": manager.list_runs(kind=kind)}


@app.post("/api/runs/preview")
async def preview_run(req: RunStartRequest):
    try:
        return await asyncio.to_thread(
            manager.preview_training,
            req.config_file,
            req.overrides,
        )
    except (RunConflict, RunValidationError) as exc:
        raise _http_error(exc) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"code": "preview_failed", "message": str(exc)}) from exc


@app.post("/api/runs")
async def start_run(req: RunStartRequest):
    try:
        run = await asyncio.to_thread(
            manager.start_training,
            name=req.name,
            config_file=req.config_file,
            overrides=req.overrides,
            allow_existing_out_dir=req.allow_existing_out_dir,
            resumed_from=req.resumed_from,
        )
        return {"run": run}
    except (RunConflict, RunValidationError) as exc:
        raise _http_error(exc) from exc


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str):
    run = manager.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "任务不存在"})
    return {"run": run}


@app.post("/api/runs/{run_id}/stop")
async def stop_run(run_id: str):
    try:
        run = await asyncio.to_thread(manager.stop, run_id)
        return {"run": run}
    except (RunConflict, RunValidationError) as exc:
        raise _http_error(exc) from exc


@app.get("/api/runs/{run_id}/log")
async def download_log(run_id: str):
    state = manager.get_state(run_id)
    if not state:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "任务不存在"})
    path = state.log_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "日志文件不存在"})
    return FileResponse(path, media_type="text/plain; charset=utf-8", filename=f"{run_id}.log")


# ---------------------------------------------------------------------------
# SSE
# ---------------------------------------------------------------------------
def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _split_lines(text: str) -> list[str]:
    return re.split(r"\r\n|\r|\n", text)


def _read_tail(path: Path, limit: int = 1500, max_bytes: int = 2 * 1024 * 1024) -> tuple[list[str], int]:
    try:
        size = path.stat().st_size
    except Exception:
        return [], 0
    if size <= 0:
        return [], 0
    start = max(0, size - max_bytes)
    try:
        with open(path, "rb") as fh:
            fh.seek(start)
            data = fh.read()
    except Exception:
        return [], size
    text = data.decode("utf-8", errors="replace")
    lines = _split_lines(text)
    if start > 0:
        lines = lines[1:]
    lines = [line for line in lines if line.strip()]
    return lines[-limit:], size


def _read_metrics(path: Path, max_points: int = 3000) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    try:
        size = path.stat().st_size
    except Exception:
        return [], 0
    if size <= 0:
        return [], 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except Exception:
        return [], size

    iter_records = [item for item in records if item.get("type") == "iter"]
    other = [item for item in records if item.get("type") != "iter"]
    if len(iter_records) > max_points:
        step = max(1, len(iter_records) // max_points)
        iter_records = iter_records[::step]
    return other + iter_records, size


def _read_bytes_from(path: Path, offset: int) -> bytes:
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            return fh.read(256 * 1024)
    except Exception:
        return b""


def _sort_metrics(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        metrics,
        key=lambda item: (item.get("iter") if isinstance(item.get("iter"), (int, float)) else 0, item.get("t") or 0),
    )


@app.get("/api/runs/{run_id}/stream")
async def stream_run(run_id: str, request: Request):
    state = manager.get_state(run_id)
    if not state:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "任务不存在"})

    async def generator():
        snapshot_logs, log_offset = await asyncio.to_thread(_read_tail, state.log_path, 1500)
        metrics, metrics_offset = await asyncio.to_thread(_read_metrics, state.metrics_path)
        snapshot = {
            "run": manager.get_run(run_id),
            "logs": snapshot_logs,
            "metrics": _sort_metrics(metrics),
        }
        yield _sse("snapshot", snapshot)

        log_partial = b""
        metric_partial = ""
        last_state = 0.0
        last_ping = time.time()
        while True:
            if await request.is_disconnected():
                break

            current = manager.get_state(run_id)
            if not current:
                break

            log_chunk = _read_bytes_from(current.log_path, log_offset)
            log_lines: list[str] = []
            if log_chunk:
                log_offset += len(log_chunk)
                text = (log_partial + log_chunk).decode("utf-8", errors="replace")
                parts = _split_lines(text)
                log_partial = parts.pop().encode("utf-8") if parts else b""
                log_lines = [line for line in parts if line.strip()]
                if log_lines:
                    yield _sse("logs", {"lines": log_lines})

            metric_chunk = _read_bytes_from(current.metrics_path, metrics_offset)
            metric_records: list[dict[str, Any]] = []
            if metric_chunk:
                metrics_offset += len(metric_chunk)
                text = metric_partial + metric_chunk.decode("utf-8", errors="replace")
                parts = text.split("\n")
                metric_partial = parts.pop() if parts else ""
                for line in parts:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        metric_records.append(record)
                if metric_records:
                    yield _sse("metrics", {"metrics": _sort_metrics(metric_records)})

            now = time.time()
            if now - last_state >= 1.5:
                meta = manager.get_run(run_id)
                if meta:
                    yield _sse("state", {"run": meta})
                last_state = now
            if now - last_ping >= 15:
                yield ": ping\n\n"
                last_ping = now

            meta = manager.get_run(run_id)
            status = meta.get("status") if meta else "interrupted"
            if status not in ("running", "stopping") and not log_chunk and not metric_chunk:
                yield _sse("end", {"run": meta})
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# 检查点
# ---------------------------------------------------------------------------
@app.get("/api/checkpoints")
async def list_checkpoints():
    items = await asyncio.to_thread(checkpoint_store.scan, manager.active_out_dirs())
    return {"checkpoints": items, "active_out_dirs": manager.active_out_dirs()}


@app.post("/api/checkpoints/delete")
async def delete_checkpoint(req: CheckpointDeleteRequest):
    if req.confirm != req.id:
        raise HTTPException(
            status_code=400,
            detail={"code": "confirm_required", "message": "确认文本与检查点目录不一致"},
        )
    try:
        result = await asyncio.to_thread(
            checkpoint_store.delete,
            req.id,
            manager.active_out_dirs(),
        )
        return result
    except ValueError as exc:
        message = str(exc)
        status = 409 if "正在被训练" in message else 400
        raise HTTPException(status_code=status, detail={"code": "checkpoint_error", "message": message}) from exc


# ---------------------------------------------------------------------------
# 采样
# ---------------------------------------------------------------------------
@app.get("/api/samples")
async def list_samples():
    return {"jobs": sample_manager.list_jobs()}


@app.post("/api/samples")
async def start_sample(req: SampleRequest):
    if len(req.prompt) > 20000:
        raise HTTPException(status_code=400, detail={"code": "prompt_too_long", "message": "prompt 太长"})
    try:
        job = await sample_manager.start(req.model_dump())
        return {"job": job}
    except SampleConflict as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
    except SampleError as exc:
        raise HTTPException(status_code=400, detail={"code": exc.code, "message": str(exc)}) from exc


@app.get("/api/samples/{job_id}")
async def get_sample(job_id: str):
    job = sample_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "采样任务不存在"})
    return {"job": job}


@app.delete("/api/samples/{job_id}")
async def cancel_sample(job_id: str):
    try:
        job = sample_manager.cancel(job_id)
        return {"job": job}
    except SampleError as exc:
        raise HTTPException(status_code=400, detail={"code": exc.code, "message": str(exc)}) from exc


# ---------------------------------------------------------------------------
# 静态文件
# ---------------------------------------------------------------------------
@app.get("/")
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        return JSONResponse({"error": "web/static/index.html 不存在"}, status_code=500)
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="nanoGPT Web 控制台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    parser.add_argument("--port", type=int, default=8000, help="端口，默认 8000")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        print("警告: 控制台没有鉴权，建议只监听 127.0.0.1。")
    print(f"nanoGPT 控制台: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
