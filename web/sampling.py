"""采样任务管理。"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import time
import uuid
from pathlib import Path
from typing import Any

from web.checkpoints import CheckpointStore
from web.manager import RunManager

SAMPLE_TIMEOUT = 300


class SampleError(ValueError):
    def __init__(self, message: str, code: str = "sample_error"):
        super().__init__(message)
        self.code = code


class SampleConflict(RuntimeError):
    def __init__(self, message: str):
        super().__init__(message)
        self.code = "sample_active"


def _now() -> float:
    return time.time()


class SampleManager:
    def __init__(
        self,
        root: Path,
        runs_dir: Path,
        checkpoint_store: CheckpointStore,
        run_manager: RunManager,
    ):
        self.root = Path(root).resolve()
        self.runs_dir = Path(runs_dir).resolve()
        self.tmp_dir = self.runs_dir / ".tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_store = checkpoint_store
        self.run_manager = run_manager
        self.python = run_manager.python
        self.jobs: dict[str, dict[str, Any]] = {}
        self._running_id: str | None = None
        self._tasks: dict[str, asyncio.Task] = {}

    async def start(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._running_id:
            job = self.jobs.get(self._running_id)
            if job and job["status"] == "running":
                raise SampleConflict("已有采样任务在运行，请等待完成或取消。")

        try:
            ckpt_path = self.checkpoint_store.resolve(str(request.get("checkpoint") or ""))
        except ValueError as exc:
            raise SampleError(str(exc)) from exc

        active_dirs = self.run_manager.active_out_dirs()
        for value in active_dirs:
            try:
                active_path = (self.root / value).resolve()
            except Exception:
                continue
            if active_path == ckpt_path.parent.resolve():
                raise SampleError(
                    f"检查点 {value} 正在被训练任务写入，暂时不能采样。",
                    code="checkpoint_in_use",
                )

        job_id = f"smp-{datetime_id()}-{uuid.uuid4().hex[:4]}"
        job = {
            "id": job_id,
            "status": "running",
            "created_at": _now(),
            "started_at": None,
            "ended_at": None,
            "request": {
                "checkpoint": str(request.get("checkpoint") or ""),
                "prompt": str(request.get("prompt") or ""),
                "num_samples": int(request.get("num_samples") or 1),
                "max_new_tokens": int(request.get("max_new_tokens") or 200),
                "temperature": float(request.get("temperature") or 0.8),
                "top_k": int(request.get("top_k") or 0),
                "seed": int(request.get("seed") or 1337),
                "device": str(request.get("device") or "auto"),
                "dtype": str(request.get("dtype") or "auto"),
            },
            "samples": [],
            "error": None,
            "device": None,
            "dtype": None,
            "tokenizer": None,
            "checkpoint_iter": None,
            "elapsed": 0,
            "_proc": None,
            "_cancel_requested": False,
        }
        self.jobs[job_id] = job
        self._running_id = job_id
        self._cleanup_old()
        task = asyncio.create_task(self._run(job_id, request, ckpt_path))
        self._tasks[job_id] = task
        return self.public(job)

    async def _run(self, job_id: str, request: dict[str, Any], ckpt_path: Path) -> None:
        job = self.jobs[job_id]
        job["started_at"] = _now()
        request_path = self.tmp_dir / f"{job_id}.json"
        worker_request = {
            "checkpoint": str(ckpt_path),
            "prompt": str(request.get("prompt") or ""),
            "num_samples": int(request.get("num_samples") or 1),
            "max_new_tokens": int(request.get("max_new_tokens") or 200),
            "temperature": float(request.get("temperature") or 0.8),
            "top_k": int(request.get("top_k") or 0),
            "seed": int(request.get("seed") or 1337),
            "device": str(request.get("device") or "auto"),
            "dtype": str(request.get("dtype") or "auto"),
        }
        command = [self.python, "-u", "-m", "web.infer_worker", str(request_path)]
        proc = None
        try:
            request_path.write_text(json.dumps(worker_request, ensure_ascii=False), encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            proc = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(self.root),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
            job["_proc"] = proc
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=SAMPLE_TIMEOUT)
            except asyncio.TimeoutError:
                self._kill(proc, signal.SIGKILL)
                await proc.communicate()
                raise SampleError(f"采样超时（超过 {SAMPLE_TIMEOUT} 秒）", code="timeout")

            if job["_cancel_requested"]:
                job["status"] = "cancelled"
                job["error"] = "已取消"
                return

            result = _parse_worker_output(stdout)
            if result is None:
                stderr_text = stderr.decode("utf-8", errors="replace").strip()
                tail = "\n".join(stderr_text.splitlines()[-20:])
                raise SampleError(tail or "采样进程没有返回有效结果", code="worker_failed")
            if not result.get("ok"):
                raise SampleError(result.get("error") or "采样失败", code="worker_failed")

            job["status"] = "completed"
            job["samples"] = result.get("samples") or []
            job["device"] = result.get("device")
            job["dtype"] = result.get("dtype")
            job["tokenizer"] = result.get("tokenizer")
            job["checkpoint_iter"] = result.get("iter")
            job["best_val_loss"] = result.get("best_val_loss")
            job["elapsed"] = result.get("elapsed")
        except SampleError as exc:
            job["status"] = "cancelled" if job["_cancel_requested"] else "failed"
            job["error"] = str(exc)
        except Exception as exc:  # pragma: no cover - 兜底，保证前端有结果
            job["status"] = "cancelled" if job["_cancel_requested"] else "failed"
            job["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            job["_proc"] = None
            job["ended_at"] = _now()
            if job.get("started_at"):
                job["elapsed"] = round(job["ended_at"] - job["started_at"], 3)
            if self._running_id == job_id:
                self._running_id = None
            try:
                request_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._tasks.pop(job_id, None)

    def get(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        return self.public(job) if job else None

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            raise SampleError("采样任务不存在", code="not_found")
        if job["status"] != "running":
            return self.public(job)
        job["_cancel_requested"] = True
        job["error"] = "正在取消..."
        proc = job.get("_proc")
        if proc and proc.returncode is None:
            self._kill(proc, signal.SIGINT)
            asyncio.create_task(self._force_kill_later(proc))
        return self.public(job)

    async def _force_kill_later(self, proc) -> None:
        try:
            await asyncio.sleep(3)
        except asyncio.CancelledError:
            return
        if proc.returncode is None:
            self._kill(proc, signal.SIGKILL)

    @staticmethod
    def _kill(proc, sig: signal.Signals) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            try:
                proc.terminate()
            except Exception:
                pass

    def public(self, job: dict[str, Any]) -> dict[str, Any]:
        elapsed = job.get("elapsed")
        if job.get("status") == "running" and job.get("started_at"):
            elapsed = round(_now() - job["started_at"], 1)
        return {
            "id": job["id"],
            "status": job["status"],
            "created_at": job["created_at"],
            "started_at": job.get("started_at"),
            "ended_at": job.get("ended_at"),
            "elapsed": elapsed or 0,
            "request": job.get("request"),
            "samples": job.get("samples") or [],
            "error": job.get("error"),
            "device": job.get("device"),
            "dtype": job.get("dtype"),
            "tokenizer": job.get("tokenizer"),
            "checkpoint_iter": job.get("checkpoint_iter"),
            "best_val_loss": job.get("best_val_loss"),
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs = sorted(self.jobs.values(), key=lambda item: item["created_at"], reverse=True)
        return [self.public(job) for job in jobs[:20]]

    def _cleanup_old(self) -> None:
        finished = [
            job for job in self.jobs.values()
            if job["status"] != "running" and not job.get("_cancel_requested")
        ]
        finished.sort(key=lambda item: item["created_at"])
        while len(finished) > 20:
            old = finished.pop(0)
            self.jobs.pop(old["id"], None)

    async def shutdown(self) -> None:
        for job_id, job in list(self.jobs.items()):
            if job["status"] == "running":
                proc = job.get("_proc")
                if proc and proc.returncode is None:
                    self._kill(proc, signal.SIGKILL)
                job["status"] = "cancelled"
        for task in list(self._tasks.values()):
            task.cancel()


def _parse_worker_output(stdout: bytes) -> dict[str, Any] | None:
    text = stdout.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def datetime_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
