"""训练/数据准备任务的进程管理、日志解析和持久化。"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from web import configlib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_SCRIPTS = {
    "shakespeare_char": "data/in/shakespeare_char/prepare.py",
    "shakespeare": "data/in/shakespeare/prepare.py",
    "openwebtext": "data/in/openwebtext/prepare.py",
}

OPENWEBTEXT_REQUIRED_BYTES = 65 * 1024**3

RUNNING_STATUSES = {"running", "stopping"}
TERMINAL_STATUSES = {"completed", "stopped", "failed", "interrupted"}

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
ITER_RE = re.compile(
    r"^iter (\d+): loss ([^\s,]+), time ([^\s]+)ms, mfu ([^\s%]+)%"
)
EVAL_RE = re.compile(
    r"^step (\d+): train loss ([^\s,]+), val loss ([^\s,]+)"
)
CKPT_RE = re.compile(r"^saving checkpoint to (.+)$")
TOKENS_RE = re.compile(r"tokens per iteration will be: ([\d,]+)")
PARAMS_RE = re.compile(r"^number of parameters: ([0-9.]+)M$")
TRACEBACK_RE = re.compile(r"(Traceback \(most recent call last\)|^\w*(Error|Exception):)")


class RunConflict(RuntimeError):
    def __init__(self, message: str, code: str = "conflict"):
        super().__init__(message)
        self.code = code


class RunValidationError(ValueError):
    def __init__(self, message: str, code: str = "validation"):
        super().__init__(message)
        self.code = code


def _now() -> float:
    return time.time()


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def parse_log_line(line: str) -> dict[str, Any] | None:
    """解析一行 nanoGPT 训练日志，返回指标记录或 None。"""
    clean = ANSI_RE.sub("", line).strip()
    if not clean:
        return None

    match = ITER_RE.match(clean)
    if match:
        return {
            "type": "iter",
            "iter": int(match.group(1)),
            "loss": _safe_float(match.group(2)),
            "time_ms": _safe_float(match.group(3)),
            "mfu": _safe_float(match.group(4)),
        }

    match = EVAL_RE.match(clean)
    if match:
        return {
            "type": "eval",
            "iter": int(match.group(1)),
            "train_loss": _safe_float(match.group(2)),
            "val_loss": _safe_float(match.group(3)),
        }

    match = CKPT_RE.match(clean)
    if match:
        return {"type": "ckpt", "path": match.group(1)}

    match = TOKENS_RE.search(clean)
    if match:
        return {"type": "tokens", "tokens": int(match.group(1).replace(",", ""))}

    match = PARAMS_RE.match(clean)
    if match:
        return {"type": "params", "params_m": _safe_float(match.group(1))}

    if TRACEBACK_RE.search(clean):
        return {"type": "traceback"}

    return None


@dataclass
class RunState:
    id: str
    kind: str
    name: str
    status: str
    created_at: float
    root: Path | None = None
    started_at: float | None = None
    ended_at: float | None = None
    pid: int | None = None
    detached: bool = False
    stop_requested: bool = False
    return_code: int | None = None
    config_file: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    effective_config: dict[str, Any] = field(default_factory=dict)
    out_dir: str | None = None
    dataset: str | None = None
    command: list[str] = field(default_factory=list)
    python: str = ""
    progress: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    resumed_from: str | None = None
    last_event: str | None = None
    traceback_seen: bool = False
    proc: subprocess.Popen | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    dirty: bool = False

    @property
    def run_dir(self) -> Path:
        return self.meta_path.parent

    @property
    def log_path(self) -> Path:
        return self.run_dir / "train.log"

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.jsonl"

    @property
    def meta_path(self) -> Path:
        return self._meta_path

    def set_paths(self, meta_path: Path) -> None:
        self._meta_path = meta_path

    def __post_init__(self) -> None:
        if not hasattr(self, "_meta_path"):
            self._meta_path = Path("")

    def is_active(self) -> bool:
        return self.status in RUNNING_STATUSES


class RunManager:
    """管理控制台创建的训练/数据准备任务。

    子进程的 stdout/stderr 直接写入日志文件，控制台只 tail 文件。
    这样即使 Web 服务重启，训练也不会因为管道无人读取而阻塞。
    """

    def __init__(self, root: Path, runs_dir: Path | None = None):
        self.root = Path(root).resolve()
        self.runs_dir = Path(runs_dir or (self.root / "data" / "out" / "runs")).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.python = os.environ.get("NANOGPT_PYTHON") or sys.executable
        self._states: dict[str, RunState] = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._started = False

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def startup(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop_event.clear()
        self._load_existing_runs()

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            states = list(self._states.values())
        for state in states:
            if state.is_active():
                with state.lock:
                    state.detached = True
                    state.dirty = True
                    self._write_meta_locked(state)
        for thread in list(self._threads):
            thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_runs(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            states = list(self._states.values())
        if kind:
            states = [state for state in states if state.kind == kind]
        result = [state_to_meta(state) for state in states]
        result.sort(key=lambda item: item.get("created_at") or 0, reverse=True)
        return result

    def get_state(self, run_id: str) -> RunState | None:
        with self._lock:
            return self._states.get(run_id)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        state = self.get_state(run_id)
        return state_to_meta(state) if state else None

    def active_train(self) -> dict[str, Any] | None:
        with self._lock:
            for state in self._states.values():
                if state.kind == "train" and state.is_active():
                    return state_to_meta(state)
        return None

    def active_out_dirs(self) -> list[str]:
        with self._lock:
            return [
                state.out_dir
                for state in self._states.values()
                if state.kind == "train" and state.out_dir and state.is_active()
            ]

    def active_prepare_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                state_to_meta(state)
                for state in self._states.values()
                if state.kind == "prepare" and state.is_active()
            ]

    # ------------------------------------------------------------------
    # 预览 / 启动
    # ------------------------------------------------------------------
    def preview_training(self, config_file: str | None, overrides: dict[str, Any] | None) -> dict[str, Any]:
        try:
            command, effective, warnings = configlib.build_command(config_file, overrides, self.python)
        except configlib.ConfigError as exc:
            raise RunValidationError(str(exc)) from exc

        out_dir = self._validate_out_dir(effective.get("out_dir"))
        dataset = str(effective.get("dataset") or "")
        missing = self._missing_dataset_files(dataset)
        out_abs = self.root / out_dir
        tokens_per_iter = (
            _safe_int(effective.get("gradient_accumulation_steps"))
            * _safe_int(effective.get("batch_size"))
            * _safe_int(effective.get("block_size"))
        )
        active = self.active_train()
        if active:
            warnings = [f"当前已有训练任务运行中：{active['name']}"] + warnings
        if missing:
            warnings = [f"数据集 {dataset} 尚未准备：{', '.join(missing)}"] + warnings
        if out_abs.exists() and effective.get("init_from") != "resume":
            warnings = [f"输出目录 {out_dir} 已存在，启动后可能覆盖其中的检查点"] + warnings

        return {
            "command": command,
            "effective_config": effective,
            "warnings": warnings,
            "out_dir": out_dir,
            "out_dir_exists": out_abs.exists(),
            "dataset": dataset,
            "dataset_ready": not missing,
            "missing_files": missing,
            "tokens_per_iter": tokens_per_iter,
            "active_train": active,
        }

    def start_training(
        self,
        *,
        name: str | None,
        config_file: str | None,
        overrides: dict[str, Any] | None,
        allow_existing_out_dir: bool = False,
        resumed_from: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            active = self._states.values()
            for state in active:
                if state.kind == "train" and state.is_active():
                    raise RunConflict(
                        f"已有训练任务正在运行：{state.name}。同一时间只允许一个训练任务。",
                        code="active_training",
                    )

        try:
            command, effective, warnings = configlib.build_command(config_file, overrides, self.python)
        except configlib.ConfigError as exc:
            raise RunValidationError(str(exc)) from exc

        out_dir = self._validate_out_dir(effective.get("out_dir"))
        dataset = str(effective.get("dataset") or "")
        missing = self._missing_dataset_files(dataset)
        if missing:
            raise RunValidationError(
                f"数据集 {dataset} 尚未准备，缺少：{', '.join(missing)}。请先在“数据”页面准备数据。",
                code="dataset_missing",
            )

        init_from = str(effective.get("init_from") or "scratch")
        out_abs = self.root / out_dir
        if init_from == "resume":
            if not (out_abs / "ckpt.pt").is_file():
                raise RunValidationError(
                    f"恢复训练失败：{out_dir}/ckpt.pt 不存在",
                    code="checkpoint_missing",
                )
        elif out_abs.exists() and not allow_existing_out_dir:
            raise RunConflict(
                f"输出目录 {out_dir} 已存在。继续启动可能会覆盖其中的检查点。",
                code="out_dir_exists",
            )

        with self._lock:
            for state in self._states.values():
                if state.kind == "prepare" and state.is_active() and state.dataset == dataset:
                    raise RunConflict(
                        f"数据集 {dataset} 正在准备中，请等待完成后再开始训练。",
                        code="dataset_preparing",
                    )

        run_id = self._new_id("run")
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        meta_path = run_dir / "meta.json"
        state = RunState(
            id=run_id,
            kind="train",
            name=(name or "").strip() or self._default_run_name(config_file),
            status="running",
            created_at=_now(),
            root=self.root,
            started_at=_now(),
            config_file=config_file,
            overrides=dict(overrides or {}),
            effective_config=effective,
            out_dir=out_dir,
            dataset=dataset,
            command=command,
            python=self.python,
            progress={
                "iter": 0,
                "max_iters": _safe_int(effective.get("max_iters")),
                "last_loss": None,
                "best_val_loss": None,
                "eval_train_loss": None,
                "eval_val_loss": None,
                "time_ms": None,
                "mfu": None,
                "tokens_per_iter": _tokens_per_iter(effective),
                "param_count": None,
                "tokens_per_sec": None,
                "tflops": None,
            },
            resumed_from=resumed_from,
        )
        state.set_paths(meta_path)
        with self._lock:
            self._states[run_id] = state

        try:
            self._spawn(state, command, kind="train")
        except Exception as exc:
            with state.lock:
                state.status = "failed"
                state.error = str(exc)
                state.ended_at = _now()
                state.dirty = True
                self._write_meta_locked(state)
            raise RunValidationError(f"启动训练失败: {exc}", code="spawn_failed") from exc

        return state_to_meta(state)

    def start_prepare(self, dataset: str, force: bool = False) -> dict[str, Any]:
        if dataset not in DATASET_SCRIPTS:
            raise RunValidationError(f"未知数据集: {dataset}")
        script = self.root / DATASET_SCRIPTS[dataset]
        if not script.is_file():
            raise RunValidationError(f"准备脚本不存在: {DATASET_SCRIPTS[dataset]}")

        with self._lock:
            for state in self._states.values():
                if state.kind == "prepare" and state.is_active() and state.dataset == dataset:
                    raise RunConflict(
                        f"数据集 {dataset} 已经在准备中。",
                        code="prepare_active",
                    )
            for state in self._states.values():
                if state.kind == "train" and state.is_active() and state.dataset == dataset:
                    raise RunConflict(
                        f"数据集 {dataset} 正在被训练任务使用，不能同时准备。",
                        code="dataset_in_use",
                    )

        if dataset == "openwebtext" and not force:
            free = shutil.disk_usage(self.root).free
            if free < OPENWEBTEXT_REQUIRED_BYTES:
                raise RunValidationError(
                    "OpenWebText 需要约 54GB HuggingFace 缓存和约 17GB 输出数据，"
                    f"当前磁盘剩余 {free / 1024**3:.1f}GB，空间不足。"
                    "如果已经腾出空间，可以选择强制继续。",
                    code="disk_space",
                )

        run_id = self._new_id("prep")
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        meta_path = run_dir / "meta.json"
        command = [self.python, "-u", DATASET_SCRIPTS[dataset]]
        state = RunState(
            id=run_id,
            kind="prepare",
            name=f"准备数据集 · {dataset}",
            status="running",
            created_at=_now(),
            root=self.root,
            started_at=_now(),
            dataset=dataset,
            command=command,
            python=self.python,
            progress={"elapsed": 0, "message": "正在准备数据..."},
        )
        state.set_paths(meta_path)
        with self._lock:
            self._states[run_id] = state
        try:
            self._spawn(state, command, kind="prepare")
        except Exception as exc:
            with state.lock:
                state.status = "failed"
                state.error = str(exc)
                state.ended_at = _now()
                state.dirty = True
                self._write_meta_locked(state)
            raise RunValidationError(f"启动数据准备失败: {exc}", code="spawn_failed") from exc
        return state_to_meta(state)

    # ------------------------------------------------------------------
    # 停止
    # ------------------------------------------------------------------
    def stop(self, run_id: str) -> dict[str, Any]:
        state = self.get_state(run_id)
        if state is None:
            raise RunValidationError("任务不存在", code="not_found")
        with state.lock:
            if not state.is_active():
                raise RunValidationError("任务已经结束", code="not_active")
            if state.status == "stopping":
                return state_to_meta(state)
            state.stop_requested = True
            state.status = "stopping"
            state.last_event = "正在停止..."
            state.dirty = True
            self._write_meta_locked(state)
            pid = state.pid

        if pid:
            self._kill_group(pid, signal.SIGINT)
            thread = threading.Thread(
                target=self._escalate_stop,
                args=(state, pid),
                name=f"stop-{run_id}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)
        return state_to_meta(state)

    def _escalate_stop(self, state: RunState, pid: int) -> None:
        for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 3.0)):
            deadline = time.time() + wait
            while time.time() < deadline:
                with state.lock:
                    if state.pid != pid or not state.is_active():
                        return
                if not self._pid_alive(pid):
                    return
                if self._stop_event.wait(0.1):
                    return
            self._kill_group(pid, sig)

    @staticmethod
    def _kill_group(pid: int, sig: signal.Signals) -> None:
        try:
            os.killpg(os.getpgid(pid), sig)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    # ------------------------------------------------------------------
    # 子进程与 tail
    # ------------------------------------------------------------------
    def _spawn(self, state: RunState, command: list[str], kind: str) -> None:
        log_path = state.log_path
        header = (
            "# nanoGPT web console\n"
            f"# kind: {kind}\n"
            f"# started: {datetime.now().isoformat(timespec='seconds')}\n"
            f"# command: {' '.join(command)}\n"
            "# " + "-" * 70 + "\n"
        )
        log_path.write_text(header, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        log_file = open(log_path, "ab", buffering=0)
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_file.close()

        with state.lock:
            state.proc = proc
            state.pid = proc.pid
            state.status = "running"
            state.started_at = state.started_at or _now()
            state.dirty = True
            self._write_meta_locked(state)

        thread = threading.Thread(
            target=self._tail_loop,
            args=(state, 0, False),
            name=f"tail-{state.id}",
            daemon=True,
        )
        thread.start()
        self._threads.append(thread)

    def _tail_loop(self, state: RunState, start_offset: int, detached: bool) -> None:
        offset = max(0, start_offset)
        partial = ""
        last_flush = 0.0
        no_data_rounds = 0
        ended = False

        try:
            metrics_fh = open(state.metrics_path, "a", encoding="utf-8", buffering=1)
        except Exception:
            metrics_fh = None

        try:
            while not self._stop_event.is_set():
                chunk = self._read_from(state.log_path, offset)
                if chunk:
                    offset += len(chunk)
                    no_data_rounds = 0
                    text = partial + chunk.decode("utf-8", errors="replace")
                    pieces = re.split(r"\r\n|\r|\n", text)
                    partial = pieces.pop() if pieces else ""
                    for line in pieces:
                        self._handle_line(state, line, metrics_fh)
                else:
                    no_data_rounds += 1

                ended = self._process_ended(state, detached)
                if ended and no_data_rounds >= 3:
                    if partial:
                        self._handle_line(state, partial, metrics_fh)
                        partial = ""
                    # 最后再读一次，避免进程退出和文件写入之间的竞争
                    final_chunk = self._read_from(state.log_path, offset)
                    if final_chunk:
                        offset += len(final_chunk)
                        text = partial + final_chunk.decode("utf-8", errors="replace")
                        pieces = re.split(r"\r\n|\r|\n", text)
                        partial = pieces.pop() if pieces else ""
                        for line in pieces:
                            self._handle_line(state, line, metrics_fh)
                        ended = self._process_ended(state, detached)
                        if not ended:
                            continue
                    break

                now = _now()
                if now - last_flush >= 1.0:
                    self._flush_progress(state)
                    last_flush = now
                time.sleep(0.12)
        finally:
            if metrics_fh:
                try:
                    metrics_fh.close()
                except Exception:
                    pass
            self._flush_progress(state)
            if ended and not self._stop_event.is_set():
                self._finalize(state, detached)

    def _handle_line(self, state: RunState, raw_line: str, metrics_fh) -> None:
        line = ANSI_RE.sub("", raw_line).strip()
        if not line:
            return
        record = parse_log_line(line)
        if record:
            record["t"] = _now()
            if record["type"] in ("iter", "eval", "tokens", "ckpt", "params"):
                with state.lock:
                    _apply_record(state, record)
                    state.dirty = True
            elif record["type"] == "traceback":
                with state.lock:
                    state.traceback_seen = True
            if record["type"] in ("iter", "eval", "ckpt") and metrics_fh:
                try:
                    metrics_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                except Exception:
                    pass
        with state.lock:
            state.last_event = line[:500]

    def _flush_progress(self, state: RunState) -> None:
        with state.lock:
            if state.is_active() and state.started_at:
                state.progress["elapsed"] = round(_now() - state.started_at, 1)
            if state.dirty:
                self._write_meta_locked(state)

    def _finalize(self, state: RunState, detached: bool) -> None:
        with state.lock:
            state.ended_at = _now()
            if state.started_at:
                state.progress["elapsed"] = round(state.ended_at - state.started_at, 1)
            if state.stop_requested:
                state.status = "stopped"
            elif state.kind == "prepare":
                if detached:
                    state.status = "completed" if self._dataset_ready(state.dataset) else "interrupted"
                else:
                    state.status = "completed" if state.proc is not None and state.proc.returncode == 0 else "failed"
            else:
                if detached:
                    if state.traceback_seen:
                        state.status = "failed"
                    elif _reached_max_iters(state):
                        state.status = "completed"
                    else:
                        state.status = "interrupted"
                else:
                    code = state.proc.returncode if state.proc is not None else None
                    if code == 0:
                        state.status = "completed"
                    else:
                        state.status = "failed"
                        state.error = f"进程退出码: {code}"
            state.return_code = state.proc.returncode if state.proc is not None else None
            state.proc = None
            state.pid = None
            state.dirty = True
            self._write_meta_locked(state)

    def _process_ended(self, state: RunState, detached: bool) -> bool:
        proc = state.proc
        if proc is not None:
            return proc.poll() is not None
        if detached:
            pid = state.pid
            return not (pid and self._pid_alive(pid))
        return False

    @staticmethod
    def _read_from(path: Path, offset: int) -> bytes:
        try:
            with open(path, "rb") as fh:
                fh.seek(offset)
                return fh.read(65536)
        except FileNotFoundError:
            return b""

    # ------------------------------------------------------------------
    # 启动恢复
    # ------------------------------------------------------------------
    def _load_existing_runs(self) -> None:
        for meta_path in sorted(self.runs_dir.glob("*/meta.json")):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            state = self._state_from_meta(data, meta_path)
            if state is None:
                continue
            with self._lock:
                self._states[state.id] = state

            if state.is_active():
                alive = bool(state.pid and self._pid_alive(state.pid) and self._command_matches(state, state.pid))
                self._rebuild_metrics(state)
                if alive:
                    with state.lock:
                        state.detached = True
                        state.proc = None
                        state.status = "running" if state.status != "stopping" else "stopping"
                        state.dirty = True
                        self._write_meta_locked(state)
                    offset = self._tail_start_offset(state.log_path)
                    thread = threading.Thread(
                        target=self._tail_loop,
                        args=(state, offset, True),
                        name=f"tail-{state.id}",
                        daemon=True,
                    )
                    thread.start()
                    self._threads.append(thread)
                else:
                    with state.lock:
                        state.detached = True
                        state.proc = None
                        if state.stop_requested:
                            state.status = "stopped"
                        elif state.kind == "prepare":
                            if state.traceback_seen:
                                state.status = "failed"
                                state.error = "数据准备进程异常退出"
                            else:
                                state.status = "completed" if self._dataset_ready(state.dataset) else "interrupted"
                        elif state.traceback_seen:
                            state.status = "failed"
                            state.error = "服务重启时训练进程异常退出"
                        elif state.effective_config.get("eval_only") and state.progress.get("eval_val_loss") is not None:
                            state.status = "completed"
                        elif _reached_max_iters(state):
                            state.status = "completed"
                        else:
                            state.status = "interrupted"
                            state.error = "服务重启时训练进程已结束，未能获取退出码"
                        state.ended_at = state.ended_at or _now()
                        state.dirty = True
                        self._write_meta_locked(state)
            elif not state.metrics_path.exists() or state.metrics_path.stat().st_size == 0:
                self._rebuild_metrics(state)
            else:
                self._backfill_derived(state)

    def _state_from_meta(self, data: dict[str, Any], meta_path: Path) -> RunState | None:
        try:
            state = RunState(
                id=str(data["id"]),
                kind=str(data.get("kind") or "train"),
                name=str(data.get("name") or data["id"]),
                status=str(data.get("status") or "interrupted"),
                created_at=float(data.get("created_at") or _now()),
                root=self.root,
                started_at=data.get("started_at"),
                ended_at=data.get("ended_at"),
                pid=data.get("pid"),
                detached=bool(data.get("detached")),
                stop_requested=bool(data.get("stop_requested")),
                return_code=data.get("return_code"),
                config_file=data.get("config_file"),
                overrides=data.get("overrides") or {},
                effective_config=data.get("effective_config") or {},
                out_dir=data.get("out_dir"),
                dataset=data.get("dataset"),
                command=data.get("command") or [],
                python=data.get("python") or self.python,
                progress=data.get("progress") or {},
                error=data.get("error"),
                resumed_from=data.get("resumed_from"),
                last_event=data.get("last_event"),
            )
            state.set_paths(meta_path)
            return state
        except Exception:
            return None

    def _rebuild_metrics(self, state: RunState) -> None:
        progress = {
            "iter": 0,
            "max_iters": _safe_int(state.effective_config.get("max_iters")),
            "last_loss": None,
            "best_val_loss": None,
            "eval_train_loss": None,
            "eval_val_loss": None,
            "time_ms": None,
            "mfu": None,
            "tokens_per_iter": _tokens_per_iter(state.effective_config),
            "param_count": None,
            "tokens_per_sec": None,
            "tflops": None,
        }
        records: list[dict[str, Any]] = []
        traceback_seen = False
        log_path = state.log_path
        if log_path.is_file():
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
                    for raw_line in fh:
                        for line in re.split(r"\r\n|\r|\n", raw_line):
                            record = parse_log_line(line)
                            if not record:
                                continue
                            record["t"] = _now()
                            if record["type"] in ("iter", "eval", "ckpt"):
                                records.append(record)
                            if record["type"] == "traceback":
                                traceback_seen = True
                            _apply_record_to_progress(progress, record)
            except Exception:
                pass
        _refresh_derived_metrics(progress, state.effective_config)
        metrics_path = state.metrics_path
        tmp_path = metrics_path.with_suffix(".jsonl.tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                for record in records:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(tmp_path, metrics_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        with state.lock:
            state.progress = {**state.progress, **progress}
            state.traceback_seen = traceback_seen
            state.dirty = True
            self._write_meta_locked(state)

    def _backfill_derived(self, state: RunState) -> None:
        """为旧运行记录补参数量，并重新计算吞吐/算力。"""
        if state.kind != "train":
            return
        progress = state.progress
        before = (
            progress.get("param_count"),
            progress.get("tokens_per_sec"),
            progress.get("tflops"),
        )
        changed = False
        if not progress.get("param_count") and state.log_path.is_file():
            try:
                with open(state.log_path, "r", encoding="utf-8", errors="replace") as fh:
                    for index, raw_line in enumerate(fh):
                        if index > 5000:
                            break
                        record = parse_log_line(raw_line)
                        if record and record["type"] == "params":
                            _apply_record_to_progress(progress, record)
                            changed = True
                            break
            except Exception:
                pass
        _refresh_derived_metrics(progress, state.effective_config)
        after = (
            progress.get("param_count"),
            progress.get("tokens_per_sec"),
            progress.get("tflops"),
        )
        if changed or before != after:
            with state.lock:
                state.dirty = True
                self._write_meta_locked(state)

    @staticmethod
    def _tail_start_offset(log_path: Path) -> int:
        try:
            size = log_path.stat().st_size
        except FileNotFoundError:
            return 0
        if size <= 0:
            return 0
        start = max(0, size - 8192)
        try:
            with open(log_path, "rb") as fh:
                fh.seek(start)
                data = fh.read()
        except Exception:
            return size
        newline = max(data.rfind(b"\n"), data.rfind(b"\r"))
        if newline >= 0:
            return start + newline + 1
        return start

    # ------------------------------------------------------------------
    # 其他工具
    # ------------------------------------------------------------------
    def _new_id(self, prefix: str) -> str:
        while True:
            run_id = f"{prefix}-{_timestamp()}-{uuid.uuid4().hex[:4]}"
            if not (self.runs_dir / run_id).exists():
                return run_id

    def _default_run_name(self, config_file: str | None) -> str:
        stem = Path(config_file).stem if config_file else "nanoGPT"
        return f"{stem} · {datetime.now().strftime('%m-%d %H:%M')}"

    def _validate_out_dir(self, value: Any) -> str:
        raw = str(value or "").strip()
        if not raw:
            raise RunValidationError("out_dir 不能为空")
        path = Path(raw)
        if path.is_absolute():
            raise RunValidationError("out_dir 必须是项目内的相对路径")
        if ".." in path.parts:
            raise RunValidationError("out_dir 不能包含 ..")
        root = self.root.resolve()
        resolved = (root / path).resolve()
        try:
            rel = resolved.relative_to(root)
        except ValueError as exc:
            raise RunValidationError("out_dir 必须位于项目目录内") from exc
        if not rel.parts:
            raise RunValidationError("out_dir 不能是项目根目录")
        allowed_root = Path("data") / "out"
        if rel == allowed_root or allowed_root not in rel.parents:
            raise RunValidationError("out_dir 必须位于 data/out/ 下")
        if resolved.exists() and not resolved.is_dir():
            raise RunValidationError("out_dir 已存在且不是目录")
        return rel.as_posix()

    def _missing_dataset_files(self, dataset: str) -> list[str]:
        if not dataset:
            return ["dataset"]
        data_dir = self.root / "data" / "in" / dataset
        missing = []
        for filename in ("train.bin", "val.bin"):
            if not (data_dir / filename).is_file():
                missing.append(f"data/{dataset}/{filename}")
        return missing

    def _dataset_ready(self, dataset: str | None) -> bool:
        return bool(dataset) and not self._missing_dataset_files(dataset)

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except Exception:
            return False
        return True

    @staticmethod
    def _command_matches(state: RunState, pid: int) -> bool:
        try:
            output = subprocess.check_output(
                ["ps", "-p", str(pid), "-o", "command="],
                text=True,
                timeout=2,
            ).strip()
        except Exception:
            return False
        if not output:
            return False
        if state.kind == "train":
            if "train.py" not in output:
                return False
            if state.out_dir and state.out_dir not in output:
                return False
            return True
        if state.kind == "prepare":
            return "prepare.py" in output and (state.dataset or "") in output
        return False

    def _write_meta_locked(self, state: RunState) -> None:
        if not state.meta_path or not str(state.meta_path):
            return
        try:
            state.meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta = state_to_meta(state)
            tmp = state.meta_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, state.meta_path)
            state.dirty = False
        except Exception:
            pass


def _apply_record(state: RunState, record: dict[str, Any]) -> None:
    _apply_record_to_progress(state.progress, record)
    _refresh_derived_metrics(state.progress, state.effective_config)
    if record["type"] == "ckpt":
        state.progress["last_checkpoint_at"] = _now()
    if record["type"] == "traceback":
        state.traceback_seen = True


def _apply_record_to_progress(progress: dict[str, Any], record: dict[str, Any]) -> None:
    rtype = record.get("type")
    if rtype == "iter":
        progress["iter"] = record.get("iter", progress.get("iter") or 0)
        progress["last_loss"] = record.get("loss")
        progress["time_ms"] = record.get("time_ms")
        progress["mfu"] = record.get("mfu")
    elif rtype == "eval":
        it = _safe_int(record.get("iter"))
        if it is not None:
            progress["iter"] = max(_safe_int(progress.get("iter")) or 0, it)
        progress["eval_train_loss"] = record.get("train_loss")
        progress["eval_val_loss"] = record.get("val_loss")
        val = _safe_float(record.get("val_loss"))
        if val is not None:
            best = _safe_float(progress.get("best_val_loss"))
            progress["best_val_loss"] = val if best is None else min(best, val)
    elif rtype == "tokens":
        progress["tokens_per_iter"] = record.get("tokens")
    elif rtype == "params":
        params_m = _safe_float(record.get("params_m"))
        if params_m is not None and params_m > 0:
            progress["param_count"] = int(round(params_m * 1_000_000))


def _refresh_derived_metrics(progress: dict[str, Any], effective_config: dict[str, Any]) -> None:
    """根据实际 tokens 和耗时计算吞吐量、估算训练算力。"""
    tokens = _safe_float(progress.get("tokens_per_iter"))
    time_ms = _safe_float(progress.get("time_ms"))
    if tokens is None or time_ms is None or time_ms <= 0:
        progress["tokens_per_sec"] = None
        progress["tflops"] = None
        return

    tokens_per_sec = tokens / (time_ms / 1000.0)
    progress["tokens_per_sec"] = round(tokens_per_sec, 2)

    params = _safe_float(progress.get("param_count"))
    if params is None or params <= 0:
        progress["tflops"] = None
        return

    flops_per_token = 6.0 * params
    n_layer = _safe_int(effective_config.get("n_layer"))
    n_embd = _safe_int(effective_config.get("n_embd"))
    block_size = _safe_int(effective_config.get("block_size"))
    if n_layer and n_embd and block_size:
        flops_per_token += 12.0 * n_layer * n_embd * block_size
    progress["flops_per_token"] = round(flops_per_token, 2)
    progress["tflops"] = round(flops_per_token * tokens_per_sec / 1e12, 8)


def _reached_max_iters(state: RunState) -> bool:
    max_iters = _safe_int(state.effective_config.get("max_iters")) or _safe_int(state.progress.get("max_iters"))
    it = _safe_int(state.progress.get("iter"))
    if max_iters is None or it is None:
        return False
    return it >= max_iters


def _tokens_per_iter(effective_config: dict[str, Any]) -> int | None:
    factors = [
        _safe_int(effective_config.get("gradient_accumulation_steps")),
        _safe_int(effective_config.get("batch_size")),
        _safe_int(effective_config.get("block_size")),
    ]
    if any(value is None for value in factors):
        return None
    result = 1
    for value in factors:
        result *= int(value)
    return result


def state_to_meta(state: RunState | None) -> dict[str, Any] | None:
    if state is None:
        return None
    with state.lock:
        progress = dict(state.progress or {})
        if state.is_active() and state.started_at:
            progress["elapsed"] = round(_now() - state.started_at, 1)
        log_size = 0
        metrics_size = 0
        try:
            log_size = state.log_path.stat().st_size
        except Exception:
            pass
        try:
            metrics_size = state.metrics_path.stat().st_size
        except Exception:
            pass
        root = state.root or PROJECT_ROOT
        checkpoint = state.out_dir and (root / state.out_dir / "ckpt.pt").is_file()
        meta = {
            "id": state.id,
            "kind": state.kind,
            "name": state.name,
            "status": state.status,
            "created_at": state.created_at,
            "started_at": state.started_at,
            "ended_at": state.ended_at,
            "pid": state.pid,
            "detached": state.detached,
            "stop_requested": state.stop_requested,
            "return_code": state.return_code,
            "config_file": state.config_file,
            "overrides": state.overrides,
            "effective_config": state.effective_config,
            "out_dir": state.out_dir,
            "dataset": state.dataset,
            "command": state.command,
            "python": state.python,
            "progress": progress,
            "error": state.error,
            "resumed_from": state.resumed_from,
            "last_event": state.last_event,
            "log_size": log_size,
            "metrics_size": metrics_size,
            "checkpoint_exists": bool(checkpoint),
            "updated_at": _now(),
        }
        return meta
