"""解析 nanoGPT 的 Python 配置，并安全地构造 configurator.py 参数。

nanoGPT 的配置方式是直接执行 Python 文件，再通过 ``--key=value`` 覆盖。
这里不执行配置，而是用 AST 读取简单的顶层赋值；动态表达式会被忽略。
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PY = PROJECT_ROOT / "train.py"
CONFIG_DIR = PROJECT_ROOT / "config"

CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*\.py$")

# train.py 里的 dtype 是条件表达式（依赖 torch），AST 无法安全求值。
FALLBACK_DEFAULTS: dict[str, Any] = {
    "dtype": "float16",
}


class ConfigError(ValueError):
    """配置不合法。"""


def _eval_node(node: ast.AST) -> Any:
    """只对常量和小型表达式求值，不执行函数调用/属性访问。"""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool, str)) or node.value is None:
            return node.value
        raise ValueError("unsupported constant")

    if isinstance(node, ast.UnaryOp):
        value = _eval_node(node.operand)
        if isinstance(node.op, ast.USub) and isinstance(value, (int, float)) and not isinstance(value, bool):
            return -value
        if isinstance(node.op, ast.UAdd) and isinstance(value, (int, float)) and not isinstance(value, bool):
            return +value
        if isinstance(node.op, ast.Not):
            return not value
        raise ValueError("unsupported unary op")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(left, bool) or isinstance(right, bool):
            raise ValueError("bool arithmetic")
        ops = {
            ast.Add: lambda a, b: a + b,
            ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b,
            ast.Div: lambda a, b: a / b,
            ast.FloorDiv: lambda a, b: a // b,
            ast.Mod: lambda a, b: a % b,
            ast.Pow: lambda a, b: a ** b,
        }
        for op_type, fn in ops.items():
            if isinstance(node.op, op_type):
                result = fn(left, right)
                if isinstance(result, (int, float, str)):
                    return result
                raise ValueError("unsupported binop result")
        raise ValueError("unsupported binop")

    if isinstance(node, ast.IfExp):
        test = _eval_node(node.test)
        return _eval_node(node.body if test else node.orelse)

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(item) for item in node.elts]

    if isinstance(node, ast.Dict):
        result = {}
        for key_node, value_node in zip(node.keys, node.values):
            if key_node is None:
                raise ValueError("dict unpacking unsupported")
            key = _eval_node(key_node)
            if not isinstance(key, (str, int, float, bool)):
                raise ValueError("unsupported dict key")
            result[key] = _eval_node(value_node)
        return result

    raise ValueError(f"unsupported node: {type(node).__name__}")


def _json_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, bool, str)) or value is None


def _parse_assignments(source: str, *, stop_line: int | None = None) -> tuple[dict[str, Any], str | None]:
    """读取模块顶层的简单赋值。返回值只包含 JSON 标量。"""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {}, f"第 {exc.lineno or '?'} 行语法错误: {exc.msg}"

    values: dict[str, Any] = {}
    for node in tree.body:
        if stop_line is not None and getattr(node, "lineno", 0) >= stop_line:
            break
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                continue
            name = node.targets[0].id
            try:
                value = _eval_node(node.value)
            except Exception:
                continue
            if _json_scalar(value):
                values[name] = value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            try:
                value = _eval_node(node.value)
            except Exception:
                continue
            if _json_scalar(value):
                values[node.target.id] = value
    return values, None


def _train_config_cutoff(source: str) -> int | None:
    """找到 train.py 中执行 configurator.py 的那一行，之前的才是默认配置。"""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        try:
            text = ast.unparse(node.value)
        except Exception:
            continue
        if "configurator.py" in text:
            return node.lineno
    return None


_DEFAULTS_CACHE: dict[str, Any] | None = None


def get_train_defaults() -> dict[str, Any]:
    """获取 train.py 中的默认配置值（只包含标量）。"""
    global _DEFAULTS_CACHE
    if _DEFAULTS_CACHE is not None:
        return dict(_DEFAULTS_CACHE)

    source = TRAIN_PY.read_text(encoding="utf-8")
    cutoff = _train_config_cutoff(source)
    values, error = _parse_assignments(source, stop_line=cutoff)
    if error:
        raise ConfigError(f"无法解析 train.py: {error}")
    for key, value in FALLBACK_DEFAULTS.items():
        values.setdefault(key, value)
    values = {key: value for key, value in values.items() if _json_scalar(value)}
    _DEFAULTS_CACHE = values
    return dict(values)


def normalize_config_name(name: str | None) -> str | None:
    """接受 ``foo.py`` 或 ``config/foo.py``，返回纯文件名。"""
    if not name:
        return None
    raw = str(name).strip()
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        raise ConfigError("配置文件名不能是绝对路径")
    parts = list(path.parts)
    if parts and parts[0] == "config":
        parts = parts[1:]
    if len(parts) != 1:
        raise ConfigError("配置文件名不合法")
    filename = parts[0]
    if not CONFIG_NAME_RE.match(filename):
        raise ConfigError("配置文件名不合法，只允许字母、数字、点、下划线和短横线")
    if not (CONFIG_DIR / filename).is_file():
        raise ConfigError(f"配置文件不存在: config/{filename}")
    return filename


def _read_config_file(filename: str) -> dict[str, Any]:
    path = CONFIG_DIR / filename
    raw = path.read_text(encoding="utf-8")
    values, error = _parse_assignments(raw)
    return {
        "name": filename,
        "path": f"config/{filename}",
        "raw": raw,
        "values": values,
        "error": error,
    }


def list_configs() -> list[dict[str, Any]]:
    if not CONFIG_DIR.is_dir():
        return []
    configs = []
    for path in sorted(CONFIG_DIR.glob("*.py")):
        if not CONFIG_NAME_RE.match(path.name):
            continue
        try:
            configs.append(_read_config_file(path.name))
        except Exception as exc:  # pragma: no cover - 文件读取出错时仍让界面可用
            configs.append({
                "name": path.name,
                "path": f"config/{path.name}",
                "raw": "",
                "values": {},
                "error": str(exc),
            })
    return configs


def get_config(name: str) -> dict[str, Any]:
    filename = normalize_config_name(name)
    if filename is None:
        raise ConfigError("配置文件不存在")
    return _read_config_file(filename)


def validate_config_content(content: str) -> dict[str, Any]:
    values, error = _parse_assignments(content)
    return {"ok": error is None, "error": error, "values": values}


def save_config(name: str, content: str, *, overwrite: bool) -> dict[str, Any]:
    filename = str(name or "").strip()
    if not CONFIG_NAME_RE.match(filename):
        raise ConfigError("配置文件名不合法，只允许字母、数字、点、下划线和短横线")
    path = CONFIG_DIR / filename
    try:
        path.resolve().relative_to(CONFIG_DIR.resolve())
    except ValueError as exc:
        raise ConfigError("配置文件路径不合法") from exc
    result = validate_config_content(content)
    if not result["ok"]:
        raise ConfigError(result["error"] or "配置语法错误")
    if path.exists() and not overwrite:
        raise ConfigError(f"配置已存在: config/{filename}")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return _read_config_file(filename)


def _cast_override(key: str, value: Any, defaults: dict[str, Any]) -> Any:
    if key not in defaults:
        raise ConfigError(f"未知配置项: {key}")
    default = defaults[key]

    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise ConfigError(f"{key} 需要布尔值")

    if isinstance(default, int):
        if isinstance(value, bool):
            raise ConfigError(f"{key} 需要整数")
        if isinstance(value, float):
            if not value.is_integer():
                raise ConfigError(f"{key} 需要整数")
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError as exc:
                raise ConfigError(f"{key} 需要整数") from exc
        if isinstance(value, int):
            return value
        raise ConfigError(f"{key} 需要整数")

    if isinstance(default, float):
        if isinstance(value, bool):
            raise ConfigError(f"{key} 需要数字")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{key} 需要数字") from exc

    if isinstance(default, str):
        if value is None:
            raise ConfigError(f"{key} 需要字符串")
        return str(value)

    raise ConfigError(f"{key} 的类型不受支持")


def _format_cli_value(value: Any) -> str:
    """使用 repr，保证字符串里出现空格、等号时 configurator.py 仍能解析。"""
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def build_effective(config_file: str | None, overrides: dict[str, Any] | None) -> tuple[dict[str, Any], list[str], list[str]]:
    """合并默认值、配置文件、覆盖项，返回 (生效配置, CLI 参数, 警告)。"""
    defaults = get_train_defaults()
    effective = dict(defaults)

    filename = normalize_config_name(config_file)
    if filename is not None:
        parsed = _read_config_file(filename)
        if parsed["error"]:
            raise ConfigError(f"config/{filename} 解析失败: {parsed['error']}")
        for key, value in parsed["values"].items():
            if key in defaults:
                effective[key] = value

    cli_args: list[str] = []
    for key, value in (overrides or {}).items():
        if key not in defaults:
            raise ConfigError(f"未知配置项: {key}")
        cast = _cast_override(key, value, defaults)
        effective[key] = cast
        cli_args.append(f"--{key}={_format_cli_value(cast)}")

    warnings: list[str] = []
    device = str(effective.get("device", "cpu"))
    if "mps" in device and effective.get("compile"):
        warnings.append("MPS 不支持 torch.compile，建议关闭 compile")
    if "mps" in device and effective.get("dtype") == "bfloat16":
        warnings.append("MPS 通常使用 float16，bfloat16 可能不可用")
    if "cpu" in device and effective.get("dtype") in ("float16", "bfloat16"):
        warnings.append("CPU 训练建议使用 float32")
    if int(effective.get("max_iters", 0)) <= 0:
        warnings.append("max_iters 必须大于 0")
    if int(effective.get("eval_interval", 0)) <= 0:
        warnings.append("eval_interval 必须大于 0")
    if (
        not effective.get("eval_only")
        and int(effective.get("max_iters", 0)) > 0
        and int(effective.get("eval_interval", 0)) > int(effective.get("max_iters", 0))
    ):
        warnings.append(
            f"max_iters ({effective.get('max_iters')}) 小于 eval_interval "
            f"({effective.get('eval_interval')})，本次训练不会保存检查点"
        )
    if int(effective.get("log_interval", 0)) <= 0:
        warnings.append("log_interval 必须大于 0")
    if int(effective.get("gradient_accumulation_steps", 0)) <= 0:
        warnings.append("gradient_accumulation_steps 必须大于 0")
    if int(effective.get("batch_size", 0)) <= 0:
        warnings.append("batch_size 必须大于 0")
    if int(effective.get("block_size", 0)) <= 0:
        warnings.append("block_size 必须大于 0")
    if effective.get("decay_lr") and int(effective.get("lr_decay_iters", 0)) < int(effective.get("max_iters", 0)):
        warnings.append("lr_decay_iters 小于 max_iters，训练后段学习率会保持 min_lr")
    if int(effective.get("warmup_iters", 0)) > int(effective.get("lr_decay_iters", 0)):
        warnings.append("warmup_iters 大于 lr_decay_iters")
    dropout = float(effective.get("dropout", 0))
    if not 0 <= dropout <= 1:
        warnings.append("dropout 必须在 0 到 1 之间")
    if effective.get("init_from") == "resume":
        out_dir = str(effective.get("out_dir", ""))
        if not (PROJECT_ROOT / out_dir / "ckpt.pt").is_file():
            warnings.append(f"恢复训练需要 {out_dir}/ckpt.pt 存在")

    return effective, cli_args, warnings


def build_command(config_file: str | None, overrides: dict[str, Any] | None, python: str) -> tuple[list[str], dict[str, Any], list[str]]:
    effective, cli_args, warnings = build_effective(config_file, overrides)
    filename = normalize_config_name(config_file)
    command = [python, "-u", "train.py"]
    if filename is not None:
        command.append(f"config/{filename}")
    command.extend(cli_args)
    return command, effective, warnings


def full_config_for_ui() -> dict[str, Any]:
    return {
        "defaults": get_train_defaults(),
        "configs": list_configs(),
    }
