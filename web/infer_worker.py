"""独立的采样 worker。

由 Web 后端以子进程方式调用，避免推理阻塞 FastAPI 服务。
读取一个 JSON 请求文件，把结果 JSON 写到 stdout。
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from model import GPT, GPTConfig  # noqa: E402


def pick_device(requested: str | None) -> str:
    available = {"cpu"}
    if torch.backends.mps.is_available():
        available.add("mps")
    if torch.cuda.is_available():
        available.add("cuda")
    if requested and requested not in ("auto", "default"):
        base = requested.split(":")[0]
        if base in available:
            return requested
    if "mps" in available:
        return "mps"
    if "cuda" in available:
        return "cuda"
    return "cpu"


def load_tokenizer(checkpoint: dict, checkpoint_path: Path):
    config = checkpoint.get("config") or {}
    dataset = str(config.get("dataset") or "")
    if dataset:
        meta_path = PROJECT_ROOT / "data" / "in" / dataset / "meta.pkl"
        if meta_path.is_file():
            with open(meta_path, "rb") as fh:
                meta = pickle.load(fh)
            stoi, itos = meta["stoi"], meta["itos"]
            return {
                "encode": lambda text: [stoi[ch] for ch in text],
                "decode": lambda ids: "".join(itos[i] for i in ids),
                "kind": "char",
                "dataset": dataset,
                "vocab_size": len(itos),
            }
        vocab_size = (checkpoint.get("model_args") or {}).get("vocab_size")
        if vocab_size and int(vocab_size) <= 1000:
            raise ValueError(
                f"检查点看起来是字符级模型（vocab_size={vocab_size}），"
                f"但找不到 data/in/{dataset}/meta.pkl，无法可靠地编码 prompt。"
            )

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    return {
        "encode": lambda text: enc.encode(text, allowed_special={"<|endoftext|>"}),
        "decode": lambda ids: enc.decode(ids),
        "kind": "gpt2",
        "dataset": dataset,
        "vocab_size": enc.n_vocab,
    }


def main() -> int:
    started = time.time()
    if len(sys.argv) != 2:
        print(json.dumps({"ok": False, "error": "用法: python -m web.infer_worker <request.json>"}))
        return 2

    request_path = Path(sys.argv[1])
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"读取请求失败: {exc}"}))
        return 2

    checkpoint_path = Path(str(request.get("checkpoint") or "")).resolve()
    try:
        checkpoint_path.relative_to(PROJECT_ROOT)
    except ValueError:
        print(json.dumps({"ok": False, "error": "检查点必须位于项目目录内"}))
        return 2
    if not checkpoint_path.is_file():
        print(json.dumps({"ok": False, "error": f"检查点不存在: {checkpoint_path}"}))
        return 2

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_args = checkpoint.get("model_args")
        if not model_args:
            raise ValueError("检查点缺少 model_args")

        tokenizer = load_tokenizer(checkpoint, checkpoint_path)
        prompt = str(request.get("prompt") or "")
        if not prompt:
            prompt = "\n"

        num_samples = max(1, min(20, int(request.get("num_samples") or 1)))
        max_new_tokens = max(1, min(4000, int(request.get("max_new_tokens") or 200)))
        temperature = float(request.get("temperature") or 0.8)
        if temperature <= 0:
            raise ValueError("temperature 必须大于 0")
        top_k_raw = request.get("top_k")
        top_k = None if top_k_raw in (None, "", 0, "0") else max(1, int(top_k_raw))
        seed = int(request.get("seed") or 1337)
        device = pick_device(request.get("device"))
        dtype_name = str(request.get("dtype") or "auto")

        try:
            prompt_ids = tokenizer["encode"](prompt)
        except KeyError as exc:
            raise ValueError(
                f"字符级分词器不支持字符 {exc.args[0]!r}。"
                "这个模型只能使用数据集中出现过的字符。"
            ) from exc
        if not prompt_ids:
            prompt = "\n"
            prompt_ids = tokenizer["encode"](prompt)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        mps_seed = getattr(getattr(torch, "mps", None), "manual_seed", None)
        if device.startswith("mps") and mps_seed:
            mps_seed(seed)

        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint.get("model") or {}
        unwanted_prefix = "_orig_mod."
        for key, value in list(state_dict.items()):
            if key.startswith(unwanted_prefix):
                state_dict[key[len(unwanted_prefix):]] = state_dict.pop(key)
        model.load_state_dict(state_dict)
        model.eval()
        model.to(device)

        device_type = "cuda" if "cuda" in device else "cpu"
        if device_type == "cuda":
            ptdtype = {
                "float32": torch.float32,
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
            }.get(dtype_name, torch.float16)
            ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
            actual_dtype = dtype_name if dtype_name in ("float32", "bfloat16", "float16") else "float16"
        else:
            ctx = nullcontext()
            actual_dtype = "float32"

        x = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, ...]
        samples = []
        with torch.no_grad():
            with ctx:
                for _ in range(num_samples):
                    y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
                    text = tokenizer["decode"](y[0].tolist())
                    completion = text[len(prompt):] if prompt and text.startswith(prompt) else text
                    samples.append({"text": text, "completion": completion})

        result = {
            "ok": True,
            "samples": samples,
            "device": device,
            "dtype": actual_dtype,
            "tokenizer": tokenizer["kind"],
            "dataset": tokenizer["dataset"],
            "vocab_size": tokenizer["vocab_size"],
            "iter": int(checkpoint.get("iter_num") or 0),
            "best_val_loss": (
                float(checkpoint["best_val_loss"])
                if hasattr(checkpoint.get("best_val_loss"), "__float__")
                else None
            ),
            "elapsed": round(time.time() - started, 3),
        }
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(json.dumps({
            "ok": False,
            "error": error,
            "traceback": traceback.format_exc()[-4000:],
            "elapsed": round(time.time() - started, 3),
        }, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
