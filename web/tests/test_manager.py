import tempfile
import time
import unittest
from pathlib import Path

from web.manager import (
    RunState,
    _apply_record_to_progress,
    _refresh_derived_metrics,
    _tokens_per_iter,
    parse_log_line,
)


class LogParserTests(unittest.TestCase):
    def test_iter_line(self):
        record = parse_log_line("iter 120: loss 2.3456, time 15.20ms, mfu 42.10%")
        self.assertEqual(record["type"], "iter")
        self.assertEqual(record["iter"], 120)
        self.assertAlmostEqual(record["loss"], 2.3456)
        self.assertAlmostEqual(record["time_ms"], 15.2)
        self.assertAlmostEqual(record["mfu"], 42.1)

    def test_eval_line(self):
        record = parse_log_line("step 250: train loss 1.5000, val loss 1.6000")
        self.assertEqual(record["type"], "eval")
        self.assertEqual(record["iter"], 250)
        self.assertAlmostEqual(record["train_loss"], 1.5)
        self.assertAlmostEqual(record["val_loss"], 1.6)

    def test_checkpoint_and_tokens(self):
        self.assertEqual(parse_log_line("saving checkpoint to out-x")["type"], "ckpt")
        tokens = parse_log_line("tokens per iteration will be: 524,288")
        self.assertEqual(tokens["tokens"], 524288)
        self.assertEqual(parse_log_line("Traceback (most recent call last):")["type"], "traceback")

    def test_parameter_count(self):
        record = parse_log_line("number of parameters: 10.65M")
        self.assertEqual(record["type"], "params")
        self.assertAlmostEqual(record["params_m"], 10.65)

    def test_derived_throughput_and_tflops(self):
        progress = {"tokens_per_iter": 16384}
        _apply_record_to_progress(progress, {"type": "params", "params_m": 10.0})
        _apply_record_to_progress(
            progress,
            {"type": "iter", "iter": 1, "loss": 2.0, "time_ms": 100.0, "mfu": 0},
        )
        _refresh_derived_metrics(
            progress,
            {"n_layer": 6, "n_embd": 384, "block_size": 256},
        )
        self.assertAlmostEqual(progress["tokens_per_sec"], 163840)
        expected_flops = (6 * 10_000_000 + 12 * 6 * 384 * 256) * 163840 / 1e12
        self.assertAlmostEqual(progress["tflops"], expected_flops, places=5)

    def test_nan_and_ansi(self):
        record = parse_log_line("\x1b[32miter 1: loss nan, time 2.0ms, mfu -100.00%\x1b[0m")
        self.assertEqual(record["type"], "iter")
        self.assertIsNone(record["loss"])

    def test_progress_accumulates(self):
        progress = {"iter": 0, "best_val_loss": None}
        _apply_record_to_progress(progress, {"type": "iter", "iter": 10, "loss": 2.0, "time_ms": 5.0, "mfu": 1.0})
        _apply_record_to_progress(progress, {"type": "eval", "iter": 10, "train_loss": 1.9, "val_loss": 2.1})
        _apply_record_to_progress(progress, {"type": "eval", "iter": 20, "train_loss": 1.8, "val_loss": 2.0})
        self.assertEqual(progress["iter"], 20)
        self.assertEqual(progress["best_val_loss"], 2.0)

    def test_tokens_per_iter(self):
        self.assertEqual(
            _tokens_per_iter({"gradient_accumulation_steps": 5, "batch_size": 12, "block_size": 1024}),
            61440,
        )
        self.assertIsNone(_tokens_per_iter({}))


class ManagerUtilityTests(unittest.TestCase):
    def test_tail_start_offset(self):
        from web.manager import RunManager

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.log"
            path.write_bytes(b"line1\nline2\npartial")
            offset = RunManager._tail_start_offset(path)
            self.assertEqual(path.read_bytes()[offset:], b"partial")
            path.write_bytes(b"line1\nline2\n")
            offset = RunManager._tail_start_offset(path)
            self.assertEqual(offset, path.stat().st_size)

    def test_output_directory_rules(self):
        from web.manager import RunManager, RunValidationError

        with tempfile.TemporaryDirectory() as tmp:
            manager = RunManager(Path(tmp))
            self.assertEqual(manager._validate_out_dir("data/out/run-a"), "data/out/run-a")
            for invalid in ("out-old", "data/in/bad", "data/out", "../outside"):
                with self.assertRaises(RunValidationError):
                    manager._validate_out_dir(invalid)

    def test_state_meta_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "run-test"
            run_dir.mkdir(parents=True)
            meta_path = run_dir / "meta.json"
            state = RunState(
                id="run-test",
                kind="train",
                name="test",
                status="completed",
                created_at=time.time(),
                root=root,
                started_at=time.time(),
                ended_at=time.time(),
                effective_config={"max_iters": 10},
                progress={"iter": 10, "max_iters": 10},
            )
            state.set_paths(meta_path)
            from web.manager import state_to_meta

            meta = state_to_meta(state)
            self.assertEqual(meta["id"], "run-test")
            self.assertEqual(meta["progress"]["iter"], 10)
            self.assertIn("checkpoint_exists", meta)


if __name__ == "__main__":
    unittest.main()
