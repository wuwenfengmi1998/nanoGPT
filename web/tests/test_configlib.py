import unittest

from web import configlib


class ConfigLibTests(unittest.TestCase):
    def test_train_defaults_parse(self):
        defaults = configlib.get_train_defaults()
        self.assertEqual(defaults["max_iters"], 600000)
        self.assertEqual(defaults["device"], "cuda")
        self.assertEqual(defaults["dtype"], "float16")
        self.assertEqual(defaults["dataset"], "openwebtext")
        self.assertIn("compile", defaults)

    def test_parse_config_file(self):
        config = configlib.get_config("train_shakespeare_char.py")
        self.assertIsNone(config["error"])
        self.assertEqual(config["values"]["dataset"], "shakespeare_char")
        self.assertEqual(config["values"]["batch_size"], 64)
        self.assertEqual(config["values"]["n_layer"], 6)

    def test_parse_expression(self):
        config = configlib.get_config("train_gpt2.py")
        self.assertEqual(config["values"]["gradient_accumulation_steps"], 40)

    def test_build_command_casts_types(self):
        command, effective, warnings = configlib.build_command(
            "train_shakespeare_char.py",
            {
                "max_iters": 5,
                "learning_rate": 1,
                "compile": False,
                "device": "mps",
                "out_dir": "data/out/unit-test-out",
                "eval_interval": 1,
            },
            "python",
        )
        self.assertEqual(effective["max_iters"], 5)
        self.assertIsInstance(effective["learning_rate"], float)
        self.assertEqual(effective["learning_rate"], 1.0)
        self.assertFalse(effective["compile"])
        self.assertIn("--learning_rate=1.0", command)
        self.assertIn("--max_iters=5", command)
        self.assertTrue(any(arg.startswith("--device=") for arg in command))
        self.assertEqual(warnings, [])

    def test_no_checkpoint_warning(self):
        _, _, warnings = configlib.build_effective(
            None,
            {"max_iters": 100, "eval_interval": 250, "always_save_checkpoint": False},
        )
        self.assertTrue(any("不会保存检查点" in warning for warning in warnings))

    def test_unknown_key_rejected(self):
        with self.assertRaises(configlib.ConfigError):
            configlib.build_effective(None, {"definitely_not_a_key": 1})

    def test_bad_type_rejected(self):
        with self.assertRaises(configlib.ConfigError):
            configlib.build_effective(None, {"max_iters": 1.5})

    def test_config_name_traversal(self):
        with self.assertRaises(configlib.ConfigError):
            configlib.normalize_config_name("../train.py")
        with self.assertRaises(configlib.ConfigError):
            configlib.normalize_config_name("/tmp/train.py")

    def test_validate_content(self):
        ok = configlib.validate_config_content("batch_size = 8\nout_dir = 'out-test'\n")
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["values"]["batch_size"], 8)
        bad = configlib.validate_config_content("batch_size = \n")
        self.assertFalse(bad["ok"])


if __name__ == "__main__":
    unittest.main()
