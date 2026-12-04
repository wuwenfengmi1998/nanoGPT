import os
import sys
import tempfile
import unittest


class ApiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["NANOGPT_RUNS_DIR"] = cls.tmp.name
        sys.modules.pop("web.server", None)
        from fastapi.testclient import TestClient

        import web.server as server

        cls.server = server
        cls.client_context = TestClient(server.app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)
        os.environ.pop("NANOGPT_RUNS_DIR", None)
        sys.modules.pop("web.server", None)
        cls.tmp.cleanup()

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

    def test_runs_empty(self):
        response = self.client.get("/api/runs")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["runs"], [])

    def test_configs(self):
        response = self.client.get("/api/configs")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("max_iters", data["defaults"])
        self.assertTrue(any(item["name"] == "train_shakespeare_char.py" for item in data["configs"]))

    def test_config_validate(self):
        good = self.client.post("/api/configs/validate", json={"content": "batch_size = 8\n"})
        self.assertTrue(good.json()["ok"])
        bad = self.client.post("/api/configs/validate", json={"content": "batch_size = \n"})
        self.assertFalse(bad.json()["ok"])

    def test_preview(self):
        response = self.client.post(
            "/api/runs/preview",
            json={
                "config_file": "train_shakespeare_char.py",
                "overrides": {
                    "out_dir": "data/out/__api-preview-test",
                    "dataset": "shakespeare_char",
                    "device": "mps",
                    "compile": False,
                    "max_iters": 2,
                    "batch_size": 2,
                    "block_size": 32,
                    "n_layer": 1,
                    "n_head": 1,
                    "n_embd": 32,
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["dataset_ready"])
        self.assertIn("train.py", data["command"])
        self.assertIn("--max_iters=2", data["command"])

    def test_unknown_config_key(self):
        response = self.client.post(
            "/api/runs/preview",
            json={"overrides": {"not_a_real_key": 1}},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
