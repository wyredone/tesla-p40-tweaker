"""Run with: python -m unittest -v   (no GPU needed; window tests need a display)"""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import main

UUID = "GPU-11111111-2222-3333-4444-555555555555"
BASE = dict(backend="llama.cpp", exe="llama-server", model="m.gguf",
            host="127.0.0.1", port="8080", ctx="8192", ngl="99", fa="on",
            kv_k="q8_0", kv_v="q8_0", llama_args="--jinja", ollama_env="",
            api_key="")


class LogicTests(unittest.TestCase):
    def test_only_p40_is_accepted(self):
        self.assertTrue(main.is_p40("Tesla P40"))
        for name in ("NVIDIA GeForce RTX 3060", "Quadro P400", "Tesla P4",
                     "Quadro P4000"):
            self.assertFalse(main.is_p40(name), name)

    def test_default_clocks_are_not_raised(self):
        info = {"clocks.applications.graphics": "1303",
                "clocks.default_applications.graphics": "1303",
                "clocks.applications.memory": "3615",
                "clocks.default_applications.memory": "3615"}
        self.assertFalse(main.clocks_are_raised(info))
        info["clocks.applications.graphics"] = "1531"
        self.assertTrue(main.clocks_are_raised(info))

    def test_supported_pair_stays_within_one_memory_block(self):
        text = ("Memory : 3615 MHz\n Graphics : 1531 MHz\n"
                "Memory : 405 MHz\n Graphics : 1999 MHz\n")
        self.assertEqual(main.max_supported_pair(text), (3615, 1531))

    def test_quoted_argument_stays_together(self):
        self.assertEqual(main.split_args('--file "My Models/t.jinja"'),
                         ["--file", "My Models/t.jinja"])

    def test_ollama_gets_serve_and_no_llama_flags(self):
        cmd, env = main.build_launch(
            {**BASE, "backend": "Ollama", "exe": "ollama"}, UUID, {})
        self.assertEqual(cmd, ["ollama", "serve"])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], UUID)
        self.assertEqual(env["OLLAMA_KV_CACHE_TYPE"], "q8_0")

    def test_llama_command_and_key(self):
        cmd, env = main.build_launch({**BASE, "api_key": "s"}, UUID, {})
        self.assertIn("--jinja", cmd)
        self.assertNotIn("s", cmd)
        self.assertEqual(env["LLAMA_API_KEY"], "s")

    def test_missing_model_is_rejected(self):
        with self.assertRaises(ValueError):
            main.build_launch({**BASE, "model": ""}, UUID, {})

    def test_power_range(self):
        info = {"power.min_limit": "125.00", "power.max_limit": "250.00"}
        self.assertEqual(main.check_power("250", info), "250")
        with self.assertRaises(ValueError):
            main.check_power("400", info)

    def test_helper_refuses_unlisted_commands(self):
        for step in (["-r"], ["-pl", "250; calc"], ["-dm", "1"]):
            self.assertFalse(main.valid_step(step))

    def test_helper_refuses_other_cards(self):
        with mock.patch.object(main, "find_nvidia_smi", return_value="smi"), \
             mock.patch.object(main, "run_capture",
                               return_value=(0, "RTX 3060")) as run:
            self.assertEqual(main.smi_helper([UUID, '[["-rac"]]']), 1)
        self.assertEqual(run.call_count, 1)

    def test_helper_reports_each_failed_step(self):
        results = [(0, "Tesla P40"), (0, ""), (4, "denied")]
        with mock.patch.object(main, "find_nvidia_smi", return_value="smi"), \
             mock.patch.object(main, "run_capture", side_effect=results):
            code = main.smi_helper([UUID, '[["-pl","250"],["-rac"]]'])
        self.assertEqual(code, main.HELPER_OK | 0b10)

    def test_declined_prompt_fails_every_step(self):
        with mock.patch.object(main, "WINDOWS", True), \
             mock.patch.object(main, "is_admin", return_value=False), \
             mock.patch.object(main, "run_elevated", return_value=None):
            result = main.apply_steps("smi", UUID, [["-rac"]], lambda _t: None)
        self.assertEqual(result, [False])

    def test_current_folder_is_not_searched(self):
        with mock.patch.dict(main.os.environ, {"PATH": "."}):
            self.assertIsNone(main.find_program("main.py"))

    def test_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x" / "settings.json"
            main.save_settings(path, {"ctx": "4096"})
            self.assertEqual(main.load_settings(path), {"ctx": "4096"})


UUID_LINE = "0, Tesla P40, " + UUID
STATUS_LINE = ("Tesla P40, " + UUID + ", 40, 50, 250.00, 250.00, 125.00, 250.00, "
               "544, 405, 1303, 3615, 1303, 3615, [N/A], Enabled, Enabled")


def fake_smi(cmd, timeout=20):
    text = " ".join(cmd)
    if "index,name,uuid" in text:
        return 0, UUID_LINE
    if "SUPPORTED_CLOCKS" in text:
        return 0, "Memory : 3615 MHz\n  Graphics : 1531 MHz"
    return 0, STATUS_LINE


class WindowTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("find_nvidia_smi", lambda: "smi"),
                            ("run_capture", fake_smi)):
            patcher = mock.patch.object(main, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "settings.json"

    def open_app(self):
        try:
            app = main.P40TunerApp(self.path)
        except main.tk.TclError as exc:
            self.skipTest(f"No display: {exc}")
        self.addCleanup(app.destroy)
        self.addCleanup(setattr, app, "closing", True)
        self.pump(app, lambda: app.info)
        return app

    def pump(self, app, until=lambda: False, seconds=3.0):
        end = time.time() + seconds
        while time.time() < end and not until():
            app.update()
            time.sleep(0.01)

    def test_clocks_are_detected_on_first_run(self):
        app = self.open_app()
        self.assertEqual(app.vars["mem_clock"].get(), "3615")
        self.assertEqual(app.vars["gfx_clock"].get(), "1531")

    def test_saved_clocks_are_kept(self):
        main.save_settings(self.path, {"mem_clock": "3615", "gfx_clock": "1303",
                                       "gpu_uuid": UUID})
        app = self.open_app()
        self.assertEqual(app.vars["gfx_clock"].get(), "1303")

    def test_cleared_power_box_stays_empty(self):
        app = self.open_app()
        self.assertEqual(app.vars["power"].get(), "250.00")
        app.vars["power"].set("")
        app.refresh_status()
        self.pump(app, lambda: not app.poll_pending)
        app.discover()
        self.pump(app, seconds=0.5)
        self.assertEqual(app.vars["power"].get(), "")


if __name__ == "__main__":
    unittest.main()
