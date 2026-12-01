import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import agent_loop, api, config, memory, tools, ui


class RunCommandTimeoutTests(unittest.TestCase):
    def test_schema_and_default_config_include_command_timeout(self):
        self.assertEqual(config.DEFAULT_CONFIG.get("default_command_timeout"), 180)
        rc_schema = next(t["function"] for t in tools.TOOLS_SCHEMA if t["function"]["name"] == "run_command")
        props = rc_schema["parameters"]["properties"]
        self.assertIn("timeout", props)
        self.assertEqual(props["timeout"]["type"], "integer")

    def test_effective_timeout_clamped_and_respects_config(self):
        captured = []

        def fake_run(*args, **kwargs):
            captured.append(kwargs.get("timeout"))
            m = mock.MagicMock()
            m.returncode = 0
            m.stdout = "ok"
            m.stderr = ""
            return m

        with mock.patch("subprocess.run", side_effect=fake_run):
            tools.tool_run_command("echo 1")
            tools.tool_run_command("echo 2", config={"default_command_timeout": 300})
            tools.tool_run_command("echo 3", timeout=420, config={"default_command_timeout": 300})
            tools.tool_run_command("echo 4", timeout=9999, config={"default_command_timeout": 300})

        self.assertEqual(captured, [180.0, 300.0, 420.0, 600.0])

    def test_timeout_returns_partial_output_and_clear_message(self):
        cmd = f"{sys.executable} -c \"import sys, time; print('PARTIAL_STDOUT', flush=True); print('PARTIAL_STDERR', file=sys.stderr, flush=True); time.sleep(2)\""
        ret, out, err, elapsed = tools.tool_run_command(cmd, timeout=0.2)
        self.assertEqual(ret, -1)
        self.assertEqual(elapsed, 0.2)
        self.assertIn("PARTIAL_STDOUT", out)
        self.assertIn("PARTIAL_STDERR", err)
        self.assertIn("⏱ Command timed out after 0.2s. Partial output above.", err)

    def test_agent_loop_forwards_timeout_and_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            turn1 = {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "echo hi", "timeout": 250})}},
                ]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }
            turn2 = {
                "choices": [{"message": {"role": "assistant", "content": "Done."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            }
            cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, show_thinking=False, default_command_timeout=200)
            mem = memory.ProjectMemory(root)
            ckpt = memory.CheckpointManager(str(root))
            trk = api.TokenTracker(str(root), cfg)
            test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

            with mock.patch.object(ui, "console", test_console), \
                 mock.patch.object(tools, "tool_run_command", wraps=tools.tool_run_command) as spy_cmd, \
                 mock.patch.object(api, "call_nvidia_api", side_effect=[turn1, turn2]):
                agent_loop.run_agent_loop("run hi", cfg, mem, ckpt, trk, max_iterations=4)

            spy_cmd.assert_called_once()
            self.assertEqual(spy_cmd.call_args.kwargs["timeout"], 250)
            self.assertEqual(spy_cmd.call_args.kwargs["config"], cfg)


if __name__ == "__main__":
    unittest.main()
