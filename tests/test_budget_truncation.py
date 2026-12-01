import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import agent_loop, api, config, memory, tools, ui


class TokenBudgetTruncationTests(unittest.TestCase):
    def test_tool_read_file_truncates_when_budget_low(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            lines = [f"line_{i:03d}_payload_" + ("a" * 30) for i in range(60)]
            (root / "large.txt").write_text("\n".join(lines), encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                # 1000 chars budget -> 300 chars max (0.3 * 1000)
                out = tools.tool_read_file("large.txt", start_line=1, max_lines=200, remaining_budget_chars=1000)
                self.assertIn("... [truncated,", out)
                self.assertIn("more lines. Use offset to read more.]", out)
                body_before_notice = out.split("\n... [truncated,", 1)[0]
                self.assertLessEqual(len(body_before_notice), 300)
                self.assertGreater(len(body_before_notice), 50)
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws

    def test_tool_run_command_caps_output_at_budget(self):
        cmd = f"{sys.executable} -c \"print('X' * 3000)\""
        ret, out, err, _ = tools.tool_run_command(cmd, remaining_budget_chars=1000)
        self.assertEqual(ret, 0)
        self.assertEqual(err, "")
        self.assertLessEqual(len(out), 300)
        self.assertIn("truncated", out)

    def test_tool_fetch_url_caps_output_when_budget_low(self):
        long_body = ("hello world " * 300).encode("utf-8")
        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.status = 200
        fake_resp.geturl.return_value = "https://example.test/doc.txt"
        fake_resp.read.return_value = long_body
        fake_resp.headers.get_content_type.return_value = "text/plain"
        fake_resp.headers.get_content_charset.return_value = "utf-8"

        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            out = tools.tool_fetch_url("https://example.test/doc.txt", remaining_budget_chars=1000)

        self.assertIn("[Fetched HTTP 200 | URL: https://example.test/doc.txt]", out)
        self.assertIn("truncated to 300 chars", out)
        self.assertIn("offset=300", out)

    def test_agent_loop_passes_remaining_budget_chars_and_truncates_read(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "huge.py").write_text(
                "\n".join(f"var_{i} = '{'z' * 40}'" for i in range(80)),
                encoding="utf-8",
            )
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                turn1 = {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "huge.py"})}},
                            ],
                        }
                    }],
                    "usage": {"prompt_tokens": 31700, "completion_tokens": 50, "total_tokens": 31750},
                }
                turn2 = {
                    "choices": [{"message": {"role": "assistant", "content": "Finished reading slice."}}],
                    "usage": {"prompt_tokens": 31800, "completion_tokens": 10, "total_tokens": 31810},
                }

                # 32K model with ~31,750 tokens used after turn1 -> 250 tokens = 750 chars remaining -> 225 char cap
                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", model="nvidia/nemotron-3.5-bolt-e4b", stream=False, show_thinking=False)
                mem = memory.ProjectMemory(root)
                ckpt = memory.CheckpointManager(str(root))
                trk = api.TokenTracker(str(root), cfg)
                test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(api, "call_nvidia_api", side_effect=[turn1, turn2]):
                    msgs = agent_loop.run_agent_loop("inspect huge.py", cfg, mem, ckpt, trk, max_iterations=4)

                tool_msgs = [m["content"] for m in msgs if m.get("role") == "tool"]
                self.assertEqual(len(tool_msgs), 1)
                self.assertIn("... [truncated,", tool_msgs[0])
                self.assertIn("more lines. Use offset to read more.]", tool_msgs[0])
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws


if __name__ == "__main__":
    unittest.main()
