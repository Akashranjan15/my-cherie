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


class SearchFilesTests(unittest.TestCase):
    def test_search_files_schema_includes_regex(self):
        schema = next(t["function"] for t in tools.TOOLS_SCHEMA if t["function"]["name"] == "search_files")
        props = schema["parameters"]["properties"]
        self.assertIn("regex", props)
        self.assertEqual(props["regex"]["type"], "boolean")

    def test_simple_substring_vs_regex_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "code.py").write_text(
                "def foo_123(x):\n"
                "    return 'def foo_\\d+ literal'\n"
                "def BAR_456():\n"
                "    pass\n",
                encoding="utf-8",
            )
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                # Default regex=False does literal substring match (case-insensitive)
                lit_res = tools.tool_search_files(r"def foo_\d+", ".")
                self.assertIn("literal", lit_res)
                self.assertNotIn("def foo_123", lit_res)

                # regex=True compiles with re.IGNORECASE and matches regex patterns
                rx_res = tools.tool_search_files(r"def\s+(foo|bar)_\d+", ".", regex=True)
                self.assertIn("def foo_123", rx_res)
                self.assertIn("def BAR_456", rx_res)
                self.assertNotIn("literal", rx_res)
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws

    def test_invalid_regex_returns_clear_error_and_agent_loop_forwards_regex(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "items.txt").write_text("item_99 = ok\n", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                err_out = tools.tool_search_files("[unclosed(", ".", regex=True)
                self.assertIn("Invalid regex", err_out)

                turn1 = {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "s1", "type": "function", "function": {"name": "search_files", "arguments": json.dumps({"query": r"item_\d+", "directory": ".", "regex": True})}},
                    ]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
                turn2 = {
                    "choices": [{"message": {"role": "assistant", "content": "Found match."}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                }
                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, show_thinking=False)
                mem = memory.ProjectMemory(root)
                ckpt = memory.CheckpointManager(str(root))
                trk = api.TokenTracker(str(root), cfg)
                test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(api, "call_nvidia_api", side_effect=[turn1, turn2]):
                    msgs = agent_loop.run_agent_loop("search items", cfg, mem, ckpt, trk, max_iterations=4)

                tool_msgs = [m["content"] for m in msgs if m.get("role") == "tool"]
                self.assertEqual(len(tool_msgs), 1)
                self.assertIn("item_99 = ok", tool_msgs[0])
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws


if __name__ == "__main__":
    unittest.main()
