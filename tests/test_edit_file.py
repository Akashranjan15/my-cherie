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


class EditFileTests(unittest.TestCase):
    def test_edit_file_schema_documents_replace_all(self):
        edit_schema = next(
            t["function"] for t in tools.TOOLS_SCHEMA if t["function"]["name"] == "edit_file"
        )
        props = edit_schema["parameters"]["properties"]
        self.assertIn("replace_all", props)
        self.assertEqual(props["replace_all"]["type"], "boolean")
        self.assertIn("replace_all", edit_schema["description"])

    def test_default_replaces_first_only_and_warns_when_multiple(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target_file = root / "sample.py"
            target_file.write_text("x = foo()\ny = foo()\nz = foo()\n", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                out = tools.tool_edit_file("sample.py", "foo()", "bar()")
                self.assertIn(
                    "⚠ Target string found 3 times; only the first occurrence was replaced. Use replace_all=true to replace all.",
                    out,
                )
                self.assertEqual(target_file.read_text(encoding="utf-8"), "x = bar()\ny = foo()\nz = foo()\n")
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws

    def test_replace_all_true_replaces_every_occurrence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target_file = root / "sample.py"
            target_file.write_text("x = foo()\ny = foo()\nz = foo()\n", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                out = tools.tool_edit_file("sample.py", "foo()", "bar()", replace_all=True)
                self.assertIn("Replaced 3 occurrences", out)
                self.assertNotIn("only the first occurrence was replaced", out)
                self.assertEqual(target_file.read_text(encoding="utf-8"), "x = bar()\ny = bar()\nz = bar()\n")
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws

    def test_agent_loop_forwards_replace_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            f = root / "app.py"
            f.write_text("a = 1\nb = 1\n", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                turn1 = {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})}},
                    ]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
                turn2 = {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "app.py", "target": "= 1", "replacement": "= 2", "replace_all": True})}},
                    ]}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                }
                turn3 = {
                    "choices": [{"message": {"role": "assistant", "content": "Updated all."}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
                }
                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, show_thinking=False)
                mem = memory.ProjectMemory(root)
                ckpt = memory.CheckpointManager(str(root))
                trk = api.TokenTracker(str(root), cfg)
                test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(api, "call_nvidia_api", side_effect=[turn1, turn2, turn3]):
                    agent_loop.run_agent_loop("replace all 1s", cfg, mem, ckpt, trk, max_iterations=5)

                self.assertEqual(f.read_text(encoding="utf-8"), "a = 2\nb = 2\n")
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws


if __name__ == "__main__":
    unittest.main()
