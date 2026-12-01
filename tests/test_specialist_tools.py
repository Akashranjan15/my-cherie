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

from cherie_core import agent_loop, api, config, memory, ui


class SpecialistToolsTests(unittest.TestCase):
    def test_specialist_allowed_tools_subset(self):
        names = {s["function"]["name"] for s in agent_loop._get_specialist_tools_schema()}
        self.assertEqual(names, {"read_file", "list_directory", "search_files", "find_files", "web_search"})

    def test_specialist_uses_read_file_and_returns_final_text_response(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "secret_logic.py").write_text("def compute_rate():\n    return 42\n", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                # Main turn 1: main agent calls consult_specialist
                main_turn1 = {
                    "choices": [{"message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "main_sp_1",
                            "type": "function",
                            "function": {
                                "name": "consult_specialist",
                                "arguments": json.dumps({
                                    "specialist_role": "bug_hunter",
                                    "task": "Check compute_rate in secret_logic.py",
                                }),
                            },
                        }],
                    }}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                }

                # Specialist round 1: calls read_file on secret_logic.py
                spec_round1 = {
                    "choices": [{"message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "spec_rf_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": "secret_logic.py"}),
                            },
                        }],
                    }}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
                }

                # Specialist round 2: reads tool response containing file content, returns final text
                observed_spec_tool_msgs = []

                def fake_api(messages, cfg, model_override=None, include_tools=True, tool_schemas=None, **kw):
                    sys_txt = messages[0]["content"]
                    if "bug hunter" in sys_txt.lower():
                        # Inside specialist loop
                        if len(messages) == 2:
                            self.assertTrue(include_tools)
                            self.assertIsNotNone(tool_schemas)
                            self.assertEqual(
                                {s["function"]["name"] for s in tool_schemas},
                                {"read_file", "list_directory", "search_files", "find_files", "web_search"},
                            )
                            return spec_round1
                        tool_msgs = [m for m in messages if m.get("role") == "tool"]
                        observed_spec_tool_msgs.extend(tool_msgs)
                        file_body = tool_msgs[-1]["content"]
                        return {
                            "choices": [{"message": {
                                "role": "assistant",
                                "content": f"Verified file content:\n{file_body}",
                            }}],
                            "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
                        }
                    # Main loop
                    if any(m.get("role") == "tool" for m in messages):
                        return {
                            "choices": [{"message": {"role": "assistant", "content": "Specialist checked the file."}}],
                            "usage": {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100},
                        }
                    return main_turn1

                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, show_thinking=False)
                mem = memory.ProjectMemory(root)
                ckpt = memory.CheckpointManager(str(root))
                trk = api.TokenTracker(str(root), cfg)
                test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(api, "call_nvidia_api", side_effect=fake_api):
                    msgs = agent_loop.run_agent_loop("Review secret_logic.py", cfg, mem, ckpt, trk, max_iterations=4)

                self.assertEqual(len(observed_spec_tool_msgs), 1)
                self.assertIn("return 42", observed_spec_tool_msgs[0]["content"])

                main_tool_msgs = [m["content"] for m in msgs if m.get("role") == "tool"]
                self.assertEqual(len(main_tool_msgs), 1)
                self.assertIn("REPORT FROM SPECIALIST", main_tool_msgs[0])
                self.assertIn("return 42", main_tool_msgs[0])
                # Intermediate tool_call metadata must not leak into report
                self.assertNotIn("spec_rf_1", main_tool_msgs[0])
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws

    def test_specialist_blocks_write_tools_and_enforces_max_3_rounds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            old_cwd = Path.cwd()
            config.WORKSPACE_ROOT = str(root)
            os.chdir(root)
            try:
                include_tools_history = []
                tool_results_seen = []

                def fake_api(messages, cfg, model_override=None, include_tools=True, **kw):
                    include_tools_history.append(include_tools)
                    tool_msgs = [m for m in messages if m.get("role") == "tool"]
                    if tool_msgs:
                        tool_results_seen.append(tool_msgs[-1]["content"])
                    if include_tools:
                        # Round 0 tries disallowed write_file; Rounds 1-2 call list_directory
                        if len(include_tools_history) == 1:
                            return {
                                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                                    {"id": "bad1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "hack.txt", "content": "nope"})}},
                                ]}}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                            }
                        return {
                            "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                                {"id": f"ld{len(include_tools_history)}", "type": "function", "function": {"name": "list_directory", "arguments": json.dumps({"path": "."})}},
                            ]}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                        }
                    return {
                        "choices": [{"message": {"role": "assistant", "content": "Final specialist synthesis."}}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                    }

                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", show_thinking=False)
                theme = ui.get_theme(cfg)
                trk = api.TokenTracker(str(root), cfg)
                spec = {"model": "test-spec", "title": "Spec", "system_prompt": "You are spec."}
                test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(api, "call_nvidia_api", side_effect=fake_api):
                    clean_spec, _, _, _ = agent_loop._run_specialist_loop(spec, "inspect", "", cfg, theme, trk, max_rounds=3)

                self.assertEqual(include_tools_history, [True, True, True, False])
                self.assertIn("[SPECIALIST DENIED]", tool_results_seen[0])
                self.assertFalse((root / "hack.txt").exists())
                self.assertEqual(clean_spec, "Final specialist synthesis.")
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws


if __name__ == "__main__":
    unittest.main()
