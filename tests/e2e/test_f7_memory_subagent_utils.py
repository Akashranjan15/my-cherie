import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from helpers import lazy_import_cherie_core, patch_cherie_runtime


class TestF7MemorySubagentUtils(unittest.TestCase):
    """F7: CheckpointManager, ProjectMemory, ChatSessionManager, SubagentManager, and utils."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f7_t1_checkpoint_manager_save_undo_multi_step_and_diff(self):
        mem_mod = lazy_import_cherie_core("memory")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                ws = Path(ws_tmp).resolve()
                ckpt = mem_mod.CheckpointManager(ws)

                # Step 1: create new file
                f_path = ws / "app.py"
                ckpt.save_snapshot(str(f_path))
                f_path.write_text("v1\n", encoding="utf-8")
                time.sleep(0.002)

                # Step 2: edit existing file
                ckpt.save_snapshot(str(f_path))
                f_path.write_text("v2\n", encoding="utf-8")
                time.sleep(0.002)

                # Step 3: move file
                moved = ws / "app2.py"
                ckpt.save_snapshot(str(f_path), moved_to=str(moved))
                f_path.rename(moved)

                ckpt.show_session_diff()
                self.assertIn("File Changes:", buf.getvalue())

                # Undo step 3 (move)
                ok3, _ = ckpt.undo()
                self.assertTrue(ok3)
                self.assertFalse(moved.exists())
                self.assertEqual(f_path.read_text(encoding="utf-8"), "v2\n")

                # Undo step 2 (edit)
                ok2, _ = ckpt.undo()
                self.assertTrue(ok2)
                self.assertEqual(f_path.read_text(encoding="utf-8"), "v1\n")

                # Undo step 1 (creation -> deleted)
                ok1, _ = ckpt.undo()
                self.assertTrue(ok1)
                self.assertFalse(f_path.exists())

    def test_f7_t1_project_memory_facts_tasks_sim_and_gitignore(self):
        mem_mod = lazy_import_cherie_core("memory")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / ".gitignore").write_text("*.pyc\n", encoding="utf-8")

                mem = mem_mod.ProjectMemory(ws)
                self.assertTrue((ws / ".cherie").is_dir())
                gi = (ws / ".gitignore").read_text(encoding="utf-8")
                self.assertIn(".cherie/", gi)

                # Second instantiation does not duplicate .cherie/ in .gitignore
                _ = mem_mod.ProjectMemory(ws)
                gi2 = (ws / ".gitignore").read_text(encoding="utf-8")
                self.assertEqual(gi2.count(".cherie/"), 1)

                self.assertTrue(mem.add_fact("Use python3 -m unittest"))
                self.assertFalse(mem.add_fact("use python3 -m unittest"))
                mem.record_task("Implemented module X")
                mem.add_lesson("test failure", "missed edge case", "always test empty input")

                sim_block = mem.get_sim_prompt_block()
                self.assertIn("SELF-IMPROVEMENT MEMORY", sim_block)
                self.assertIn("always test empty input", sim_block)

                mem.clear()
                self.assertEqual(mem.data["facts"], [])
                self.assertEqual(mem.data["completed_tasks"], [])
                self.assertEqual(mem.data["sim_lessons"], [])

    def test_f7_t1_chat_session_manager_roundtrip_and_clear(self):
        mem_mod = lazy_import_cherie_core("memory")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                mem = mem_mod.ProjectMemory(ws)
                mgr = mem_mod.ChatSessionManager(ws)

                history = [
                    {"role": "system", "content": "old system"},
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi there"},
                    {"role": "user", "content": "status?"},
                ]
                mgr.save_session(history, str(ws))

                mgr2 = mem_mod.ChatSessionManager(ws)
                loaded, last_ws, turns = mgr2.load_session(str(ws), mem)
                self.assertEqual(turns, 2)
                self.assertEqual(last_ws, str(ws))
                self.assertEqual(loaded[0]["role"], "system")
                self.assertNotEqual(loaded[0]["content"], "old system")
                self.assertEqual(len(loaded), 4)

                mgr2.clear_session()
                self.assertFalse(mgr2.session_path.exists())

    def test_f7_t1_subagent_manager_record_and_split_view(self):
        sub_mod = lazy_import_cherie_core("subagent")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                mgr = sub_mod.SubagentManager()
                mgr.record(
                    role="bug_hunter",
                    title="Bug Hunter",
                    model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                    origin_step=2,
                    origin_prompt="Audit app.py",
                    task_given="Find null bugs",
                    output_summary="- Found 0 confirmed bugs",
                    tokens=420,
                    duration=1.2,
                )
                mgr.record(
                    role="coding_flagship",
                    title="Flagship Coder",
                    model="nvidia/nemotron-3-ultra-550b-a55b",
                    origin_step=3,
                    origin_prompt="Audit app.py",
                    task_given="Apply patch",
                    output_summary="1. Patched handler",
                    tokens=980,
                    duration=2.4,
                )
                self.assertEqual(len(mgr.invocations), 2)
                self.assertEqual(mgr.invocations[0]["id"], "sub-1")
                self.assertEqual(mgr.invocations[1]["id"], "sub-2")

                mgr.render_split_view(current_origin_prompt="Audit app.py", current_step=3)
                out = buf.getvalue()
                self.assertIn("Multi-Agent Split Execution View (3 Columns)", out)
                self.assertIn("bug_hunter", out)
                self.assertIn("coding_flagship", out)

    def test_f7_t1_utils_compaction_sanitization_xml_and_repo_detectors(self):
        utils_mod = lazy_import_cherie_core("utils")
        mem_mod = lazy_import_cherie_core("memory")

        msgs = [{"role": "system", "content": "sys"}]
        for i in range(6):
            msgs.append({"role": "user", "content": f"q{i}"})
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": f"res{i}"})

        compacted = utils_mod.compact_messages(msgs, keep=4)
        self.assertEqual(compacted[0]["role"], "system")
        self.assertEqual(compacted[1]["content"], "[earlier context compacted]")
        self.assertNotEqual(compacted[2]["role"], "tool")

        raw = (
            "<think>step one</think>"
            "<|thought|>step two<|/thought|>"
            "<|channel>thoughtstep three<|/channel|>"
            "Hello user!"
            '<tool_call><function=read_file><parameter=path>a.py</parameter></function></tool_call>'
        )
        think, clean = utils_mod.extract_model_text(raw)
        self.assertIn("step one", think)
        self.assertIn("step two", think)
        self.assertIn("step three", think)
        self.assertEqual(clean, "Hello user!")

        tcs_xml = utils_mod.parse_xml_tool_calls(raw)
        self.assertEqual(len(tcs_xml), 1)
        self.assertEqual(tcs_xml[0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(tcs_xml[0]["function"]["arguments"]), {"path": "a.py"})

        tcs_json = utils_mod.parse_xml_tool_calls('<tool_call>{"name": "run_command", "arguments": {"command": "pytest"}}</tool_call>')
        self.assertEqual(len(tcs_json), 1)
        self.assertEqual(tcs_json[0]["function"]["name"], "run_command")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / ".cherierules").write_text("Always add type hints.", encoding="utf-8")
                (ws / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")

                rname, rbody = utils_mod.detect_repo_rules(ws)
                self.assertEqual(rname, ".cherierules")
                self.assertIn("type hints", rbody)
                self.assertEqual(utils_mod.detect_test_runner(ws), "pytest")

                mem = mem_mod.ProjectMemory(ws)
                mem.add_fact("Keep functions small")
                mem.record_task("Added tests")
                pr_text = utils_mod.export_pr_summary(mem, str(ws), config={"model": "test-model"})
                self.assertIn("Added tests", pr_text)
                self.assertIn("Keep functions small", pr_text)
                self.assertTrue((ws / "PR_SUMMARY.md").is_file())

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f7_t2_checkpoint_undo_empty_and_50_history_cap(self):
        mem_mod = lazy_import_cherie_core("memory")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                ckpt = mem_mod.CheckpointManager(ws)

                ok, msg = ckpt.undo()
                self.assertFalse(ok)
                self.assertIn("No previous", msg)

                f = ws / "counter.txt"
                for i in range(55):
                    f.write_text(f"val-{i}", encoding="utf-8")
                    ckpt.save_snapshot(str(f))
                hist = json.loads(ckpt.history_file.read_text(encoding="utf-8"))
                self.assertEqual(len(hist), 50)

    def test_f7_t2_project_memory_corrupt_json_and_lesson_50_cap(self):
        mem_mod = lazy_import_cherie_core("memory")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / ".cherie").mkdir()
                (ws / ".cherie" / "memory.json").write_text("{corrupt!", encoding="utf-8")

                mem = mem_mod.ProjectMemory(ws)
                self.assertEqual(mem.data["facts"], [])
                self.assertFalse(mem.add_fact("   "))

                for i in range(55):
                    mem.add_lesson(f"t{i}", f"m{i}", f"r{i}")
                self.assertEqual(len(mem.data["sim_lessons"]), 50)
                self.assertEqual(mem.data["sim_lessons"][0]["trigger"], "t5")

    def test_f7_t2_chat_session_corrupt_json_read_only_fallback_and_80k_trim(self):
        mem_mod = lazy_import_cherie_core("memory")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                mem = mem_mod.ProjectMemory(ws)
                mgr = mem_mod.ChatSessionManager(ws)

                # Corrupt JSON recovers cleanly
                mgr.session_path.write_text("{not valid json", encoding="utf-8")
                hist, _, turns = mgr.load_session(str(ws), mem)
                self.assertEqual(turns, 0)
                self.assertEqual(len(hist), 1)

                # >80k estimated tokens trims to [system] + last 20
                big_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i} " + ("x" * 15000)} for i in range(25)]
                mgr.save_session(big_msgs, str(ws))
                trimmed_hist, _, _ = mgr.load_session(str(ws), mem)
                self.assertEqual(len(trimmed_hist), 21)

                # Read-only workspace fallback to CONFIG_DIR/sessions/
                ro_ws = Path(ws_tmp) / "ro_ws"
                ro_ws.mkdir()
                os.chmod(ro_ws, 0o555)
                try:
                    ro_mgr = mem_mod.ChatSessionManager(ro_ws)
                    self.assertIn("sessions", str(ro_mgr.session_path))
                finally:
                    os.chmod(ro_ws, 0o755)

    def test_f7_t2_compact_messages_and_sanitize_edge_cases(self):
        utils_mod = lazy_import_cherie_core("utils")

        # Orphan leading tool messages dropped; multi-tool assistant turn kept atomic
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "tool_call_id": "orphan_1", "content": "orphan"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a1"}, {"id": "a2"}]},
            {"role": "tool", "tool_call_id": "a1", "content": "r1"},
            {"role": "tool", "tool_call_id": "a2", "content": "r2"},
            {"role": "user", "content": "u2"},
        ]
        compacted = utils_mod.compact_messages(msgs, keep=2)
        roles = [m["role"] for m in compacted]
        self.assertEqual(roles[0], "system")
        self.assertNotIn("orphan", str(compacted))
        self.assertEqual(roles[-4:], ["assistant", "tool", "tool", "user"])

        # sanitize_protocol_messages strips orphaned tool_calls and fills content
        dirty = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "dead_1"}]},
            {"role": "user", "content": "next"},
        ]
        sanitized = utils_mod.sanitize_protocol_messages(dirty)
        self.assertIsNone(sanitized[0]["tool_calls"])
        self.assertEqual(sanitized[0]["content"], "[Action cancelled]")

    def test_f7_t2_xml_parser_malformed_and_execute_shell_quick_non_tty_denylist(self):
        utils_mod = lazy_import_cherie_core("utils")

        self.assertEqual(utils_mod.parse_xml_tool_calls(""), [])
        self.assertEqual(utils_mod.parse_xml_tool_calls("<tool_call>{bad json</tool_call>"), [])

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                with mock.patch.object(sys.stdin, "isatty", return_value=False):
                    non_tty = utils_mod.execute_shell_quick("echo hi", config={"confirm_commands": False})
                    self.assertIn("stdin is not a TTY", non_tty)

                with mock.patch.object(sys.stdin, "isatty", return_value=True):
                    with mock.patch("builtins.input", return_value="n"):
                        declined = utils_mod.execute_shell_quick("rm -rf /tmp/never", config={"confirm_commands": False})
                        self.assertIn("[USER_DECLINED]", declined)


if __name__ == "__main__":
    unittest.main()
