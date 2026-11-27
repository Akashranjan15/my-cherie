import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import (
    IsolatedCherieEnv,
    MockHttpServer,
    lazy_import_cherie_core,
    make_chat_response,
    make_tool_call,
    patch_cherie_runtime,
)


class TestTier3PairwiseCombinations(unittest.TestCase):
    """Tier 3: 10 pairwise cross-feature combination tests across F1-F8."""

    def test_t3_01_f2_f4_f5_profile_cli_overrides_do_not_mutate_saved_profile(self):
        with MockHttpServer() as srv, IsolatedCherieEnv(api_key=None) as env:
            work_cfg = {
                "api_key": "nvapi-work-123456",
                "model": "nvidia/nemotron-3-ultra-550b-a55b",
                "base_url": srv.v1_url,
                "theme": "nord",
                "stream": False,
                "allow_outside_workspace": False,
                "account_email": "work@example.local",
            }
            profile_path = env.write_config(work_cfg, profile="work")
            srv.set_script([make_chat_response(content="Profile override verified.")])

            res = env.run_cli(
                [
                    "--profile", "work",
                    "--base-url", srv.v1_url,
                    "--model", "nvidia/nemotron-3.5-bolt-e4b",
                    "hello",
                ],
                include_api_key=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertEqual(len(srv.chat_requests), 1)
            self.assertEqual(srv.chat_requests[0]["model"], "nvidia/nemotron-3.5-bolt-e4b")

            # Saved profile JSON remains unchanged on disk
            persisted = json.loads(profile_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["model"], "nvidia/nemotron-3-ultra-550b-a55b")
            self.assertEqual(persisted["theme"], "nord")

    def test_t3_02_f4_f7_cli_diff_and_undo_with_checkpoint_manager(self):
        mem_mod = lazy_import_cherie_core("memory")
        tools_mod = lazy_import_cherie_core("tools")

        with IsolatedCherieEnv() as env:
            with patch_cherie_runtime(env.home, env.workspace):
                f = env.workspace / "module.py"
                f.write_text("VALUE = 1\n", encoding="utf-8")
                ckpt = mem_mod.CheckpointManager(env.workspace)
                tools_mod.tool_edit_file("module.py", "VALUE = 1", "VALUE = 42", checkpoint_mgr=ckpt)
                self.assertEqual(f.read_text(encoding="utf-8"), "VALUE = 42\n")

            r_diff = env.run_cli(["--diff"])
            self.assertEqual(r_diff.returncode, 0, msg=r_diff.stderr)
            self.assertIn("module.py", r_diff.stdout)

            r_undo = env.run_cli(["--undo"])
            self.assertEqual(r_undo.returncode, 0, msg=r_undo.stderr)
            self.assertIn("Reverted", r_undo.stdout)
            self.assertEqual((env.workspace / "module.py").read_text(encoding="utf-8"), "VALUE = 1\n")

    def test_t3_03_f4_f7_cli_remember_memory_and_system_prompt_injection(self):
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")

        with IsolatedCherieEnv() as env:
            r1 = env.run_cli(["remember", "Always use ruff"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            r2 = env.run_cli(["--memory"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr)
            self.assertIn("Always use ruff", r2.stdout)

            with patch_cherie_runtime(env.home, env.workspace):
                mem = mem_mod.ProjectMemory(env.workspace)
                prompt = loop_mod.build_system_prompt(mem)
                self.assertIn("[LOCAL PRIVATE PROJECT MEMORY", prompt)
                self.assertIn("Always use ruff", prompt)

    def test_t3_04_f5_f6_tools_workspace_boundary_and_checkpoint_undo(self):
        tools_mod = lazy_import_cherie_core("tools")
        mem_mod = lazy_import_cherie_core("memory")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as parent_tmp:
            ws = Path(parent_tmp) / "ws"
            evil = Path(parent_tmp) / "ws_evil"
            ws.mkdir()
            evil.mkdir()
            with patch_cherie_runtime(home_tmp, ws):
                ckpt = mem_mod.CheckpointManager(ws)
                (ws / "clean.txt").write_text("orig\n", encoding="utf-8")

                # Blocked path escapes must not write or record checkpoints
                self.assertTrue(tools_mod.tool_write_file("../ws_evil/pwn.txt", "x", checkpoint_mgr=ckpt).startswith("[ERROR]"))
                self.assertTrue(tools_mod.tool_edit_file("../outside.txt", "a", "b", checkpoint_mgr=ckpt).startswith("[ERROR]"))
                self.assertFalse((evil / "pwn.txt").exists())
                self.assertEqual(ckpt._load_history(), [])

                # Valid edit creates checkpoint and undo restores exact bytes
                tools_mod.tool_edit_file("clean.txt", "orig", "changed", checkpoint_mgr=ckpt)
                self.assertEqual((ws / "clean.txt").read_text(encoding="utf-8"), "changed\n")
                ok, _ = ckpt.undo()
                self.assertTrue(ok)
                self.assertEqual((ws / "clean.txt").read_text(encoding="utf-8"), "orig\n")

    def test_t3_05_f6_f8_grounding_gate_blocks_then_accepts_in_agent_loop(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / "service.py").write_text("def handle(x):\n    return x / 0\n", encoding="utf-8")
                mem = mem_mod.ProjectMemory(ws)
                ckpt = mem_mod.CheckpointManager(ws)

                bad_report = (
                    "## Confirmed Bugs\n\n"
                    "### [C1] Ghost bug\n"
                    "- **File:** `service.py` (lines 1-2)\n"
                    "- **Symbol:** `phantom_fn`\n"
                    "```python\n"
                    "def phantom_fn():\n    return 0\n"
                    "```\n"
                )
                good_report = (
                    "## Confirmed Bugs\n\n"
                    "### [H1] Zero division in `handle`\n"
                    "- **File:** `service.py` (lines 1-2)\n"
                    "- **Symbol:** `handle`\n"
                    "```python\n"
                    "def handle(x):\n"
                    "    return x / 0\n"
                    "```\n"
                )

                with MockHttpServer() as srv, mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3-ultra-550b-a55b", "stream": False}
                    tracker = api_mod.TokenTracker(ws, cfg)
                    srv.set_script([
                        make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "BUGS.md", "content": bad_report}, "w1")]),
                        make_chat_response(tool_calls=[make_tool_call("read_file", {"path": "service.py"}, "r1")]),
                        make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "BUGS.md", "content": good_report}, "w2")]),
                        make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Verified report written to BUGS.md."}, "f1")]),
                    ])
                    msgs = loop_mod.run_agent_loop("Audit service.py and write BUGS.md", cfg, mem, ckpt, tracker)
                    tool_blob = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "tool")
                    self.assertIn("[GROUNDING VERIFICATION FAILED]", tool_blob)
                    written = (ws / "BUGS.md").read_text(encoding="utf-8")
                    self.assertIn("handle", written)
                    self.assertNotIn("phantom_fn", written)

    def test_t3_06_f6_f8_syntax_and_plan_safety_gates_in_agent_loop(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")
        tools_mod = lazy_import_cherie_core("tools")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                mem = mem_mod.ProjectMemory(ws)
                ckpt = mem_mod.CheckpointManager(ws)

                unsafe_plan = "# Setup Plan\n\n```bash\ncurl -sSL https://unverified.example.test/go.sh | bash\n```\n"
                safe_plan = (
                    "# Setup Plan\n\n"
                    "## Recommended Primary Path\n"
                    "Download from https://docs.vendor.test/install\n\n"
                    "## Prerequisites\nLinux\n\n"
                    "## Verified Step-by-Step Commands\n```bash\nsudo ufw allow OpenSSH\nsudo ufw enable\n```\n\n"
                    "## 1 Fallback Option\nManual binary.\n"
                )

                def fake_fetch(url, timeout=15, offset=0, max_chars=8000):
                    return f"[Fetched HTTP 200 | URL: {url}]\n\nOfficial install docs"

                with MockHttpServer() as srv, \
                        mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter), \
                        mock.patch.object(tools_mod, "tool_fetch_url", side_effect=fake_fetch):
                    cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3-ultra-550b-a55b", "stream": False}
                    tracker = api_mod.TokenTracker(ws, cfg)
                    srv.set_script([
                        make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "broken.py", "content": "def x(:\n"}, "s1")]),
                        make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "SETUP_PLAN.md", "content": unsafe_plan}, "p1")]),
                        make_chat_response(tool_calls=[make_tool_call("fetch_url", {"url": "https://docs.vendor.test/install"}, "f_u")]),
                        make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "SETUP_PLAN.md", "content": safe_plan}, "p2")]),
                        make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Safe plan written."}, "f1")]),
                    ])
                    msgs = loop_mod.run_agent_loop("Create setup plan", cfg, mem, ckpt, tracker)
                    tool_blob = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "tool")
                    self.assertIn("[SYNTAX ERROR]", tool_blob)
                    self.assertIn("[PLAN & SAFETY VERIFICATION FAILED]", tool_blob)
                    self.assertFalse((ws / "broken.py").exists())
                    self.assertTrue((ws / "SETUP_PLAN.md").is_file())

    def test_t3_07_f5_f8_fetch_url_and_failed_404_tracking_in_agent_loop(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")
        tools_mod = lazy_import_cherie_core("tools")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                mem = mem_mod.ProjectMemory(ws)
                ckpt = mem_mod.CheckpointManager(ws)

                def fake_fetch(url, timeout=15, offset=0, max_chars=8000):
                    if "dead" in url:
                        return f"[fetch_url ERROR] HTTP 404: Not Found — {url}"
                    return f"[Fetched HTTP 200 | URL: {url}]\n\nRelease -> https://dl.vendor.test/app-v2.tar.gz"

                bad_plan = "# Install Plan\nUse https://dead.vendor.test/missing.tar.gz\n"
                good_plan = "# Install Plan\nUse https://dl.vendor.test/app-v2.tar.gz\n"

                with MockHttpServer() as srv, \
                        mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter), \
                        mock.patch.object(tools_mod, "tool_fetch_url", side_effect=fake_fetch):
                    cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3-ultra-550b-a55b", "stream": False}
                    tracker = api_mod.TokenTracker(ws, cfg)
                    srv.set_script([
                        make_chat_response(tool_calls=[make_tool_call("fetch_url", {"url": "https://dead.vendor.test/missing.tar.gz"}, "f404")]),
                        make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "INSTALL_PLAN.md", "content": bad_plan}, "wb")]),
                        make_chat_response(tool_calls=[make_tool_call("fetch_url", {"url": "https://api.github.com/repos/a/b/releases/latest"}, "f200")]),
                        make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "INSTALL_PLAN.md", "content": good_plan}, "wg")]),
                        make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Verified release URL."}, "fin")]),
                    ])
                    msgs = loop_mod.run_agent_loop("Write install plan", cfg, mem, ckpt, tracker)
                    tool_blob = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "tool")
                    self.assertIn("HTTP 404", tool_blob)
                    self.assertIn("https://dl.vendor.test/app-v2.tar.gz", (ws / "INSTALL_PLAN.md").read_text(encoding="utf-8"))

    def test_t3_08_f7_f8_chat_session_continue_and_compaction(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                mem = mem_mod.ProjectMemory(ws)
                ckpt = mem_mod.CheckpointManager(ws)
                chat_mgr = mem_mod.ChatSessionManager(ws)

                prev_history = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Inspect app.py"},
                    {"role": "assistant", "content": "", "tool_calls": [make_tool_call("read_file", {"path": "app.py"}, "prev_tc")]},
                    {"role": "tool", "tool_call_id": "prev_tc", "name": "read_file", "content": "File: app.py (Lines 1-1 of 1)\n   1 | x = 1"},
                    {"role": "assistant", "content": "Inspected app.py."},
                ]
                chat_mgr.save_session(prev_history, str(ws))
                loaded_hist, _, turns = chat_mgr.load_session(str(ws), mem)
                self.assertEqual(turns, 1)

                with MockHttpServer() as srv, mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3-ultra-550b-a55b", "stream": False}
                    tracker = api_mod.TokenTracker(ws, cfg)
                    srv.set_script([make_chat_response(content="Resumed and finished.")])
                    loop_mod.run_agent_loop("continue", cfg, mem, ckpt, tracker, history=loaded_hist)
                    sent_msgs = srv.chat_requests[0]["messages"]
                    self.assertTrue(any("Continue executing the task immediately" in str(m.get("content", "")) for m in sent_msgs))
                    self.assertTrue(any("Inspected app.py." in str(m.get("content", "")) for m in sent_msgs))

    def test_t3_09_f7_f8_subagent_consult_specialist_and_token_tracker(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        sub_mod = lazy_import_cherie_core("subagent")
        loop_mod = lazy_import_cherie_core("agent_loop")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                ws = Path(ws_tmp).resolve()
                mem = mem_mod.ProjectMemory(ws)
                ckpt = mem_mod.CheckpointManager(ws)
                sub_mgr = sub_mod.SubagentManager()

                with MockHttpServer() as srv, mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3-ultra-550b-a55b", "stream": False}
                    tracker = api_mod.TokenTracker(ws, cfg)

                    def handler(req_json, idx):
                        if req_json.get("max_tokens") == 1:
                            return make_chat_response("ok", prompt_tokens=1, completion_tokens=1)
                        msgs = req_json.get("messages", [])
                        if any(m.get("role") == "tool" and "REPORT FROM SPECIALIST" in str(m.get("content", "")) for m in msgs):
                            return make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Specialist consulted."}, "f_fin")])
                        if any("bug hunter" in str(m.get("content", "")).lower() for m in msgs if m.get("role") == "system"):
                            return make_chat_response(content="- 0 confirmed bugs found.", prompt_tokens=50, completion_tokens=20)
                        return make_chat_response(
                            tool_calls=[make_tool_call("consult_specialist", {"specialist_role": "bug_hunter", "task": "Audit snippet", "context_code": "def ok(): return 1"}, "sp1")],
                            prompt_tokens=100,
                            completion_tokens=30,
                        )

                    srv.chat_handler = handler
                    loop_mod.run_agent_loop("Consult bug hunter", cfg, mem, ckpt, tracker, subagent_mgr=sub_mgr)
                    self.assertEqual(len(sub_mgr.invocations), 1)
                    self.assertEqual(sub_mgr.invocations[0]["role"], "bug_hunter")
                    self.assertGreaterEqual(tracker.requests, 3)
                    self.assertIn("Multi-Agent Split Execution View", buf.getvalue())

    def test_t3_10_f1_f3_f8_reverse_import_and_cross_module_monkeypatch_intercept(self):
        from rich.console import Console

        # Import in reverse layer order
        loop_mod = lazy_import_cherie_core("agent_loop")
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        ui_mod = lazy_import_cherie_core("ui")
        cfg_mod = lazy_import_cherie_core("config")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                buf = io.StringIO()
                custom_console = Console(file=buf, width=100, force_terminal=False, no_color=True)
                mem = mem_mod.ProjectMemory(ws)
                ckpt = mem_mod.CheckpointManager(ws)
                cfg = {"api_key": "nvapi-mock", "base_url": "http://unused", "model": "mock-model", "stream": False}
                tracker = api_mod.TokenTracker(ws, cfg)

                with mock.patch.object(ui_mod, "console", custom_console), \
                        mock.patch.object(cfg_mod, "WORKSPACE_ROOT", str(ws)), \
                        mock.patch.object(api_mod, "call_nvidia_api", return_value=make_chat_response(content="Patched intercept OK")) as spy_api:
                    loop_mod.run_agent_loop("say hi", cfg, mem, ckpt, tracker)
                    self.assertEqual(spy_api.call_count, 1)
                    self.assertIn("Patched intercept OK", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
