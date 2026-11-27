import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from helpers import (
    MockHttpServer,
    REPO_ROOT,
    lazy_import_cherie_core,
    make_chat_response,
    make_tool_call,
    patch_cherie_runtime,
)


class TestF8ApiLoopAndR3(unittest.TestCase):
    """F8: Rate limiter, TokenTracker, model routing, HTTP/SSE API, run_agent_loop, and R3 existing suite."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f8_t1_rate_limiter_and_token_tracker_persistence(self):
        api_mod = lazy_import_cherie_core("api")
        limiter = api_mod.SlidingWindowRateLimiter(max_rpm=5, min_interval=0.01)
        limiter.acquire()
        limiter.record_done()
        used, max_rpm = limiter.get_status()
        self.assertEqual(used, 1)
        self.assertEqual(max_rpm, 5)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                cfg = {
                    "model": "nvidia/nemotron-3-ultra-550b-a55b",
                    "api_key": "nvapi-1234567890abcdef",
                }
                tracker = api_mod.TokenTracker(ws_tmp, cfg)
                tracker.add({"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}, elapsed=1.0, reasoning_text="thinking")
                self.assertEqual(tracker.total_tokens, 1500)
                self.assertEqual(tracker.last_context_tokens, 1500)
                self.assertGreater(tracker.reasoning_tokens, 0)
                self.assertGreater(tracker.estimate_cost(), 0.0)
                tracker.finalize()

                self.assertTrue(tracker.project_usage_file.is_file())
                self.assertTrue(tracker.account_usage_file.is_file())
                proj_json = json.loads(tracker.project_usage_file.read_text(encoding="utf-8"))
                self.assertEqual(proj_json["total_tokens"], 1500)
                self.assertEqual(proj_json["sessions_count"], 1)

    def test_f8_t1_model_classification_and_endpoint_cache_routing(self):
        api_mod = lazy_import_cherie_core("api")
        self.assertEqual(api_mod.classify_model_dynamically("nvidia/nemotron-3-ultra-550b-a55b")["category"], "Flagship Frontier")
        self.assertEqual(api_mod.classify_model_dynamically("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")["category"], "Reasoning & Logic")
        self.assertEqual(api_mod.classify_model_dynamically("nvidia/nemotron-3.5-bolt-e4b")["category"], "Fast Execution")
        self.assertEqual(api_mod.classify_model_dynamically("nvidia/nemotron-3.5-super-vl-120b-a12b")["category"], "Vision & Multimodal")
        self.assertEqual(api_mod.classify_model_dynamically("mistralai/codestral-22b")["category"], "Specialized Code")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                with MockHttpServer() as srv:
                    cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3-ultra-550b-a55b"}
                    m_file, h_file = api_mod._get_endpoint_cache_files(cfg)
                    m_file2, _ = api_mod._get_endpoint_cache_files({"base_url": "http://127.0.0.1:9999/v1"})
                    self.assertNotEqual(m_file, m_file2)

                    models = api_mod.fetch_nvidia_models(cfg, force_refresh=True)
                    self.assertIn("nvidia/nemotron-3.5-bolt-e4b", models)
                    self.assertTrue(m_file.is_file())

                    roster = api_mod.get_dynamic_specialist_roster(cfg)
                    self.assertTrue(h_file.is_file())
                    self.assertEqual(set(roster.keys()), {"bug_hunter", "reasoning_engine", "coding_flagship", "fast_executor", "system_architect"})
                    self.assertEqual(api_mod.resolve_model_alias("bolt", cfg), "nvidia/nemotron-3.5-bolt-e4b")

    def test_f8_t1_call_nvidia_api_and_stream_against_local_http_server(self):
        api_mod = lazy_import_cherie_core("api")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                with mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    with MockHttpServer() as srv:
                        cfg = {
                            "api_key": "nvapi-mock",
                            "base_url": srv.v1_url,
                            "model": "nvidia/nemotron-3-ultra-550b-a55b",
                        }
                        srv.set_script([
                            make_chat_response(content="Hello JSON", prompt_tokens=10, completion_tokens=5),
                            {
                                "sse": [
                                    {"choices": [{"index": 0, "delta": {"reasoning_content": "hmm "}}]},
                                    {"choices": [{"index": 0, "delta": {"content": "Hello "}}]},
                                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "tc_1", "function": {"name": "read_file", "arguments": '{"path":'}}]}}]},
                                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a.py"}'}}]}, "finish_reason": "tool_calls"}]},
                                    {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}},
                                ]
                            },
                        ])
                        resp = api_mod.call_nvidia_api([{"role": "user", "content": "hi"}], cfg, allow_failover=False)
                        self.assertEqual(resp["choices"][0]["message"]["content"], "Hello JSON")

                        events = list(api_mod.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))
                        types = [e["type"] for e in events]
                        self.assertIn("reasoning", types)
                        self.assertIn("content", types)
                        done_ev = events[-1]
                        self.assertEqual(done_ev["type"], "done")
                        self.assertEqual(done_ev["tool_calls"][0]["function"]["name"], "read_file")
                        self.assertEqual(json.loads(done_ev["tool_calls"][0]["function"]["arguments"]), {"path": "a.py"})
                        self.assertEqual(done_ev["usage"]["total_tokens"], 30)

    def test_f8_t1_build_system_prompt_and_run_agent_loop_tool_cycle(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
                (ws / "test_calc.py").write_text(
                    "import unittest\nfrom calc import add\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
                    encoding="utf-8",
                )
                mem = mem_mod.ProjectMemory(ws)
                mem.add_fact("Keep functions pure")
                prompt = loop_mod.build_system_prompt(mem)
                self.assertIn(str(ws), prompt)
                self.assertIn("Keep functions pure", prompt)

                ckpt = mem_mod.CheckpointManager(ws)
                with MockHttpServer() as srv, mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    cfg = {
                        "api_key": "nvapi-mock",
                        "base_url": srv.v1_url,
                        "model": "nvidia/nemotron-3-ultra-550b-a55b",
                        "stream": False,
                        "show_thinking": False,
                    }
                    tracker = api_mod.TokenTracker(ws, cfg)
                    srv.set_script([
                        make_chat_response(tool_calls=[make_tool_call("read_file", {"path": "calc.py"}, "c1")]),
                        make_chat_response(tool_calls=[make_tool_call("edit_file", {"path": "calc.py", "target": "return a - b", "replacement": "return a + b"}, "c2")]),
                        make_chat_response(tool_calls=[make_tool_call("run_command", {"command": f"{sys.executable} -m unittest test_calc.py"}, "c3")]),
                        make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Fixed calc.add and verified tests."}, "c4")]),
                    ])
                    msgs = loop_mod.run_agent_loop("Fix add in calc.py", cfg, mem, ckpt, tracker)
                    self.assertIn("return a + b", (ws / "calc.py").read_text(encoding="utf-8"))
                    self.assertEqual(len(srv.chat_requests), 4)
                    self.assertTrue(any("Fixed calc.add" in t["summary"] for t in mem.data["completed_tasks"]))
                    self.assertGreater(len(msgs), 4)

    def test_f8_t1_r3_existing_43_tests_pass(self):
        with tempfile.TemporaryDirectory(prefix="cherie_r3_home_") as fake_home:
            env = os.environ.copy()
            env["HOME"] = fake_home
            env.pop("PYTHONPATH", None)
            res = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            combined = res.stdout + "\n" + res.stderr
            self.assertEqual(res.returncode, 0, msg=combined)
            self.assertIn("Ran 43 tests", combined)
            self.assertIn("OK", combined)

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f8_t2_rate_limiter_429_cooldown_and_window_expiry(self):
        api_mod = lazy_import_cherie_core("api")
        limiter = api_mod.SlidingWindowRateLimiter(max_rpm=4, min_interval=0.0)
        limiter.window = 0.2
        limiter.timestamps = [time.time() - 0.5, time.time() - 0.4]
        used, _ = limiter.get_status()
        self.assertEqual(used, 0)

        limiter.record_429(0.05)
        used_after_429, max_rpm = limiter.get_status()
        self.assertEqual(used_after_429, max_rpm)
        self.assertGreater(limiter.last_call_end, time.time())

    def test_f8_t2_api_404_failover_and_429_retry_on_local_server(self):
        api_mod = lazy_import_cherie_core("api")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                with mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    with MockHttpServer() as srv:
                        # Include integrate.api.nvidia.com in path so allow_failover activates while hitting localhost
                        cfg = {
                            "api_key": "nvapi-mock",
                            "base_url": f"{srv.base_url}/integrate.api.nvidia.com/v1",
                            "model": "broken/primary-model",
                        }
                        # First call: 404 on broken/primary-model -> failover to fallback -> 429 Retry-After:0 -> 200 OK
                        srv.set_script([
                            {"status": 404, "body": "Model not found"},
                            {"status": 429, "body": "Rate limited", "headers": {"Retry-After": "0"}},
                            make_chat_response(content="Recovered via failover!"),
                        ])
                        resp = api_mod.call_nvidia_api([{"role": "user", "content": "hi"}], cfg, allow_failover=True)
                        self.assertEqual(resp["choices"][0]["message"]["content"], "Recovered via failover!")
                        self.assertEqual(srv.chat_requests[0]["model"], "broken/primary-model")
                        self.assertNotEqual(srv.chat_requests[1]["model"], "broken/primary-model")

                        _, h_file = api_mod._get_endpoint_cache_files(cfg)
                        health_data = json.loads(h_file.read_text(encoding="utf-8"))
                        by_id = {m["id"]: m for m in health_data}
                        self.assertEqual(by_id["broken/primary-model"]["status"], "DOWN")

    def test_f8_t2_stream_400_stream_options_fallback_and_error_record_done(self):
        api_mod = lazy_import_cherie_core("api")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                with mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    with MockHttpServer() as srv:
                        cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3.5-bolt-e4b"}
                        srv.set_script([
                            {"status": 400, "body": "Unknown field stream_options"},
                            {"sse": [{"choices": [{"index": 0, "delta": {"content": "streamed ok"}, "finish_reason": "stop"}]}]},
                        ])
                        evs = list(api_mod.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))
                        self.assertEqual(evs[0]["text"], "streamed ok")
                        self.assertIn("stream_options", srv.chat_requests[0])
                        self.assertNotIn("stream_options", srv.chat_requests[1])

                        # Error path must still call record_done() in finally:
                        srv.set_script([{"status": 500, "body": "server exploded"}])
                        with mock.patch.object(fast_limiter, "record_done", wraps=fast_limiter.record_done) as spy_done:
                            with self.assertRaises(Exception):
                                list(api_mod.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))
                            self.assertEqual(spy_done.call_count, 1)

    def test_f8_t2_loop_circuit_breaker_read_before_edit_dev_gate_and_max_iters(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")
        fast_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=100, min_interval=0.0)

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / "target.py").write_text("x = 1\n", encoding="utf-8")
                mem = mem_mod.ProjectMemory(ws)
                ckpt = mem_mod.CheckpointManager(ws)

                with MockHttpServer() as srv, mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fast_limiter):
                    cfg = {"api_key": "nvapi-mock", "base_url": srv.v1_url, "model": "nvidia/nemotron-3-ultra-550b-a55b", "stream": False}
                    tracker = api_mod.TokenTracker(ws, cfg)
                    srv.set_script([
                        # 1. Blind edit_file -> blocked by [READ BEFORE EDIT]
                        make_chat_response(tool_calls=[make_tool_call("edit_file", {"path": "target.py", "target": "x = 1", "replacement": "x = 2"}, "e1")]),
                        # 2. First search_files
                        make_chat_response(tool_calls=[make_tool_call("search_files", {"query": "x = 1"}, "s1")]),
                        # 3. Duplicate search_files -> blocked by [CIRCUIT BREAKER ACTIVATED]
                        make_chat_response(tool_calls=[make_tool_call("search_files", {"query": "x = 1"}, "s2")]),
                        # 4. Read + Edit -> marks dirty_code_files
                        make_chat_response(tool_calls=[
                            make_tool_call("read_file", {"path": "target.py"}, "r1"),
                            make_tool_call("edit_file", {"path": "target.py", "target": "x = 1", "replacement": "x = 2"}, "e2"),
                        ]),
                        # 5. Premature finish_task -> blocked by [DEV VERIFICATION GATE]
                        make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "done"}, "f1")]),
                        # 6. Extra turn (cut off at max_iterations=5)
                        make_chat_response(content="unreachable"),
                    ])
                    msgs = loop_mod.run_agent_loop("Edit target.py", cfg, mem, ckpt, tracker, max_iterations=5)
                    tool_outputs = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "tool")
                    self.assertIn("[READ BEFORE EDIT]", tool_outputs)
                    self.assertIn("[CIRCUIT BREAKER ACTIVATED]", tool_outputs)
                    self.assertIn("[DEV VERIFICATION GATE]", tool_outputs)
                    self.assertEqual(len(srv.chat_requests), 5)

    def test_f8_t2_r3_tests_isolated_no_real_home_or_network_mutation(self):
        def _snapshot_repo_cherie():
            cdir = REPO_ROOT / ".cherie"
            if not cdir.exists():
                return None
            return sorted(
                (str(p.relative_to(cdir)), p.stat().st_mtime_ns, p.stat().st_size)
                for p in cdir.rglob("*")
                if p.is_file()
            )

        def _git_status():
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=15,
            ).stdout

        before_cherie = _snapshot_repo_cherie()
        before_git = _git_status()

        with tempfile.TemporaryDirectory() as fake_home:
            env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": fake_home}
            res = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            combined = res.stdout + "\n" + res.stderr
            self.assertEqual(res.returncode, 0, msg=combined)
            self.assertIn("Ran 43 tests", combined)
            # TokenTracker.finalize() in tests/test_*.py writes to config.CONFIG_DIR/account_usage.json
            # (hence isolating HOME is required), while config.json and other user config files must not be created.
            self.assertFalse((Path(fake_home) / ".config" / "cherie" / "config.json").exists())
            rel_files = sorted(
                str(p.relative_to(fake_home))
                for p in Path(fake_home).rglob("*")
                if p.is_file()
            )
            self.assertTrue(
                set(rel_files).issubset({".config/cherie/account_usage.json"}),
                msg=f"Unexpected files written under fake HOME: {rel_files}",
            )

        self.assertEqual(_snapshot_repo_cherie(), before_cherie, "Existing tests mutated REPO_ROOT/.cherie")
        self.assertEqual(_git_status(), before_git, "Existing tests dirtied git working tree")


if __name__ == "__main__":
    unittest.main()
