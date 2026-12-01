import io
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import agent_loop, api, config, memory, ui


class _FakeSSEResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class StreamingTests(unittest.TestCase):
    def test_stream_parses_reasoning_content_tool_calls_and_empty_choices(self):
        sse_lines = [
            b'data: {"choices": [{"delta": {"reasoning_content": "Checking db..."}}]}\n',
            b'data: {"choices": [{"delta": {"content": "Hello "}}]}\n',
            b'data: {"choices": [{"delta": {"content": "world!"}}]}\n',
            b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tc_1", "function": {"name": "read_", "arguments": "{\\"path\\":"}}]}}]}\n',
            b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": " \\"db.py\\"}"}}]}}], "finish_reason": "tool_calls"}\n',
            b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}\n',
            b'data: [DONE]\n',
        ]
        fake_resp = _FakeSSEResp(b"".join(sse_lines))
        cfg = {"api_key": "nvapi-test", "base_url": "https://integrate.api.nvidia.com/v1", "model": "nvidia/nemotron-3-ultra-550b-a55b"}

        with mock.patch("urllib.request.urlopen", return_value=fake_resp), \
             mock.patch.object(api, "record_model_runtime_health"):
            events = list(api.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))

        reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
        content = "".join(e["text"] for e in events if e["type"] == "content")
        done = [e for e in events if e["type"] == "done"][0]

        self.assertEqual(reasoning, "Checking db...")
        self.assertEqual(content, "Hello world!")
        self.assertEqual(done["usage"]["total_tokens"], 15)
        self.assertEqual(done["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(done["tool_calls"][0]["function"]["arguments"], '{"path": "db.py"}')

    def test_run_agent_loop_humanized_live_streaming_with_markdown(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            events = [
                {"type": "reasoning", "text": "Formatting response..."},
                {"type": "content", "text": "<think>hidden</think>**Hello** "},
                {"type": "content", "text": "from `Cherie`!"},
                {"type": "done", "finish_reason": "stop", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}},
            ]
            cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=True, show_thinking=True, compact_mode=False)
            mem = memory.ProjectMemory(root)
            ckpt = memory.CheckpointManager(str(root))
            trk = api.TokenTracker(str(root), cfg)
            with mock.patch.object(api, "call_nvidia_api_stream", return_value=iter(events)):
                msgs = agent_loop.run_agent_loop("hi", cfg, mem, ckpt, trk, max_iterations=2)
            self.assertEqual(msgs[-1]["role"], "assistant")
            self.assertIn("**Hello** from `Cherie`!", msgs[-1]["content"])

    def test_live_streaming_hides_xml_tool_call_and_respects_compact_mode(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "hello.txt").write_text("hi", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            config.WORKSPACE_ROOT = str(root)
            try:
                turn1_events = [
                    {"type": "reasoning", "text": "Line 1\nLine 2\nLine 3"},
                    {"type": "content", "text": "Checking files... <tool_call>\n<function=list_directory>"},
                    {"type": "content", "text": "\n<parameter=path>.</parameter>\n</function>\n</tool_call>"},
                    {"type": "done", "finish_reason": "stop", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}},
                ]
                turn2_events = [
                    {"type": "content", "text": "Found `hello.txt`."},
                    {"type": "done", "finish_reason": "stop", "tool_calls": None, "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20}},
                ]
                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=True, show_thinking=True, compact_mode=True)
                mem = memory.ProjectMemory(root)
                ckpt = memory.CheckpointManager(str(root))
                trk = api.TokenTracker(str(root), cfg)
                buf = io.StringIO()
                test_console = ui.Console(file=buf, force_terminal=False, width=100)
                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(api, "call_nvidia_api_stream", side_effect=[iter(turn1_events), iter(turn2_events)]):
                    msgs = agent_loop.run_agent_loop("list", cfg, mem, ckpt, trk, max_iterations=4)
                rendered = buf.getvalue()
                self.assertNotIn("<tool_call>", rendered)
                self.assertNotIn("<function=list_directory>", rendered)
                self.assertIn("Thought (3 lines)", rendered)
                self.assertIn("Found hello.txt.", rendered)
                self.assertEqual(msgs[-1]["content"], "Found `hello.txt`.")
            finally:
                config.WORKSPACE_ROOT = old_ws

    def test_themes_have_complete_prompt_toolkit_keys(self):
        for name, theme in ui.THEMES.items():
            self.assertIn(name, ui.THEME_DESCRIPTIONS)
            for key in ("primary", "secondary", "accent", "success", "warn", "error", "muted", "toolbar_bg", "menu_bg"):
                self.assertIn(key, theme, f"Theme {name} missing {key}")

    def test_tall_live_stream_prints_final_reply_once_and_tracks_active_ctx(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            lines = ["Summary intro line."] + [f"- Update item {i}" for i in range(40)]
            events = [{"type": "reasoning", "text": "Synthesizing updates..."}]
            for ln in lines:
                events.append({"type": "content", "text": ln + "\n"})
            events.append({"type": "done", "finish_reason": "stop", "tool_calls": None, "usage": {"prompt_tokens": 12000, "completion_tokens": 500, "total_tokens": 12500}})

            cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=True, show_thinking=True, compact_mode=False)
            mem = memory.ProjectMemory(root)
            ckpt = memory.CheckpointManager(str(root))
            trk = api.TokenTracker(str(root), cfg)
            trk.add({"prompt_tokens": 500000, "completion_tokens": 10000, "total_tokens": 510000}, 1.0)

            buf = io.StringIO()
            test_console = ui.Console(file=buf, force_terminal=False, width=100, height=12)
            with mock.patch.object(ui, "console", test_console), \
                 mock.patch.object(api, "call_nvidia_api_stream", return_value=iter(events)):
                agent_loop.run_agent_loop("summarize", cfg, mem, ckpt, trk, max_iterations=2)

            rendered = buf.getvalue()
            self.assertEqual(rendered.count("● Cherie"), 1)
            self.assertEqual(rendered.count("Summary intro line."), 1)
            self.assertEqual(trk.last_context_tokens, 12500)
            self.assertEqual(ui._get_active_context_tokens(trk), 12500)

    def test_stream_calls_rate_limiter_acquire_and_record_done_once(self):
        import urllib.error
        sse_lines = [
            b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n',
            b'data: [DONE]\n',
        ]
        cfg = {"api_key": "nvapi-test", "base_url": "https://integrate.api.nvidia.com/v1", "model": "nvidia/nemotron-3-ultra-550b-a55b"}

        with mock.patch("urllib.request.urlopen", return_value=_FakeSSEResp(b"".join(sse_lines))), \
             mock.patch.object(api, "record_model_runtime_health"), \
             mock.patch.object(api.NVIDIA_RATE_LIMITER, "acquire") as mock_acq, \
             mock.patch.object(api.NVIDIA_RATE_LIMITER, "record_done") as mock_done:
            events = list(api.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))

        self.assertTrue(any(e["type"] == "done" for e in events))
        mock_acq.assert_called_once()
        mock_done.assert_called_once()

        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")), \
             mock.patch.object(api, "record_model_runtime_health"), \
             mock.patch.object(api.NVIDIA_RATE_LIMITER, "acquire") as mock_acq_err, \
             mock.patch.object(api.NVIDIA_RATE_LIMITER, "record_done") as mock_done_err:
            with self.assertRaises(Exception):
                list(api.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))

        mock_acq_err.assert_called_once()
        mock_done_err.assert_called_once()

    def test_sliding_window_rate_limiter_counts_requests_and_done(self):
        limiter = api.SlidingWindowRateLimiter(max_rpm=38, min_interval=0.0)
        for _ in range(3):
            limiter.acquire()
            limiter.record_done()

        used, max_rpm = limiter.get_status()
        self.assertEqual(used, 3)
        self.assertEqual(max_rpm, 38)
        self.assertEqual(len(limiter.timestamps), 3)
        self.assertGreater(limiter.last_call_end, 0.0)

    def test_stream_failover_on_503_and_rate_limiter_counts(self):
        import json
        import tempfile
        import urllib.error
        sse_ok = _FakeSSEResp(b"".join([
            b'data: {"choices": [{"delta": {"content": "Fallback ok"}}]}\n',
            b'data: [DONE]\n',
        ]))
        sent_models = []

        def fake_urlopen(req, timeout=120):
            body = json.loads(req.data.decode("utf-8"))
            sent_models.append(body["model"])
            if len(sent_models) == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"overloaded")
                )
            return sse_ok

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "api_key": "nvapi-test",
                "base_url": "https://integrate.api.nvidia.com/v1",
                "model": "primary/broken-model",
            }
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(api, "_get_endpoint_cache_files", return_value=(Path(tmpdir) / "c.json", Path(tmpdir) / "h.json")), \
                 mock.patch.object(api, "record_model_runtime_health") as mock_health, \
                 mock.patch.object(api.NVIDIA_RATE_LIMITER, "acquire") as mock_acq, \
                 mock.patch.object(api.NVIDIA_RATE_LIMITER, "record_done") as mock_done:
                events = list(api.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))

        self.assertEqual(len(sent_models), 2)
        self.assertEqual(sent_models[0], "primary/broken-model")
        self.assertNotEqual(sent_models[1], "primary/broken-model")
        content = "".join(e["text"] for e in events if e["type"] == "content")
        self.assertEqual(content, "Fallback ok")
        self.assertEqual(mock_acq.call_count, 2)
        self.assertEqual(mock_done.call_count, 2)
        mock_health.assert_any_call(cfg, "primary/broken-model", "DOWN", error="HTTP 503")

    def test_stream_failover_after_429_retries_preserves_rate_limiter_counts(self):
        import json
        import tempfile
        import urllib.error
        sse_ok = _FakeSSEResp(b"".join([
            b'data: {"choices": [{"delta": {"content": "Recovered after 429"}}]}\n',
            b'data: [DONE]\n',
        ]))
        sent_models = []

        def fake_urlopen(req, timeout=120):
            body = json.loads(req.data.decode("utf-8"))
            sent_models.append(body["model"])
            if len(sent_models) <= 2:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO(b"rate limit")
                )
            return sse_ok

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "api_key": "nvapi-test",
                "base_url": "https://integrate.api.nvidia.com/v1",
                "model": "primary/throttled-model",
            }
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                 mock.patch("time.sleep"), \
                 mock.patch.object(api, "_get_endpoint_cache_files", return_value=(Path(tmpdir) / "c.json", Path(tmpdir) / "h.json")), \
                 mock.patch.object(api, "record_model_runtime_health"), \
                 mock.patch.object(api.NVIDIA_RATE_LIMITER, "acquire") as mock_acq, \
                 mock.patch.object(api.NVIDIA_RATE_LIMITER, "record_429") as mock_429, \
                 mock.patch.object(api.NVIDIA_RATE_LIMITER, "record_done") as mock_done:
                events = list(api.call_nvidia_api_stream(
                    [{"role": "user", "content": "hi"}], cfg, max_retries=2
                ))

        self.assertEqual(sent_models[:2], ["primary/throttled-model", "primary/throttled-model"])
        self.assertNotEqual(sent_models[2], "primary/throttled-model")
        content = "".join(e["text"] for e in events if e["type"] == "content")
        self.assertEqual(content, "Recovered after 429")
        self.assertEqual(mock_429.call_count, 2)
        self.assertEqual(mock_acq.call_count, 3)
        self.assertEqual(mock_done.call_count, 3)


if __name__ == "__main__":
    unittest.main()
