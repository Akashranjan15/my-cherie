import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import agent_loop, api, config, memory, tools, ui


class ParallelToolExecutionTests(unittest.TestCase):
    def test_tool_classification_constants_and_grouping(self):
        expected_parallel = {
            "read_file",
            "list_directory",
            "search_files",
            "find_files",
            "web_search",
            "fetch_url",
            "git_log",
            "list_processes",
            "read_env_file",
            "inspect_image",
        }
        expected_sequential = {
            "write_file",
            "edit_file",
            "delete_file",
            "move_file",
            "run_command",
            "patch_file",
        }
        self.assertEqual(set(agent_loop.PARALLEL_SAFE_TOOLS), expected_parallel)
        self.assertTrue(expected_sequential.issubset(agent_loop.SEQUENTIAL_TOOLS))
        self.assertEqual(expected_parallel & expected_sequential, set())

        calls = [
            {"id": "1", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
            {"id": "2", "function": {"name": "read_file", "arguments": '{"path":"b.py"}'}},
            {"id": "3", "function": {"name": "write_file", "arguments": '{"path":"c.py","content":"x=1"}'}},
            {"id": "4", "function": {"name": "list_directory", "arguments": '{"path":"."}'}},
        ]
        segs = agent_loop._group_tool_call_segments(calls)
        self.assertEqual(len(segs), 3)
        self.assertTrue(segs[0][0])
        self.assertEqual([e[2] for e in segs[0][1]], ["1", "2"])
        self.assertFalse(segs[1][0])
        self.assertEqual([e[2] for e in segs[1][1]], ["3"])
        self.assertTrue(segs[2][0])
        self.assertEqual([e[2] for e in segs[2][1]], ["4"])

    def test_two_read_file_calls_execute_concurrently_and_preserve_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            (root / "b.txt").write_text("beta", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            config.WORKSPACE_ROOT = str(root)
            try:
                delay = 0.20
                active_threads = []
                lock = threading.Lock()
                max_concurrent = 0
                current_concurrent = 0

                def slow_read_file(path, start_line=1, max_lines=200):
                    nonlocal max_concurrent, current_concurrent
                    with lock:
                        current_concurrent += 1
                        max_concurrent = max(max_concurrent, current_concurrent)
                        active_threads.append(threading.current_thread().ident)
                    try:
                        time.sleep(delay)
                        text = (root / path).read_text(encoding="utf-8")
                        return f"File: {path} (Lines 1-1 of 1)\n1 | {text}"
                    finally:
                        with lock:
                            current_concurrent -= 1

                turn1 = {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})}},
                                {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "b.txt"})}},
                            ],
                        }
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
                turn2 = {
                    "choices": [{"message": {"role": "assistant", "content": "Read both files."}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                }

                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, show_thinking=False)
                mem = memory.ProjectMemory(root)
                ckpt = memory.CheckpointManager(str(root))
                trk = api.TokenTracker(str(root), cfg)
                test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

                t_start = time.monotonic()
                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(tools, "tool_read_file", side_effect=slow_read_file), \
                     mock.patch.object(api, "call_nvidia_api", side_effect=[turn1, turn2]):
                    msgs = agent_loop.run_agent_loop("read both", cfg, mem, ckpt, trk, max_iterations=4)
                elapsed = time.monotonic() - t_start

                # Two 0.20s calls in parallel must finish well below sequential 0.40s
                self.assertGreaterEqual(max_concurrent, 2)
                self.assertLess(elapsed, delay * 1.75)

                tool_msgs = [m for m in msgs if m.get("role") == "tool"]
                self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["call_a", "call_b"])
                self.assertIn("alpha", tool_msgs[0]["content"])
                self.assertIn("beta", tool_msgs[1]["content"])
            finally:
                config.WORKSPACE_ROOT = old_ws

    def test_mixed_parallel_reads_and_sequential_writes_preserve_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "f1.py").write_text("x = 1\n", encoding="utf-8")
            (root / "f2.py").write_text("y = 2\n", encoding="utf-8")
            old_ws = config.WORKSPACE_ROOT
            config.WORKSPACE_ROOT = str(root)
            try:
                exec_events = []
                lock = threading.Lock()

                orig_read = tools.tool_read_file
                orig_write = tools.tool_write_file

                def tracked_read(path, start_line=1, max_lines=200):
                    with lock:
                        exec_events.append(("read_start", path))
                    time.sleep(0.05)
                    res = orig_read(path, start_line, max_lines)
                    with lock:
                        exec_events.append(("read_end", path))
                    return res

                def tracked_write(path, content, checkpoint_mgr=None):
                    with lock:
                        exec_events.append(("write", path))
                    return orig_write(path, content, checkpoint_mgr=checkpoint_mgr)

                turn1 = {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "f1.py"})}},
                                {"id": "tc2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "f2.py"})}},
                                {"id": "tc3", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "out.py", "content": "z = 3\n"})}},
                                {"id": "tc4", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "out2.py", "content": "w = 4\n"})}},
                            ],
                        }
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
                turn2 = {
                    "choices": [{"message": {"role": "assistant", "content": "Done."}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                }

                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, show_thinking=False)
                mem = memory.ProjectMemory(root)
                ckpt = memory.CheckpointManager(str(root))
                trk = api.TokenTracker(str(root), cfg)
                test_console = ui.Console(file=io.StringIO(), force_terminal=False, width=100)

                with mock.patch.object(ui, "console", test_console), \
                     mock.patch.object(tools, "tool_read_file", side_effect=tracked_read), \
                     mock.patch.object(tools, "tool_write_file", side_effect=tracked_write), \
                     mock.patch.object(api, "call_nvidia_api", side_effect=[turn1, turn2]):
                    msgs = agent_loop.run_agent_loop("read then write", cfg, mem, ckpt, trk, max_iterations=4)

                tool_msgs = [m for m in msgs if m.get("role") == "tool"]
                self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["tc1", "tc2", "tc3", "tc4"])
                # Writes must happen strictly after parallel reads finish and in sequential order
                write_indices = [i for i, ev in enumerate(exec_events) if ev[0] == "write"]
                read_end_indices = [i for i, ev in enumerate(exec_events) if ev[0] == "read_end"]
                self.assertEqual(len(write_indices), 2)
                self.assertGreater(min(write_indices), max(read_end_indices))
                self.assertEqual(exec_events[write_indices[0]][1], "out.py")
                self.assertEqual(exec_events[write_indices[1]][1], "out2.py")
            finally:
                config.WORKSPACE_ROOT = old_ws


if __name__ == "__main__":
    unittest.main()
