import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import config, memory, ui, utils


class _StubTracker:
    def __init__(self, last_context_tokens=0):
        self.last_context_tokens = last_context_tokens
        self.total_tokens = last_context_tokens


class ContextManagerTests(unittest.TestCase):
    def test_default_and_per_model_thresholds(self):
        # Unknown/no model uses defaults 55K / 80K / 90K
        default_mgr = utils.ContextManager()
        self.assertEqual(default_mgr.soft_limit, 55000)
        self.assertEqual(default_mgr.hard_limit, 80000)
        self.assertEqual(default_mgr.max_limit, 90000)

        # Known 32K model
        bolt_mgr = utils.ContextManager({"model": "nvidia/nemotron-3.5-bolt-e4b"})
        self.assertEqual(bolt_mgr.max_limit, 32000)
        self.assertLess(bolt_mgr.soft_limit, bolt_mgr.hard_limit)
        self.assertLess(bolt_mgr.hard_limit, bolt_mgr.max_limit)

        # Known 128K model
        ultra_mgr = utils.ContextManager({"model": "nvidia/nemotron-3-ultra-550b-a55b"})
        self.assertEqual(ultra_mgr.max_limit, 128000)

        # Custom per-model config override (both int and dict forms)
        custom_cfg = {
            "model": "custom/small-32k",
            "context_limits": {
                "custom/small-32k": {"soft_limit": 1000, "hard_limit": 2000, "max_limit": 3000},
                "custom/int-64k": 64000,
            },
        }
        custom_mgr = utils.ContextManager(custom_cfg)
        self.assertEqual((custom_mgr.soft_limit, custom_mgr.hard_limit, custom_mgr.max_limit), (1000, 2000, 3000))

        int_mgr = utils.ContextManager(custom_cfg, model="custom/int-64k")
        self.assertEqual(int_mgr.max_limit, 64000)
        self.assertLess(int_mgr.soft_limit, int_mgr.hard_limit)

    def test_check_and_compact_applies_soft_hard_and_max_tiers(self):
        read_files = {"big.py"}
        sig_counts = {("read_file", '{"path": "big.py"}'): 1}
        mgr = utils.ContextManager(
            soft_limit=100,
            hard_limit=5000,
            max_limit=9000,
            max_messages=40,
            session_read_files=read_files,
            call_signature_counts=sig_counts,
        )

        big_tool_body = "File: big.py (Lines 1-100 of 100)\n" + ("x" * 1600)
        msgs = [{"role": "system", "content": "sys"}]
        msgs.append({"role": "user", "content": "start"})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"big.py"}'}}]})
        msgs.append({"role": "tool", "tool_call_id": "t1", "name": "read_file", "content": big_tool_body})
        for i in range(10):
            msgs.append({"role": "user", "content": f"u{i}"})
            msgs.append({"role": "assistant", "content": f"a{i}"})

        # Soft limit (> 100 tokens) prunes bulky old tool output while keeping message count
        soft_out = mgr.check_and_compact(msgs)
        self.assertEqual(len(soft_out), len(msgs))
        self.assertIn("[Context compacted:", soft_out[3]["content"])
        self.assertNotIn("big.py", read_files)
        self.assertEqual(sig_counts, {})

        # Hard limit (> hard_limit and > 21 messages) runs compact_messages(keep=20)
        hard_mgr = utils.ContextManager(soft_limit=50, hard_limit=200, max_limit=999999)
        many_msgs = [{"role": "system", "content": "sys"}] + [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "m" * 60}
            for i in range(30)
        ]
        hard_out = hard_mgr.check_and_compact(many_msgs)
        self.assertLess(len(hard_out), len(many_msgs))
        self.assertEqual(len(hard_out), 22)  # sys + compaction note + 20 kept

        # Max limit (> max_limit) triggers emergency truncation (keep=12)
        max_mgr = utils.ContextManager(soft_limit=50, hard_limit=100, max_limit=200)
        max_out = max_mgr.check_and_compact(many_msgs)
        self.assertEqual(len(max_out), 14)  # sys + compaction note + 12 kept

    def test_load_config_merges_per_model_context_limits(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_dir = Path(tmpdir)
            cfg_path = cfg_dir / "config.json"
            cfg_path.write_text(json.dumps({"context_limits": {"custom/tiny": 16000}}), encoding="utf-8")
            old_dir, old_path = config.CONFIG_DIR, config.CONFIG_PATH
            try:
                config.CONFIG_DIR = cfg_dir
                config.CONFIG_PATH = cfg_path
                loaded = config.load_config()
                self.assertIn("custom/tiny", loaded["context_limits"])
                self.assertIn("nvidia/nemotron-3.5-bolt-e4b", loaded["context_limits"])
                self.assertEqual(config.get_model_context_limits(loaded, "custom/tiny")["max_limit"], 16000)
            finally:
                config.CONFIG_DIR = old_dir
                config.CONFIG_PATH = old_path

    def test_render_status_bar_reflects_actual_model_context_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = memory.ProjectMemory(tmpdir)
            tracker = _StubTracker(last_context_tokens=16000)

            cfg_32k = dict(config.DEFAULT_CONFIG, model="nvidia/nemotron-3.5-bolt-e4b")
            bar_32k = ui.render_status_bar(cfg_32k, mem, tracker, git_status="clean")
            self.assertIn("/32K(50%)", bar_32k)
            self.assertNotIn("90000", bar_32k)

            cfg_128k = dict(config.DEFAULT_CONFIG, model="nvidia/nemotron-3-ultra-550b-a55b")
            bar_128k = ui.render_status_bar(cfg_128k, mem, tracker, git_status="clean")
            self.assertIn("/128K(12%)", bar_128k)


if __name__ == "__main__":
    unittest.main()
