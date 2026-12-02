import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import config, memory, ui
from cherie_core.memory import ChatSessionManager
from cherie_core.memory import ChatSessionManager


class ChatSessionManagerTests(unittest.TestCase):
    def _make_history(self, count):
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(count):
            msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"msg-{i}"})
        return msgs

    def test_default_config_has_max_session_messages_80_and_roundtrip_under_limit(self):
        self.assertEqual(config.DEFAULT_CONFIG.get("max_session_messages"), 80)
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            mem = memory.ProjectMemory(ws)
            mgr = memory.ChatSessionManager(ws)
            buf = io.StringIO()
            test_console = ui.Console(file=buf, force_terminal=False, width=120)

            history = self._make_history(10)
            with mock.patch.object(ui, "console", test_console):
                mgr.save_session(history, str(ws))
                loaded, _, turns = mgr.load_session(str(ws), mem)

            self.assertNotIn("Session truncated", buf.getvalue())
            self.assertEqual(turns, 5)
            self.assertEqual(len(loaded), 11)  # system + 10

    def test_truncation_warning_and_export_prompt_on_over_80_messages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            mgr = memory.ChatSessionManager(ws)
            history = self._make_history(85)

            # User accepts export ("y")
            buf = io.StringIO()
            test_console = ui.Console(file=buf, force_terminal=False, width=140)
            with mock.patch.object(ui, "console", test_console), \
                 mock.patch.object(memory.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input", return_value="y"):
                mgr.save_session(history, str(ws))

            rendered = " ".join(buf.getvalue().split())
            self.assertIn("⚠ Session truncated to last 80 messages (was 85). Earlier messages are not recoverable.", rendered)

            saved = json.loads(mgr.session_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["messages"]), 80)
            self.assertEqual(saved["messages"][0]["content"], "msg-5")

            exports = list((ws / ".cherie" / "exports").glob("session_*.json"))
            self.assertEqual(len(exports), 1)
            exported = json.loads(exports[0].read_text(encoding="utf-8"))
            self.assertEqual(exported["total_messages"], 85)
            self.assertEqual(len(exported["messages"]), 85)
            self.assertEqual(exported["messages"][0]["content"], "msg-0")

    def test_truncation_declined_export_and_custom_limit_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            custom_cfg = dict(config.DEFAULT_CONFIG, max_session_messages=10)
            mgr = memory.ChatSessionManager(ws, cfg=custom_cfg)
            history = self._make_history(15)

            buf = io.StringIO()
            test_console = ui.Console(file=buf, force_terminal=False, width=140)
            with mock.patch.object(ui, "console", test_console), \
                 mock.patch.object(memory.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input", return_value="n"):
                mgr.save_session(history, str(ws))

            rendered = " ".join(buf.getvalue().split())
            self.assertIn("⚠ Session truncated to last 10 messages (was 15). Earlier messages are not recoverable.", rendered)

            saved = json.loads(mgr.session_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["messages"]), 10)
            self.assertEqual(saved["messages"][0]["content"], "msg-5")
            exports_dir = ws / ".cherie" / "exports"
            self.assertFalse(exports_dir.exists() and list(exports_dir.glob("*.json")))

    def test_session_roundtrip_preserves_message_order_and_clear(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            mem = memory.ProjectMemory(ws)
            mgr = ChatSessionManager(ws)
            history = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
                {"role": "user", "content": "check tests"},
                {"role": "assistant", "content": "all green"},
            ]
            mgr.save_session(history, str(ws))
            loaded, prev_ws, turns = mgr.load_session(str(ws), mem)
            self.assertEqual(prev_ws, str(ws.resolve()))
            self.assertEqual(turns, 2)
            self.assertEqual([m["content"] for m in loaded[1:]], ["hello", "hi there", "check tests", "all green"])

            mgr.clear_session()
            loaded_after_clear, _, turns_after = mgr.load_session(str(ws), mem)
            self.assertEqual(turns_after, 0)
            self.assertEqual(len(loaded_after_clear), 1)
            self.assertEqual(loaded_after_clear[0]["role"], "system")

    def test_truncation_syncs_history_and_pins_original_task_across_reload_and_continue(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            mem = memory.ProjectMemory(ws)
            mgr = ChatSessionManager(ws)

            history = [{"role": "system", "content": "sys"}]
            history.append({"role": "user", "content": "Reverse engineer PairIP protection in decoded_apk"})
            history.append({"role": "assistant", "content": "Starting analysis"})
            for i in range(84):
                history.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"step-{i}"})

            buf = io.StringIO()
            test_console = ui.Console(file=buf, force_terminal=False, width=140)
            with mock.patch.object(ui, "console", test_console), \
                 mock.patch.object(memory.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input", return_value="n"):
                mgr.save_session(history, str(ws))

            # In-memory history is trimmed to match saved limit (1 system + 80 convo)
            # so calling save_session again does not re-trigger truncation/prompt.
            self.assertEqual(len(history), 81)
            self.assertIn("Reverse engineer PairIP protection in decoded_apk", history[0]["content"])

            buf2 = io.StringIO()
            test_console2 = ui.Console(file=buf2, force_terminal=False, width=140)
            with mock.patch.object(ui, "console", test_console2), \
                 mock.patch.object(memory.sys.stdin, "isatty", return_value=False):
                mgr.save_session(history, str(ws))
            self.assertNotIn("Session truncated", buf2.getvalue())

            # Reloading session in a fresh process still preserves original task in system prompt
            loaded, _, _ = mgr.load_session(str(ws), mem)
            self.assertIn("[PINNED ORIGINAL TASK]", loaded[0]["content"])
            self.assertIn("Reverse engineer PairIP protection in decoded_apk", loaded[0]["content"])


if __name__ == "__main__":
    unittest.main()
