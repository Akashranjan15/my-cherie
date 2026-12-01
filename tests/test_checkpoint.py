import os
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import config
from cherie_core.memory import CheckpointManager
from cherie_core.tools import tool_delete_file, tool_move_file


class CheckpointManagerTests(unittest.TestCase):
    def test_save_snapshot_modify_and_undo_restores_original_and_removes_new(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            ckpt = CheckpointManager(ws)
            target = ws / "app.py"
            target.write_text("print('v1')\n", encoding="utf-8")

            # Existing file modified after snapshot
            ckpt.save_snapshot(str(target))
            target.write_text("print('v2')\n", encoding="utf-8")
            self.assertEqual(target.read_text(encoding="utf-8"), "print('v2')\n")

            ok, msg = ckpt.undo()
            self.assertTrue(ok, msg)
            self.assertIn("app.py", msg)
            self.assertEqual(target.read_text(encoding="utf-8"), "print('v1')\n")

            # Non-existent file created after snapshot -> undo removes it
            new_file = ws / "created.txt"
            ckpt.save_snapshot(str(new_file))
            new_file.write_text("brand new\n", encoding="utf-8")
            self.assertTrue(new_file.exists())

            ok2, msg2 = ckpt.undo()
            self.assertTrue(ok2, msg2)
            self.assertFalse(new_file.exists())

            # No remaining snapshots -> clean False message
            ok_empty, msg_empty = ckpt.undo()
            self.assertFalse(ok_empty)
            self.assertIn("No previous file modifications", msg_empty)

    def test_undo_with_delete_file_restores_deleted_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            old_ws = config.WORKSPACE_ROOT
            old_cwd = os.getcwd()
            config.WORKSPACE_ROOT = str(ws)
            os.chdir(ws)
            try:
                ckpt = CheckpointManager(ws)
                target = ws / "notes.md"
                target.write_text("important content\n", encoding="utf-8")

                res = tool_delete_file("notes.md", checkpoint_mgr=ckpt)
                self.assertIn("[OK] Deleted file", res)
                self.assertFalse(target.exists())

                ok, msg = ckpt.undo()
                self.assertTrue(ok, msg)
                self.assertTrue(target.exists())
                self.assertEqual(target.read_text(encoding="utf-8"), "important content\n")
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws

    def test_undo_with_move_file_restores_source_and_removes_destination(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            old_ws = config.WORKSPACE_ROOT
            old_cwd = os.getcwd()
            config.WORKSPACE_ROOT = str(ws)
            os.chdir(ws)
            try:
                ckpt = CheckpointManager(ws)
                src = ws / "src_mod.py"
                src.write_text("VALUE = 42\n", encoding="utf-8")

                res = tool_move_file("src_mod.py", "nested/dst_mod.py", checkpoint_mgr=ckpt)
                self.assertIn("[OK] Moved", res)
                dst = ws / "nested" / "dst_mod.py"
                self.assertFalse(src.exists())
                self.assertTrue(dst.exists())
                self.assertEqual(dst.read_text(encoding="utf-8"), "VALUE = 42\n")

                ok, msg = ckpt.undo()
                self.assertTrue(ok, msg)
                self.assertTrue(src.exists())
                self.assertEqual(src.read_text(encoding="utf-8"), "VALUE = 42\n")
                self.assertFalse(dst.exists())
            finally:
                os.chdir(old_cwd)
                config.WORKSPACE_ROOT = old_ws

    def test_multi_step_lifo_undo_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            ckpt = CheckpointManager(ws)
            target = ws / "counter.txt"
            target.write_text("step-0", encoding="utf-8")

            ckpt.save_snapshot(str(target))
            target.write_text("step-1", encoding="utf-8")

            import time
            time.sleep(0.005)
            ckpt.save_snapshot(str(target))
            target.write_text("step-2", encoding="utf-8")

            ok1, _ = ckpt.undo()
            self.assertTrue(ok1)
            self.assertEqual(target.read_text(encoding="utf-8"), "step-1")

            ok2, _ = ckpt.undo()
            self.assertTrue(ok2)
            self.assertEqual(target.read_text(encoding="utf-8"), "step-0")


if __name__ == "__main__":
    unittest.main()
