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

from cherie_core import config, tools, ui


class RunCommandSandboxTests(unittest.TestCase):
    def setUp(self):
        tools.reset_session_command_count()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_ws = config.WORKSPACE_ROOT
        config.WORKSPACE_ROOT = str(self.root)

    def tearDown(self):
        config.WORKSPACE_ROOT = self.old_ws
        tools.reset_session_command_count()
        self.tmp.cleanup()

    def test_dangerous_command_blocklist_refuses_without_executing(self):
        self.assertIn("unlimited_commands", config.DEFAULT_CONFIG)
        self.assertFalse(config.DEFAULT_CONFIG["unlimited_commands"])

        dangerous_cmds = [
            "rm -rf /",
            "  rm -rf /var/log",
            "mkfs.ext4 /dev/sda1",
            "dd if=/dev/zero of=/dev/sda",
            ":(){ :|:& };:",
            "chmod -R 777 /",
            "shutdown -h now",
            "reboot",
            "init 0",
            "kill -9 1",
        ]
        with mock.patch("subprocess.run") as mock_sub:
            for cmd in dangerous_cmds:
                ret, out, err, _ = tools.tool_run_command(cmd)
                self.assertEqual(ret, -1, f"Expected failure for {cmd}")
                self.assertEqual(out, "")
                self.assertIn("BLOCKED", err)
            mock_sub.assert_not_called()

        log_file = self.root / ".cherie" / "command_log.jsonl"
        self.assertTrue(log_file.is_file())
        entries = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(entries), len(dangerous_cmds))
        self.assertTrue(all(e["exit_code"] == -1 for e in entries))

    def test_50_command_threshold_triggers_confirmation_and_unlimited_bypasses(self):
        ok_proc = mock.MagicMock(returncode=0, stdout="ok", stderr="")
        buf = io.StringIO()
        test_console = ui.Console(file=buf, force_terminal=False, width=120)

        with mock.patch.object(ui, "console", test_console), \
             mock.patch("subprocess.run", return_value=ok_proc) as mock_sub:
            # First 50 commands execute without confirmation prompt
            for i in range(50):
                ret, out, _, _ = tools.tool_run_command(f"echo {i}")
                self.assertEqual(ret, 0)
                self.assertEqual(out, "ok")
            self.assertEqual(tools.get_session_command_count(), 50)
            self.assertEqual(mock_sub.call_count, 50)

            # 51st command requires confirmation; user declines ("n") -> refused cleanly
            with mock.patch.object(tools.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input", return_value="n") as mock_in:
                ret51, _, err51, _ = tools.tool_run_command("echo 51")
            mock_in.assert_called_once()
            self.assertEqual(ret51, -1)
            self.assertIn("DECLINED", err51)
            self.assertEqual(mock_sub.call_count, 50)

            # 51st command confirmed ("y") -> executes
            with mock.patch.object(tools.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input", return_value="y") as mock_in2:
                ret51_ok, out51_ok, _, _ = tools.tool_run_command("echo 51")
            mock_in2.assert_called_once()
            self.assertEqual(ret51_ok, 0)
            self.assertEqual(out51_ok, "ok")
            self.assertEqual(mock_sub.call_count, 51)

            # With unlimited_commands=True -> bypasses confirmation prompt
            with mock.patch("builtins.input") as mock_in3:
                ret_unlim, out_unlim, _, _ = tools.tool_run_command(
                    "echo unlimited",
                    config={"unlimited_commands": True},
                )
            mock_in3.assert_not_called()
            self.assertEqual(ret_unlim, 0)
            self.assertEqual(out_unlim, "ok")

    def test_command_log_records_command_and_exit_code(self):
        fake_res = mock.MagicMock(returncode=2, stdout="", stderr="boom")
        with mock.patch("subprocess.run", return_value=fake_res):
            ret, _, err, _ = tools.tool_run_command("false")
        self.assertEqual(ret, 2)
        self.assertEqual(err, "boom")

        log_file = self.root / ".cherie" / "command_log.jsonl"
        self.assertTrue(log_file.is_file())
        lines = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[-1]["command"], "false")
        self.assertEqual(lines[-1]["exit_code"], 2)

    def test_confirmation_prompt_pauses_active_console_status_spinner(self):
        ok_proc = mock.MagicMock(returncode=0, stdout="ok", stderr="")
        buf = io.StringIO()
        test_console = ui.Console(file=buf, force_terminal=True, width=120)

        with mock.patch.object(ui, "console", test_console), \
             mock.patch("subprocess.run", return_value=ok_proc):
            for i in range(50):
                tools.tool_run_command(f"echo {i}")

            live_states_during_input = []

            def _fake_input(_prompt=""):
                live_obj = getattr(test_console, "_live", None)
                live_states_during_input.append(bool(live_obj and live_obj.is_started))
                return "y"

            with test_console.status("  [dim]↳ Executing...[/dim]", spinner="dots"), \
                 mock.patch.object(tools.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input", side_effect=_fake_input):
                ret, out, _, _ = tools.tool_run_command("echo 51")

        self.assertEqual(ret, 0)
        self.assertEqual(out, "ok")
        self.assertEqual(live_states_during_input, [False])
        self.assertIn("Session command limit reached (50 commands)", buf.getvalue())

    def test_always_option_disables_pause_for_rest_of_session(self):
        ok_proc = mock.MagicMock(returncode=0, stdout="ok", stderr="")
        buf = io.StringIO()
        test_console = ui.Console(file=buf, force_terminal=False, width=120)

        with mock.patch.object(ui, "console", test_console), \
             mock.patch("subprocess.run", return_value=ok_proc):
            for i in range(50):
                tools.tool_run_command(f"echo {i}")

            with mock.patch.object(tools.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input", return_value="a") as mock_in:
                ret51, out51, _, _ = tools.tool_run_command("echo 51")
            mock_in.assert_called_once()
            self.assertEqual(ret51, 0)
            self.assertEqual(out51, "ok")

            # Subsequent commands in the same session no longer pause for confirmation
            with mock.patch.object(tools.sys.stdin, "isatty", return_value=True), \
                 mock.patch("builtins.input") as mock_in_next:
                ret52, out52, _, _ = tools.tool_run_command("echo 52")
                ret53, out53, _, _ = tools.tool_run_command("echo 53")
            mock_in_next.assert_not_called()
            self.assertEqual(ret52, 0)
            self.assertEqual(out52, "ok")
            self.assertEqual(ret53, 0)
            self.assertEqual(out53, "ok")


if __name__ == "__main__":
    unittest.main()
