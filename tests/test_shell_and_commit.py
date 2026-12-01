import io
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import api, config, ui, utils


class ShellAndCommitTests(unittest.TestCase):
    def test_execute_shell_quick_prints_and_returns_stdout(self):
        buf = io.StringIO()
        test_console = ui.Console(file=buf, force_terminal=False, width=100)
        with mock.patch.object(ui, "console", test_console), \
             mock.patch.object(utils.sys.stdin, "isatty", return_value=True), \
             mock.patch("builtins.input", return_value="y"):
            result = utils.execute_shell_quick("echo hello")

        self.assertIsInstance(result, str)
        self.assertIn("hello", result)
        rendered = buf.getvalue()
        self.assertIn("hello", rendered)
        self.assertIn("EXIT 0", rendered)

    def test_execute_shell_quick_returns_empty_string_on_no_output(self):
        buf = io.StringIO()
        test_console = ui.Console(file=buf, force_terminal=False, width=100)
        with mock.patch.object(ui, "console", test_console), \
             mock.patch.object(utils.sys.stdin, "isatty", return_value=True), \
             mock.patch("builtins.input", return_value="y"):
            result = utils.execute_shell_quick("true")

        self.assertIsInstance(result, str)
        self.assertEqual(result, "")
        self.assertIn("(no output)", buf.getvalue())

    def test_execute_shell_quick_respects_runtime_confirm_commands_config(self):
        buf = io.StringIO()
        test_console = ui.Console(file=buf, force_terminal=False, width=100)
        with mock.patch.object(ui, "console", test_console), \
             mock.patch.object(utils.sys.stdin, "isatty", return_value=True), \
             mock.patch("builtins.input") as mock_input:
            result = utils.execute_shell_quick("echo no_prompt", config={"confirm_commands": False})

        mock_input.assert_not_called()
        self.assertIn("no_prompt", result)

        buf2 = io.StringIO()
        test_console2 = ui.Console(file=buf2, force_terminal=False, width=100)
        with mock.patch.object(ui, "console", test_console2), \
             mock.patch.object(utils.sys.stdin, "isatty", return_value=True), \
             mock.patch("builtins.input", return_value="n") as mock_input2:
            declined = utils.execute_shell_quick("echo needs_prompt", config={"confirm_commands": True})

        mock_input2.assert_called_once()
        self.assertTrue(declined.startswith("[USER_DECLINED]"))

    def test_handle_commit_command_stops_when_nothing_to_commit_or_clean(self):
        cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test")
        for status_text in ("nothing to commit, working tree clean", ""):
            buf = io.StringIO()
            test_console = ui.Console(file=buf, force_terminal=False, width=100)
            with mock.patch.object(ui, "console", test_console), \
                 mock.patch.object(utils, "execute_shell_quick", return_value=status_text) as mock_exec, \
                 mock.patch.object(api, "call_nvidia_api") as mock_api:
                ok = utils.handle_commit_command(cfg)

            self.assertFalse(ok)
            mock_exec.assert_called_once_with("git status --short", config=cfg)
            mock_api.assert_not_called()
            self.assertIn("Nothing to commit", buf.getvalue())

    def test_handle_commit_command_executes_commit_flow(self):
        buf = io.StringIO()
        test_console = ui.Console(file=buf, force_terminal=False, width=100)
        calls = []

        def fake_exec(cmd, config=None):
            calls.append(cmd)
            if cmd == "git status --short":
                return " M cherie"
            if cmd == "git diff --stat":
                return " cherie | 2 +-"
            if cmd == "git add -A":
                return ""
            if cmd.startswith("git commit -m "):
                return "[main abc1234] fix: return stdout from execute_shell_quick"
            return ""

        fake_resp = {
            "choices": [{"message": {"content": "fix: return stdout from execute_shell_quick"}}]
        }

        with mock.patch.object(ui, "console", test_console), \
             mock.patch.object(utils, "execute_shell_quick", side_effect=fake_exec), \
             mock.patch.object(api, "call_nvidia_api", return_value=fake_resp) as mock_api, \
             mock.patch("builtins.input", return_value="y"):
            ok = utils.handle_commit_command(dict(config.DEFAULT_CONFIG, api_key="nvapi-test"))

        self.assertTrue(ok)
        mock_api.assert_called_once()
        self.assertEqual(calls[0], "git status --short")
        self.assertEqual(calls[1], "git diff --stat")
        self.assertEqual(calls[2], "git add -A")
        self.assertIn("git commit -m", calls[3])
        self.assertIn("[main abc1234] fix: return stdout from execute_shell_quick", buf.getvalue())

    def test_is_direct_shell_cmd_allowlist_and_safety(self):
        allowed = [
            # Existing
            "ls -la", "pwd", "git status", "tree", "cat README.md", "whoami", "df -h", "free -m", "date",
            # Containers
            "docker ps", "docker-compose up", "podman images",
            # JS/Node
            "npm test", "npx vitest", "yarn build", "pnpm install", "bun test",
            # Python
            "pip list", "pip3 show rich", "pipx list", "uv sync",
            # Rust / Go / Flutter / Dart
            "cargo test", "rustc --version", "rustup show", "go test ./...", "flutter doctor", "dart analyze",
            # Build
            "make check", "cmake --build build", "gradle test", "mvn package",
            # Infra
            "kubectl get pods", "helm list", "terraform plan",
            # System & utilities
            "systemctl status sshd", "journalctl -n 20", "htop", "top -bn1", "du -sh .",
            "wc -l README.md", "head -n 5 README.md", "tail -f app.log", "less notes.txt", "more notes.txt",
        ]
        for cmd in allowed:
            self.assertTrue(utils.is_direct_shell_cmd(cmd), f"Expected allowed: {cmd}")

        disallowed = [
            "", "   ", "rm -rf /", "mkfs.ext4 /dev/sda", "dd if=/dev/zero of=/dev/sda",
            "shutdown -h now", "reboot", "systemctl stop nginx", "systemctl restart docker", "systemctl",
        ]
        for cmd in disallowed:
            self.assertFalse(utils.is_direct_shell_cmd(cmd), f"Expected disallowed: {cmd}")


if __name__ == "__main__":
    unittest.main()
