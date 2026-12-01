import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import ui


class CrossPlatformImportsTests(unittest.TestCase):
    def test_import_cherie_core_without_termios_tty_readline(self):
        script = (
            "import sys; "
            "sys.modules['termios'] = None; "
            "sys.modules['tty'] = None; "
            "sys.modules['readline'] = None; "
            "sys.modules['pyreadline3'] = None; "
            "import cherie_core, cherie_core.ui, cherie_core.agent_loop; "
            "assert not cherie_core.ui._HAS_TERMIOS; "
            "assert cherie_core.ui.readline is None; "
            "cherie_core.ui.setup_readline(); "
            "cherie_core.ui.save_readline(); "
            "print('OK')"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("OK", res.stdout)

    def test_read_key_windows_msvcrt_fallback(self):
        fake_msvcrt = mock.MagicMock()
        fake_msvcrt.getch.side_effect = [b"\xe0", b"H", b"\x00", b"P", b"k"]
        with mock.patch.object(ui, "_HAS_TERMIOS", False), \
             mock.patch.object(ui, "msvcrt", fake_msvcrt):
            self.assertEqual(ui.read_key(), "\x1b[A")
            self.assertEqual(ui.read_key(), "\x1b[B")
            self.assertEqual(ui.read_key(), "k")

    def test_setup_and_save_readline_noop_when_unavailable(self):
        with mock.patch.object(ui, "readline", None):
            ui.setup_readline()
            ui.save_readline()

    def test_requirements_lists_pyreadline3_for_win32(self):
        req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("pyreadline3", req_text)
        self.assertIn("sys_platform == 'win32'", req_text)

    def test_import_and_run_without_rich(self):
        script = "\n".join([
            "import sys, tempfile",
            "from pathlib import Path",
            "from unittest import mock",
            "sys.modules['rich'] = None",
            "import cherie_core, cherie_core.config, cherie_core.ui, cherie_core.utils",
            "import cherie_core.tools, cherie_core.api, cherie_core.memory, cherie_core.subagent, cherie_core.agent_loop",
            "assert cherie_core.ui.RICH_AVAILABLE is False",
            "assert isinstance(cherie_core.ui.console, cherie_core.ui.FallbackConsole)",
            "extra_console = cherie_core.ui.FallbackConsole()",
            "cherie_core.ui.console.print('[bold green][OK][/bold green] hello')",
            "cherie_core.ui.console.rule('Section')",
            "with cherie_core.ui.console.status('[cyan]Working...[/cyan]'):",
            "    pass",
            "cherie_core.ui.show_help()",
            "with tempfile.TemporaryDirectory() as tmpdir:",
            "    root = Path(tmpdir)",
            "    cfg = dict(cherie_core.config.DEFAULT_CONFIG, api_key='nvapi-test', stream=False, show_thinking=False)",
            "    mem = cherie_core.memory.ProjectMemory(root)",
            "    ckpt = cherie_core.memory.CheckpointManager(str(root))",
            "    trk = cherie_core.api.TokenTracker(str(root), cfg)",
            "    mock_resp = {'choices': [{'message': {'role': 'assistant', 'content': 'Hi there!'}}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}",
            "    with mock.patch.object(cherie_core.api, 'call_nvidia_api', return_value=mock_resp):",
            "        out = cherie_core.agent_loop.run_agent_loop('say hi', cfg, mem, ckpt, trk, max_iterations=2)",
            "        assert out[-1]['content'] == 'Hi there!'",
            "    cfg_stream = dict(cfg, stream=True)",
            "    events = [{'type': 'content', 'text': 'Streamed reply!'}, {'type': 'done', 'finish_reason': 'stop', 'tool_calls': None, 'usage': {'prompt_tokens': 5, 'completion_tokens': 4, 'total_tokens': 9}}]",
            "    with mock.patch.object(cherie_core.api, 'call_nvidia_api_stream', return_value=iter(events)):",
            "        out_s = cherie_core.agent_loop.run_agent_loop('stream hi', cfg_stream, mem, ckpt, trk, max_iterations=2)",
            "        assert out_s[-1]['content'] == 'Streamed reply!'",
            "print('NO_RICH_OK')",
        ])
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        warning = "⚠ 'rich' not installed. Install it for a better experience: pip install rich"
        self.assertEqual(res.stdout.count(warning), 1, msg=res.stdout)
        self.assertIn("[OK] hello", res.stdout)
        self.assertIn("Section", res.stdout)
        self.assertIn("Working...", res.stdout)
        self.assertIn("Hi there!", res.stdout)
        self.assertIn("Streamed reply!", res.stdout)
        self.assertIn("NO_RICH_OK", res.stdout)

    def test_fallback_console_print_status_and_rule(self):
        captured = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: captured.append(" ".join(str(x) for x in a))):
            with mock.patch.object(ui, "_RICH_WARNING_PRINTED", False):
                fc = ui.FallbackConsole()
                fc2 = ui.FallbackConsole()
                self.assertIsNotNone(fc2)
            fc.print("[bold cyan]Hello[/bold cyan] [bold green][OK][/bold green]")
            with fc.status("[dim yellow]Loading data...[/dim yellow]"):
                pass
            fc.rule("[bold]Divider[/bold]")
        warning_count = sum(1 for line in captured if "⚠ 'rich' not installed." in line)
        self.assertEqual(warning_count, 1)
        self.assertTrue(any("Hello [OK]" in line for line in captured))
        self.assertTrue(any("Loading data..." in line for line in captured))
        self.assertTrue(any("Divider" in line and "─" in line for line in captured))


if __name__ == "__main__":
    unittest.main()
