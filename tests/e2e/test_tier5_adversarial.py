import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_E2E_DIR = str(Path(__file__).resolve().parent)
if _E2E_DIR not in sys.path:
    sys.path.insert(0, _E2E_DIR)

from helpers import (
    CHERIE_BIN,
    IsolatedCherieEnv,
    REPO_ROOT,
    lazy_import_cherie_core,
    patch_cherie_runtime,
)


def _run_python_snippet(code, timeout=20):
    with tempfile.TemporaryDirectory(prefix="cherie_t5_home_") as tmp_home:
        env = os.environ.copy()
        env["HOME"] = tmp_home
        env["PYTHONPATH"] = str(REPO_ROOT)
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


class TestTier5AdversarialWhiteBox(unittest.TestCase):
    """Tier 5: White-box adversarial coverage for refactor boundaries, Contract #3, 5 cycle edges, PEP 562, and entry point."""

    def test_t5_01_pep562_version_only_does_not_import_upper_layers_and_star_import(self):
        snippet = (
            "import sys\n"
            "import cherie_core\n"
            "v = cherie_core.VERSION\n"
            "assert v == '2.1.0'\n"
            "assert 'cherie_core.config' in sys.modules\n"
            "for upper in ('cherie_core.ui', 'cherie_core.grounding', 'cherie_core.safety', "
            "'cherie_core.subagent', 'cherie_core.utils', 'cherie_core.memory', "
            "'cherie_core.tools', 'cherie_core.api', 'cherie_core.agent_loop'):\n"
            "    assert upper not in sys.modules, f'Eagerly imported {upper}'\n"
            "ns = {}\n"
            "exec('from cherie_core import *', ns)\n"
            "assert ns['VERSION'] == '2.1.0'\n"
            "assert callable(ns['main'])\n"
            "assert cherie_core.main is ns['main']\n"
            "print('PEP562_STRICT_OK')\n"
        )
        res = _run_python_snippet(snippet)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("PEP562_STRICT_OK", res.stdout)

    def test_t5_02_direct_main_consumes_cli_args_once_and_falls_back_to_parse_args(self):
        cfg_mod = lazy_import_cherie_core("config")
        cherie_core = lazy_import_cherie_core()

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                prev = cfg_mod.get_cli_args()
                try:
                    ns = cfg_mod.parse_args(["--version"])
                    cfg_mod.set_cli_args(ns)
                    cherie_core.main()
                    self.assertIsNone(cfg_mod.get_cli_args(), "main() must clear _CLI_ARGS after consuming it")
                    self.assertIn("Cherie", buf.getvalue())

                    buf.truncate(0)
                    buf.seek(0)
                    with mock.patch.object(sys, "argv", ["cherie", "--version"]):
                        cherie_core.main()
                    self.assertIn("v2.1.0", buf.getvalue())
                finally:
                    cfg_mod.set_cli_args(prev)

    def test_t5_03_contract3_globals_history_file_cost_rates_rate_limiter_and_pt_flag(self):
        cfg_mod = lazy_import_cherie_core("config")
        ui_mod = lazy_import_cherie_core("ui")
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                custom_hist = Path(home_tmp) / "custom_hist_file"
                with mock.patch.object(cfg_mod, "HISTORY_FILE", custom_hist):
                    ui_mod.setup_readline()
                    ui_mod.save_readline()
                self.assertTrue(custom_hist.is_file(), "ui.save_readline did not write patched config.HISTORY_FILE")

                trk = api_mod.TokenTracker(ws_tmp, {"model": "custom/test-model", "api_key": "nvapi-1234567890abcdef"})
                trk.session_prompt_tokens = 1_000_000
                trk.session_completion_tokens = 1_000_000
                with mock.patch.object(cfg_mod, "COST_PER_1M_TOKENS", {
                    "custom/test-model": {"input": 12.5, "output": 25.0},
                    "_default": {"input": 1.0, "output": 1.0},
                }):
                    self.assertAlmostEqual(trk.estimate_cost(), 37.5, places=4)

                fake_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=77, min_interval=0.0)
                fake_limiter.timestamps = [1e12, 1e12, 1e12]
                custom_cfg_path = Path(home_tmp) / "override_config.json"
                with mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fake_limiter), \
                        mock.patch.object(cfg_mod, "CONFIG_PATH", custom_cfg_path):
                    ui_mod.show_account({"api_key": "nvapi-1234567890abcdef", "model": "m1", "base_url": "http://x"}, tracker=trk)
                out = buf.getvalue()
                self.assertIn("3/77 reqs", out)
                flat_out = "".join(line.strip().strip("│").strip() for line in out.splitlines())
                self.assertIn(str(custom_cfg_path).replace(" ", ""), flat_out.replace(" ", ""))

                mem = mem_mod.ProjectMemory(ws_tmp)
                with mock.patch.object(ui_mod, "_HAS_PROMPT_TOOLKIT", False), \
                        mock.patch.object(sys.stdin, "isatty", return_value=True), \
                        mock.patch.object(ui_mod, "get_user_input", return_value="/help") as spy_input:
                    res = ui_mod.read_interactive_prompt({"model": "m1"}, mem, trk)
                    self.assertEqual(res, "/help")
                    spy_input.assert_called_once()

                buf.truncate(0)
                buf.seek(0)
                prev_cli_args = cfg_mod.get_cli_args()
                try:
                    with mock.patch.object(ui_mod, "_HAS_PROMPT_TOOLKIT", False), \
                            mock.patch.object(sys.stdin, "isatty", return_value=True), \
                            mock.patch.object(ui_mod, "read_interactive_prompt", side_effect=EOFError), \
                            mock.patch.object(ui_mod, "setup_readline"), \
                            mock.patch.object(ui_mod, "save_readline"):
                        cfg_mod.set_cli_args(cfg_mod.parse_args(["--key", "nvapi-1234567890abcdef"]))
                        loop_mod.main()
                finally:
                    cfg_mod.set_cli_args(prev_cli_args)
                self.assertIn("stream:", buf.getvalue())

    def test_t5_04_cycle_edge1_config_error_and_ensure_api_key_ui_console(self):
        cfg_mod = lazy_import_cherie_core("config")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                blocker = Path(home_tmp) / "blocker_file"
                blocker.write_text("not a dir", encoding="utf-8")
                with mock.patch.object(cfg_mod, "CONFIG_DIR", blocker), \
                        mock.patch.object(cfg_mod, "CONFIG_PATH", blocker / "config.json"):
                    cfg_mod.save_config({"api_key": "x"})
                self.assertIn("Warning: Could not save config", buf.getvalue())

                buf.truncate(0)
                buf.seek(0)
                with mock.patch("getpass.getpass", return_value="   "):
                    self.assertFalse(cfg_mod.ensure_api_key({}))
                self.assertIn("API Key cannot be empty", buf.getvalue())

                c = {}
                with mock.patch("getpass.getpass", return_value="nvapi-entered-key"):
                    self.assertTrue(cfg_mod.ensure_api_key(c))
                self.assertEqual(c["api_key"], "nvapi-entered-key")
                self.assertTrue(cfg_mod.CONFIG_PATH.is_file())
                self.assertIn("Key saved to", buf.getvalue())

                with mock.patch("getpass.getpass", side_effect=EOFError):
                    self.assertFalse(cfg_mod.ensure_api_key({}))
                self.assertIn("Setup cancelled", buf.getvalue())

    def test_t5_05_cycle_edge2_ui_views_and_pickers_with_patched_api_and_utils(self):
        ui_mod = lazy_import_cherie_core("ui")
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        utils_mod = lazy_import_cherie_core("utils")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                ws = Path(ws_tmp)
                (ws / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
                (ws / ".cherierules").write_text("Rule 1\n", encoding="utf-8")
                mem = mem_mod.ProjectMemory(ws)
                mem.add_fact("Use [strict] typing")
                mem.record_task("Fixed [bug]")
                mem.add_lesson("trig [1]", "miss [2]", "rule [3]")
                ckpt = mem_mod.CheckpointManager(ws)
                trk = api_mod.TokenTracker(ws, {"model": "nvidia/nemotron-3-ultra-550b-a55b", "api_key": "nvapi-testkey1234"})
                sub_mod = lazy_import_cherie_core("subagent")
                sub = sub_mod.SubagentManager()

                fake_placed = [
                    {"id": "m/fast", "category": "Fast Execution", "desc": "Fast", "status": "OK", "latency_ms": 120, "error": None},
                    {"id": "m/slow", "category": "Reasoning & Logic", "desc": "Slow", "status": "SLOW", "latency_ms": 2100, "error": None},
                    {"id": "m/down", "category": "Flagship Frontier", "desc": "Down", "status": "DOWN", "latency_ms": 9999, "error": "HTTP 404"},
                ]
                fake_roster = {
                    "bug_hunter": {"model": "m/slow", "title": "Bug Hunter", "tier": "Reasoning"},
                }
                cfg = {"model": "m/fast", "theme": "nord", "profile": "work", "compact_mode": False, "user_name": "Tester"}

                with mock.patch.object(api_mod, "fetch_nvidia_models", return_value=["m/fast", "m/slow", "m/down"]), \
                        mock.patch.object(api_mod, "get_dynamic_placed_models", return_value=fake_placed), \
                        mock.patch.object(api_mod, "get_dynamic_specialist_roster", return_value=fake_roster), \
                        mock.patch.object(utils_mod, "get_git_branch", return_value="main"), \
                        mock.patch.object(utils_mod, "get_git_status", return_value="dirty"):
                    ui_mod.show_models("m/fast", cfg)
                    ui_mod.show_models("m/fast", cfg, query="slow")
                    ui_mod.show_models("m/fast", cfg, show_all=True)
                    ui_mod.show_models_ping(cfg)
                    ui_mod.show_specialists(cfg)
                    ui_mod.show_memory(mem)
                    ui_mod.show_banner(cfg, mem, tracker=trk)
                    ui_mod.show_banner({**cfg, "compact_mode": True}, mem, tracker=trk)
                    ui_mod.show_chat_history([])
                    ui_mod.show_chat_history([
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file"}}]},
                    ])
                    ui_mod.show_exit_farewell(cfg)
                    with mock.patch.object(sys.stdin, "isatty", return_value=False):
                        picked = ui_mod.interactive_model_picker(cfg, "m/fast")
                        self.assertEqual(picked, "m/fast")
                        ui_mod.interactive_settings_picker(cfg, mem, ckpt, trk, sub)

                out = buf.getvalue()
                self.assertIn("Dynamic Models", out)
                self.assertIn("Fleet Dynamic Health Matrix", out)
                self.assertIn("Dynamic Specialist Fleet", out)
                self.assertIn("Use [strict", out)
                self.assertIn("CHERIE", out)
                self.assertIn("v2.1.0", out)
                self.assertIn("Tool calls: read_file", out)
                self.assertIn("Cherie Commands & Shortcuts", out)

    def test_t5_06_cycle_edge3_utils_propagates_tools_run_command_and_commit_errors(self):
        utils_mod = lazy_import_cherie_core("utils")
        tools_mod = lazy_import_cherie_core("tools")
        api_mod = lazy_import_cherie_core("api")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                with mock.patch.object(sys.stdin, "isatty", return_value=True), \
                        mock.patch.object(tools_mod, "tool_run_command", return_value=(2, "out line", "err line", 0.25)) as spy_cmd:
                    ret = utils_mod.execute_shell_quick("false", config={"confirm_commands": False})
                spy_cmd.assert_called_once_with("false")
                self.assertEqual(ret, "out line")
                self.assertIn("EXIT 2", buf.getvalue())
                self.assertIn("err line", buf.getvalue())

                buf.truncate(0)
                buf.seek(0)
                with mock.patch.object(utils_mod, "execute_shell_quick", side_effect=[" M a.py", " a.py | 1 +"]), \
                        mock.patch.object(api_mod, "call_nvidia_api", return_value={"choices": [{"message": {"content": "chore: update"}}]}), \
                        mock.patch("builtins.input", return_value="n"):
                    ok = utils_mod.handle_commit_command({"model": "m1"})
                self.assertFalse(ok)
                self.assertIn("Commit cancelled", buf.getvalue())

    def test_t5_07_cycle_edge4_vision_and_video_tools_propagate_api_and_pil_fallback(self):
        tools_mod = lazy_import_cherie_core("tools")
        api_mod = lazy_import_cherie_core("api")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp)
                from PIL import Image
                small_img = ws / "small.png"
                Image.new("RGB", (64, 64), color="red").save(small_img)
                big_img = ws / "big.png"
                Image.new("RGB", (2400, 1200), color="blue").save(big_img)

                with mock.patch.object(api_mod, "call_nvidia_vision_api", return_value="Red square detected") as spy_vis:
                    res_small = tools_mod.tool_inspect_image(str(small_img), "what color?", {"model": "m1"})
                    res_big = tools_mod.tool_inspect_image(str(big_img), "what color?", {"model": "m1"})
                self.assertEqual(spy_vis.call_count, 2)
                self.assertIn("64x64", res_small)
                self.assertIn("Red square detected", res_small)
                self.assertIn("1920x960", res_big)

                vid = ws / "clip.mp4"
                vid.write_bytes(b"fake-video")
                probe_json = json.dumps({
                    "format": {"duration": "10.0", "size": "2097152", "bit_rate": "1600000", "format_long_name": "MP4"},
                    "streams": [
                        {"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 720, "r_frame_rate": "30/1", "pix_fmt": "yuv420p", "color_space": "bt709"},
                        {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2, "tags": {"language": "eng"}},
                    ],
                })

                def fake_subproc_run(cmd, **kwargs):
                    if cmd[0] == "ffprobe":
                        return subprocess.CompletedProcess(cmd, 0, stdout=probe_json, stderr="")
                    if cmd[0] == "ffmpeg":
                        out_frame = cmd[-1]
                        Image.new("RGB", (32, 32), color="green").save(out_frame)
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    raise AssertionError(f"Unexpected cmd: {cmd}")

                with mock.patch("subprocess.run", side_effect=fake_subproc_run), \
                        mock.patch.object(api_mod, "call_nvidia_vision_api", return_value="Green scene") as spy_vid:
                    v_res = tools_mod.tool_analyze_video(str(vid), "inspect", 2, {"model": "m1"})
                self.assertEqual(spy_vid.call_count, 2)
                self.assertIn("H264", v_res)
                self.assertIn("Green scene", v_res)

                snippet = (
                    "import sys\n"
                    "sys.modules['PIL'] = None\n"
                    "import cherie_core.ui as ui\n"
                    "import cherie_core.tools as tools\n"
                    "assert ui.get_clipboard_image() is None\n"
                    f"res = tools.tool_inspect_image({str(small_img)!r}, 'desc', {{}})\n"
                    "assert res.startswith('[ERROR]'), res\n"
                    "print('PIL_FALLBACK_OK')\n"
                )
                res_pil = _run_python_snippet(snippet)
                self.assertEqual(res_pil.returncode, 0, msg=res_pil.stderr or res_pil.stdout)
                self.assertIn("PIL_FALLBACK_OK", res_pil.stdout)

    def test_t5_08_cycle_edge5_memory_load_session_observes_patched_build_system_prompt(self):
        mem_mod = lazy_import_cherie_core("memory")
        loop_mod = lazy_import_cherie_core("agent_loop")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                mem = mem_mod.ProjectMemory(ws)
                mgr = mem_mod.ChatSessionManager(ws)
                mgr.save_session([{"role": "user", "content": "hi"}], str(ws))

                with mock.patch.object(loop_mod, "build_system_prompt", return_value="PATCHED_SYSTEM_PROMPT") as spy_bsp:
                    hist, _, turns = mgr.load_session(str(ws), mem)
                spy_bsp.assert_called_once_with(mem)
                self.assertEqual(turns, 1)
                self.assertEqual(hist[0]["content"], "PATCHED_SYSTEM_PROMPT")

    def test_t5_09_entrypoint_poisoned_pythonpath_even_when_repo_listed_second(self):
        with IsolatedCherieEnv() as env, tempfile.TemporaryDirectory() as poison_dir, tempfile.TemporaryDirectory() as sym_dir:
            poison_pkg = Path(poison_dir) / "cherie_core"
            poison_pkg.mkdir()
            (poison_pkg / "__init__.py").write_text("raise RuntimeError('POISONED_CHERIE_CORE')\n", encoding="utf-8")
            (poison_pkg / "config.py").write_text("raise RuntimeError('POISONED_CONFIG')\n", encoding="utf-8")
            sym = Path(sym_dir) / "cherie"
            sym.symlink_to(CHERIE_BIN)

            res = env.run_cli(
                ["--version"],
                cwd="/",
                executable=sym,
                extra_env={
                    "PYTHONPATH": f"{poison_dir}:{REPO_ROOT}",
                    "PYTHONSAFEPATH": "1",
                },
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertIn("v2.1.0", res.stdout)

    def test_t5_10_remaining_console_propagation_and_tool_list_processes(self):
        api_mod = lazy_import_cherie_core("api")
        mem_mod = lazy_import_cherie_core("memory")
        sub_mod = lazy_import_cherie_core("subagent")
        tools_mod = lazy_import_cherie_core("tools")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                sub = sub_mod.SubagentManager()
                sub.render_split_view()
                self.assertIn("No subagents have been invoked", buf.getvalue())

                buf.truncate(0)
                buf.seek(0)
                trk = api_mod.TokenTracker(ws_tmp, {"model": "nvidia/nemotron-3-ultra-550b-a55b", "api_key": "nvapi-1234567890abcdef"})
                trk.add({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, elapsed=0.5)
                fake_limiter = api_mod.SlidingWindowRateLimiter(max_rpm=55, min_interval=0.0)
                fake_limiter.timestamps = [1e12]
                with mock.patch.object(api_mod, "NVIDIA_RATE_LIMITER", fake_limiter):
                    trk.show_summary()
                self.assertIn("1/55 RPM", buf.getvalue())

                buf.truncate(0)
                buf.seek(0)
                mem = mem_mod.ProjectMemory(ws_tmp)
                mem.memory_file = Path(ws_tmp)
                mem.save()
                self.assertIn("Could not save project memory", buf.getvalue())

                def fake_ps(cmd, **kwargs):
                    if cmd[0] == "ss":
                        return subprocess.CompletedProcess(cmd, 0, stdout="LISTEN 0 128 0.0.0.0:3000", stderr="")
                    if cmd[0] == "pgrep":
                        return subprocess.CompletedProcess(cmd, 0, stdout="1234 python3 app.py", stderr="")
                    if cmd[0] == "ps":
                        return subprocess.CompletedProcess(cmd, 0, stdout="USER PID %CPU\nakash 1 0.1\n", stderr="")
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

                with mock.patch("subprocess.run", side_effect=fake_ps):
                    p_out = tools_mod.tool_list_processes(port=3000, name_filter="python3")
                    self.assertIn("Processes on port 3000", p_out)
                    self.assertIn("1234 python3 app.py", p_out)
                    top_out = tools_mod.tool_list_processes()
                    self.assertIn("Top 20 processes by CPU", top_out)


if __name__ == "__main__":
    unittest.main()
