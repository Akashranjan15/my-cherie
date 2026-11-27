import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import MockHttpServer, lazy_import_cherie_core, patch_cherie_runtime


class TestF5CoreSubsystems(unittest.TestCase):
    """F5: Core subsystems — config, ui, and tools (23 schemas + tool implementations)."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f5_t1_config_save_load_profiles_and_validation(self):
        cfg_mod = lazy_import_cherie_core("config")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("NVIDIA_API_KEY", None)
                    cfg_mod.save_config({**cfg_mod.DEFAULT_CONFIG, "api_key": "nvapi-default", "theme": "nord"})
                    cfg_mod.save_config(
                        {**cfg_mod.DEFAULT_CONFIG, "api_key": "nvapi-work", "model": "custom/work-model"},
                        profile="work",
                    )

                    profiles = cfg_mod.list_profiles()
                    self.assertEqual(profiles, ["default", "work"])

                    loaded_work = cfg_mod.load_config("work")
                    self.assertEqual(loaded_work["model"], "custom/work-model")
                    self.assertEqual(loaded_work["api_key"], "nvapi-work")
                    self.assertEqual(cfg_mod.validate_config(loaded_work), [])

    def test_f5_t1_ui_themes_gradient_status_bar_and_diff(self):
        ui_mod = lazy_import_cherie_core("ui")
        mem_mod = lazy_import_cherie_core("memory")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                mem = mem_mod.ProjectMemory(ws_tmp)
                for theme_name in ui_mod.THEMES:
                    for compact in (False, True):
                        cfg = {
                            "model": "nvidia/nemotron-3-ultra-550b-a55b",
                            "theme": theme_name,
                            "stream": True,
                            "profile": "default",
                            "compact_mode": compact,
                        }
                        logo = ui_mod.render_gradient_logo(cfg)
                        self.assertIn("v2.1.0", logo.plain)
                        bar = ui_mod.render_status_bar(cfg, mem, None, git_status="clean")
                        sec = ui_mod.THEMES[theme_name]["secondary"]
                        self.assertIn(f"[{sec}]{theme_name}[/{sec}]", bar)

                self.assertEqual(ui_mod.get_lexer_for_path("app.py"), "python")
                self.assertEqual(ui_mod.get_lexer_for_path("index.tsx"), "tsx")
                self.assertEqual(ui_mod.get_lexer_for_path("unknown.xyz"), "text")

                ui_mod.render_diff("x = 1\n", "x = 2\n", "app.py")
                self.assertIn("File Changes: app.py", buf.getvalue())

    def test_f5_t1_filesystem_tools_crud_cycle(self):
        tools_mod = lazy_import_cherie_core("tools")
        mem_mod = lazy_import_cherie_core("memory")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ckpt = mem_mod.CheckpointManager(ws_tmp)

                w_res = tools_mod.tool_write_file("src/app.py", "line1 = 1\nline2 = 2\nline3 = 3\n", checkpoint_mgr=ckpt)
                self.assertIn("Wrote", w_res)

                l_res = tools_mod.tool_list_directory("src")
                self.assertIn("app.py", l_res)

                r_res = tools_mod.tool_read_file("src/app.py", start_line=2, max_lines=1)
                self.assertIn("Lines 2-2 of 3", r_res)
                self.assertIn("line2 = 2", r_res)
                self.assertNotIn("line1 = 1", r_res)

                e_res = tools_mod.tool_edit_file("src/app.py", "line2 = 2", "line2 = 20", checkpoint_mgr=ckpt)
                self.assertIn("Replaced 1 occurrence", e_res)

                if shutil.which("patch"):
                    diff_txt = (
                        "--- src/app.py\n"
                        "+++ src/app.py\n"
                        "@@ -1,3 +1,3 @@\n"
                        " line1 = 1\n"
                        "-line2 = 20\n"
                        "+line2 = 99\n"
                        " line3 = 3\n"
                    )
                    p_res = tools_mod.tool_patch_file("src/app.py", diff_txt, checkpoint_mgr=ckpt)
                    self.assertTrue(p_res.startswith("[OK]"), msg=p_res)
                    self.assertIn("line2 = 99", (Path(ws_tmp) / "src" / "app.py").read_text(encoding="utf-8"))

                m_res = tools_mod.tool_move_file("src/app.py", "src/app_moved.py", checkpoint_mgr=ckpt)
                self.assertTrue(m_res.startswith("[OK]"), msg=m_res)
                self.assertFalse((Path(ws_tmp) / "src" / "app.py").exists())
                self.assertTrue((Path(ws_tmp) / "src" / "app_moved.py").exists())

                d_res = tools_mod.tool_delete_file("src/app_moved.py", checkpoint_mgr=ckpt)
                self.assertTrue(d_res.startswith("[OK]"), msg=d_res)
                self.assertFalse((Path(ws_tmp) / "src" / "app_moved.py").exists())

    def test_f5_t1_search_find_git_log_and_env_tools(self):
        tools_mod = lazy_import_cherie_core("tools")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp)
                (ws / "pkg").mkdir()
                (ws / "pkg" / "auth_service.py").write_text("TOKEN_TTL = 3600\n", encoding="utf-8")
                (ws / ".env").write_text(
                    "API_KEY=sk-1234567890\nPORT=8080\n# comment\n",
                    encoding="utf-8",
                )

                s_res = tools_mod.tool_search_files("token_ttl")
                self.assertIn("auth_service.py", s_res)

                f_res = tools_mod.tool_find_files("auth")
                self.assertIn("auth_service.py", f_res)

                env_res = tools_mod.tool_read_env_file(".env")
                self.assertIn("API_KEY=sk-1****", env_res)
                self.assertNotIn("sk-1234567890", env_res)
                self.assertIn("PORT=8080", env_res)

                subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)
                subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True, capture_output=True)
                subprocess.run(["git", "config", "user.name", "Test User"], cwd=ws, check=True, capture_output=True)
                subprocess.run(["git", "add", "pkg/auth_service.py"], cwd=ws, check=True, capture_output=True)
                subprocess.run(["git", "commit", "-m", "feat: add auth service"], cwd=ws, check=True, capture_output=True)

                g_res = tools_mod.tool_git_log(".", max_entries=5, file_path="pkg/auth_service.py")
                self.assertIn("feat: add auth service", g_res)

    def test_f5_t1_http_request_and_fetch_url_against_local_server(self):
        tools_mod = lazy_import_cherie_core("tools")
        with MockHttpServer() as srv:
            get_res = tools_mod.tool_http_request(f"{srv.base_url}/json", method="GET")
            self.assertIn("HTTP 200", get_res)
            self.assertIn('"status": "healthy"', get_res)

            post_res = tools_mod.tool_http_request(
                f"{srv.base_url}/post-echo",
                method="POST",
                headers={"Authorization": "Bearer secret-tok"},
                body={"hello": "world"},
            )
            self.assertIn("HTTP 200", post_res)
            self.assertIn('"hello": "world"', post_res)

            html_res = tools_mod.tool_fetch_url(f"{srv.base_url}/html")
            self.assertIn("[Fetched HTTP 200", html_res)
            self.assertIn("Title", html_res)
            self.assertIn("Hello World", html_res)
            self.assertNotIn("var x=1", html_res)

            page_res = tools_mod.tool_fetch_url(f"{srv.base_url}/long", offset=0, max_chars=500)
            self.assertIn("offset=500", page_res)

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f5_t2_corrupt_config_json_and_legacy_fallback(self):
        cfg_mod = lazy_import_cherie_core("config")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("NVIDIA_API_KEY", None)
                    cfg_mod.CONFIG_PATH.write_text("{corrupt json!!", encoding="utf-8")
                    loaded = cfg_mod.load_config()
                    self.assertEqual(loaded["model"], cfg_mod.DEFAULT_CONFIG["model"])

                    # Remove CONFIG_PATH and verify legacy nv-coder fallback when profile=None
                    cfg_mod.CONFIG_PATH.unlink()
                    cfg_mod.LEGACY_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
                    cfg_mod.LEGACY_CONFIG_PATH.write_text(
                        json.dumps({"model": "legacy/model-x", "theme": "monokai"}),
                        encoding="utf-8",
                    )
                    loaded_legacy = cfg_mod.load_config(profile=None)
                    self.assertEqual(loaded_legacy["model"], "legacy/model-x")
                    self.assertEqual(loaded_legacy["theme"], "monokai")

                    # Env var overrides saved key
                    os.environ["NVIDIA_API_KEY"] = "nvapi-from-env"
                    loaded_env = cfg_mod.load_config()
                    self.assertEqual(loaded_env["api_key"], "nvapi-from-env")

    def test_f5_t2_validate_config_warnings_and_unknown_theme(self):
        cfg_mod = lazy_import_cherie_core("config")
        ui_mod = lazy_import_cherie_core("ui")

        warnings = cfg_mod.validate_config({"base_url": "ftp://invalid", "model": ""})
        self.assertEqual(len(warnings), 2)
        self.assertIn("base_url", warnings[0])
        self.assertIn("model", warnings[1])

        self.assertEqual(ui_mod.get_theme({"theme": "nonexistent_theme"}), ui_mod.THEMES["default"])
        self.assertEqual(ui_mod.get_theme(None), ui_mod.THEMES["default"])

    def test_f5_t2_tools_missing_target_already_exists_and_nonempty_dir(self):
        tools_mod = lazy_import_cherie_core("tools")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp)
                (ws / "a.txt").write_text("alpha", encoding="utf-8")
                (ws / "b.txt").write_text("beta", encoding="utf-8")
                (ws / "nonempty").mkdir()
                (ws / "nonempty" / "child.txt").write_text("c", encoding="utf-8")

                self.assertIn("does not exist", tools_mod.tool_read_file("missing.txt"))
                self.assertIn("Target text not found", tools_mod.tool_edit_file("a.txt", "missing", "new"))
                self.assertIn("already exists", tools_mod.tool_move_file("a.txt", "b.txt"))
                self.assertIn("[delete_file ERROR]", tools_mod.tool_delete_file("nonempty"))

    def test_f5_t2_read_env_file_secret_masking_and_fallback(self):
        tools_mod = lazy_import_cherie_core("tools")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp)
                self.assertIn("No .env file found", tools_mod.tool_read_env_file(".env"))

                (ws / ".env.example").write_text(
                    "SHORT_SECRET=abcd\nLONG_TOKEN=tok_987654321\nAPP_ENV=prod\n",
                    encoding="utf-8",
                )
                res = tools_mod.tool_read_env_file(".env")
                self.assertIn("SHORT_SECRET=****", res)
                self.assertIn("LONG_TOKEN=tok_****", res)
                self.assertNotIn("987654321", res)
                self.assertIn("APP_ENV=prod", res)

    def test_f5_t2_patch_file_cleanup_and_http_error_handling(self):
        tools_mod = lazy_import_cherie_core("tools")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                (Path(ws_tmp) / "f.py").write_text("x = 1\n", encoding="utf-8")

                with mock.patch("subprocess.run", side_effect=FileNotFoundError("no patch")):
                    res_missing_bin = tools_mod.tool_patch_file("f.py", "@@ invalid @@")
                self.assertIn("[patch_file ERROR]", res_missing_bin)

                with MockHttpServer() as srv:
                    f404 = tools_mod.tool_fetch_url(f"{srv.base_url}/error-404")
                    self.assertIn("[fetch_url ERROR] HTTP 404", f404)

                    h500 = tools_mod.tool_http_request(f"{srv.base_url}/error-500")
                    self.assertIn("[http_request ERROR] HTTP 500", h500)


if __name__ == "__main__":
    unittest.main()
