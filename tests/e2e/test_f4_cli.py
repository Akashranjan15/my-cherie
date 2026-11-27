import json
import subprocess
import time
import unittest

from helpers import CHERIE_BIN, IsolatedCherieEnv, MockHttpServer


class TestF4CLIFlagsAndDispatch(unittest.TestCase):
    """F4: CLI argument parsing, immediate flags, inspection flags, task commands, and REPL."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f4_t1_version_and_help_flags(self):
        with IsolatedCherieEnv() as env:
            for flag in ("--version", "-V"):
                res = env.run_cli([flag])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("Cherie", res.stdout)
                self.assertIn("2.1.0", res.stdout)

            for flag in ("--help", "-h"):
                res = env.run_cli([flag])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("--model", res.stdout)
                self.assertIn("--base-url", res.stdout)
                self.assertIn("--profile", res.stdout)
                self.assertIn("--specialists", res.stdout)

    def test_f4_t1_profile_list_without_api_key(self):
        with IsolatedCherieEnv(api_key=None) as env:
            res = env.run_cli(["--profile", "list"], include_api_key=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertIn("Available config profiles", res.stdout)
            self.assertIn("default (active)", res.stdout)

    def test_f4_t1_inspection_flags_account_memory_tokens_diff_undo_export_specialists_subagents(self):
        with MockHttpServer() as srv, IsolatedCherieEnv(base_url=srv.v1_url) as env:
            # Pre-seed a tracked modification for --diff / --undo
            target = env.workspace / "notes.txt"
            target.write_text("v1\n", encoding="utf-8")

            flag_expectations = [
                ("--account", "NVIDIA Build Account & Configuration"),
                ("--memory", "Project-Local Private Memory"),
                ("--tokens", "Live Multi-Tier Token Consumption Matrix"),
                ("--diff", "No file modifications recorded"),
                ("--undo", "No previous file modifications available to undo"),
                ("--export", "Generated Pull Request report"),
                ("--specialists", "Dynamic Specialist Fleet"),
                ("--fleet", "Dynamic Specialist Fleet"),
                ("--subagents", "No subagents have been invoked"),
                ("--agents", "No subagents have been invoked"),
            ]
            for flag, marker in flag_expectations:
                with self.subTest(flag=flag):
                    res = env.run_cli([flag])
                    self.assertEqual(res.returncode, 0, msg=f"{flag} failed:\n{res.stderr}\n{res.stdout}")
                    self.assertIn(marker, res.stdout, msg=f"{flag} missing expected marker {marker!r}:\n{res.stdout}")

            self.assertTrue((env.workspace / "PR_SUMMARY.md").is_file(), "--export did not create PR_SUMMARY.md")
            self.assertTrue((env.workspace / ".cherie").is_dir())

    def test_f4_t1_positional_task_builtin_commands(self):
        with MockHttpServer() as srv, IsolatedCherieEnv(base_url=srv.v1_url) as env:
            r_help = env.run_cli(["help"])
            self.assertEqual(r_help.returncode, 0)
            self.assertIn("Cherie Commands", r_help.stdout)

            r_rem = env.run_cli(["remember", "Always use black formatting"])
            self.assertEqual(r_rem.returncode, 0)
            self.assertIn("Saved to project memory", r_rem.stdout)

            mem_data = json.loads((env.workspace / ".cherie" / "memory.json").read_text(encoding="utf-8"))
            self.assertIn("Always use black formatting", mem_data["facts"])

            r_mem = env.run_cli(["memory"])
            self.assertEqual(r_mem.returncode, 0)
            self.assertIn("Always use black formatting", r_mem.stdout)

            r_forget = env.run_cli(["forget"])
            self.assertEqual(r_forget.returncode, 0)
            mem_after = json.loads((env.workspace / ".cherie" / "memory.json").read_text(encoding="utf-8"))
            self.assertEqual(mem_after["facts"], [])

            r_model = env.run_cli(["--base-url", srv.v1_url, "model", "bolt"])
            self.assertEqual(r_model.returncode, 0)
            self.assertIn("nvidia/nemotron-3.5-bolt-e4b", r_model.stdout)
            saved_cfg = json.loads((env.config_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg["model"], "nvidia/nemotron-3.5-bolt-e4b")

            r_undo = env.run_cli(["undo"])
            self.assertEqual(r_undo.returncode, 0)

            (env.workspace / "test_sample.py").write_text("import unittest\n", encoding="utf-8")
            r_test = env.run_cli(["test"])
            self.assertEqual(r_test.returncode, 0)

    def test_f4_t1_repl_single_turn_exit_and_command_loop(self):
        with IsolatedCherieEnv() as env:
            # Single-line exit
            r_exit = env.run_cli([], input_text="exit\n")
            self.assertEqual(r_exit.returncode, 0, msg=r_exit.stderr)
            self.assertIn("Session completed successfully", r_exit.stdout)

            # Multi-command incremental REPL interaction waiting for stdout between turns
            # so get_user_input()'s 40ms select() never coalesces separate commands.
            with MockHttpServer() as srv:
                proc = subprocess.Popen(
                    [str(CHERIE_BIN), "--base-url", srv.v1_url],
                    cwd=str(env.workspace),
                    env=env.build_env(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                collected = []

                def _read_until(needle, timeout_s=15.0):
                    import select as _sel
                    deadline = time.time() + timeout_s
                    while time.time() < deadline:
                        r, _, _ = _sel.select([proc.stdout], [], [], 0.05)
                        if r:
                            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.readline()
                            if not chunk:
                                break
                            collected.append(chunk)
                            if needle in "".join(collected):
                                return True
                    return False

                try:
                    self.assertTrue(_read_until("Cherie CLI", timeout_s=15.0), msg="Banner not rendered")
                    time.sleep(0.08)
                    proc.stdin.write("/help\n")
                    proc.stdin.flush()
                    self.assertTrue(_read_until("Cherie Commands", timeout_s=10.0), msg="".join(collected))

                    proc.stdin.write("/theme dracula\n")
                    proc.stdin.flush()
                    self.assertTrue(_read_until("Theme switched to dracula", timeout_s=10.0), msg="".join(collected))

                    proc.stdin.write("/compact\n")
                    proc.stdin.flush()
                    self.assertTrue(_read_until("Compact mode: ON", timeout_s=10.0), msg="".join(collected))

                    proc.stdin.write("exit\n")
                    proc.stdin.flush()
                    rem_out, err = proc.communicate(timeout=15)
                    collected.append(rem_out)
                except Exception:
                    proc.kill()
                    proc.communicate()
                    raise

                out = "".join(collected)
                self.assertEqual(proc.returncode, 0, msg=err)
                self.assertIn("Cherie Commands", out)
                self.assertIn("Theme switched to dracula", out)
                self.assertIn("Compact mode: ON", out)
                self.assertIn("Session completed successfully", out)

                saved = json.loads((env.config_dir / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["theme"], "dracula")
                self.assertTrue(saved["compact_mode"])

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f4_t2_unimplemented_speculative_flags_rejected(self):
        with IsolatedCherieEnv() as env:
            for bad_args in (
                ["--max-iters", "5"],
                ["--no-stream"],
                ["--theme", "nord"],
                ["--task", "hello"],
                ["--yes"],
            ):
                with self.subTest(bad_args=bad_args):
                    res = env.run_cli(bad_args)
                    self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
                    self.assertIn("unrecognized arguments", res.stderr)

    def test_f4_t2_empty_task_non_tty_exits_cleanly(self):
        with IsolatedCherieEnv() as env:
            for empty_arg in ("", "   "):
                res = env.run_cli([empty_arg])
                self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
                self.assertIn("Session completed successfully", res.stdout)

    def test_f4_t2_nonexistent_profile_falls_back_gracefully(self):
        with IsolatedCherieEnv() as env:
            res = env.run_cli(["--profile", "does_not_exist_profile", "--account"])
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertIn("Account", res.stdout)

    def test_f4_t2_image_and_video_missing_files(self):
        with IsolatedCherieEnv() as env:
            r_img = env.run_cli(["--image", "/no/such/e2e_image.png"])
            self.assertEqual(r_img.returncode, 0, msg=r_img.stderr)
            self.assertIn("not found", r_img.stdout.lower())

            r_vid = env.run_cli(["--video", "/no/such/e2e_video.mp4"])
            self.assertEqual(r_vid.returncode, 0, msg=r_vid.stderr)
            self.assertIn("not found", r_vid.stdout.lower())

    def test_f4_t2_direct_shell_cmd_in_non_tty_denied(self):
        with MockHttpServer() as srv, IsolatedCherieEnv(base_url=srv.v1_url) as env:
            marker = env.workspace / "should_not_exist.txt"
            sentinel = env.workspace / "sentinel_e2e_file.txt"
            sentinel.write_text("sentinel\n", encoding="utf-8")

            res_bang = env.run_cli([f"!touch {marker}"])
            self.assertEqual(res_bang.returncode, 0, msg=res_bang.stderr)
            self.assertIn("Cherie CLI", res_bang.stdout)
            self.assertFalse(marker.exists(), "Shell command executed without TTY confirmation!")

            res_ls = env.run_cli(["ls"])
            self.assertEqual(res_ls.returncode, 0, msg=res_ls.stderr)
            self.assertIn("Cherie CLI", res_ls.stdout)
            self.assertNotIn(
                "sentinel_e2e_file.txt",
                res_ls.stdout,
                "Direct shell 'ls' executed in non-TTY mode!",
            )
            # Neither direct shell invocation may fall through to the LLM loop.
            self.assertEqual(len(srv.chat_requests), 0, f"Unexpected LLM requests: {srv.chat_requests}")


if __name__ == "__main__":
    unittest.main()
