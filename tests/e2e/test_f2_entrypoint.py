import ast
import importlib.machinery
import importlib.util
import inspect
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import CHERIE_BIN, IsolatedCherieEnv, lazy_import_cherie_core


class TestF2EntryPoint(unittest.TestCase):
    """F2: Executable entry point `cherie` (<100 lines, permissions, symlink, PYTHONSAFEPATH, argparse/main)."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f2_t1_line_count_permissions_and_shebang(self):
        self.assertTrue(CHERIE_BIN.is_file(), f"Missing entry point: {CHERIE_BIN}")
        text = CHERIE_BIN.read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertLess(len(lines), 100, f"cherie entry point has {len(lines)} lines; expected < 100")
        self.assertTrue(lines, "cherie entry point is empty")
        self.assertEqual(lines[0].strip(), "#!/usr/bin/env python3")
        mode = stat.S_IMODE(CHERIE_BIN.stat().st_mode)
        self.assertTrue(os.access(CHERIE_BIN, os.X_OK), "cherie is not executable")
        self.assertEqual(mode & 0o755, 0o755, f"Expected 0755 bits set, got {oct(mode)}")

    def test_f2_t1_direct_and_python3_invocation(self):
        with IsolatedCherieEnv() as env:
            r1 = env.run_cli(["--version"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            self.assertIn("Cherie", r1.stdout)
            self.assertIn("v2.1.0", r1.stdout)

            r2 = subprocess.run(
                [sys.executable, str(CHERIE_BIN), "--version"],
                cwd=str(env.workspace),
                env=env.build_env(),
                capture_output=True,
                text=True,
                timeout=20,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.assertEqual(r2.returncode, 0, msg=r2.stderr)
            self.assertIn("v2.1.0", r2.stdout)

    def test_f2_t1_symlink_invocation_from_root(self):
        with IsolatedCherieEnv() as env, tempfile.TemporaryDirectory() as link_dir:
            sym = Path(link_dir) / "cherie"
            sym.symlink_to(CHERIE_BIN)
            res = env.run_cli(["--version"], cwd="/", executable=sym)
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertIn("v2.1.0", res.stdout)

    def test_f2_t1_pythonsafepath_and_minus_p(self):
        with IsolatedCherieEnv() as env:
            r_env = env.run_cli(["--version"], cwd="/", extra_env={"PYTHONSAFEPATH": "1"})
            self.assertEqual(r_env.returncode, 0, msg=r_env.stderr or r_env.stdout)
            self.assertIn("v2.1.0", r_env.stdout)

            r_flag = subprocess.run(
                [sys.executable, "-P", str(CHERIE_BIN), "--version"],
                cwd="/",
                env=env.build_env(),
                capture_output=True,
                text=True,
                timeout=20,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.assertEqual(r_flag.returncode, 0, msg=r_flag.stderr or r_flag.stdout)
            self.assertIn("v2.1.0", r_flag.stdout)

    def test_f2_t1_arg_parser_set_get_and_zero_arg_main(self):
        cfg_mod = lazy_import_cherie_core("config")
        cherie_core = lazy_import_cherie_core()

        parser = cfg_mod.build_arg_parser()
        ns = cfg_mod.parse_args(["--model", "bolt", "fix", "bug"])
        self.assertEqual(ns.model, "bolt")
        self.assertEqual(ns.task, ["fix", "bug"])
        self.assertIsNotNone(parser)

        prev = cfg_mod.get_cli_args()
        try:
            cfg_mod.set_cli_args(ns)
            self.assertIs(cfg_mod.get_cli_args(), ns)
        finally:
            cfg_mod.set_cli_args(prev)

        sig = inspect.signature(cherie_core.main)
        required_params = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty and p.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        self.assertEqual(required_params, [], f"main() must accept 0 required args, got {sig}")

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f2_t2_broken_env_or_missing_args_exit_nonzero(self):
        with IsolatedCherieEnv() as env:
            res = env.run_cli(["--nonexistent-flag-xyz"])
            self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
            self.assertIn("unrecognized arguments", res.stderr)

    def test_f2_t2_entry_point_under_100_lines_and_no_business_logic(self):
        src = CHERIE_BIN.read_text(encoding="utf-8")
        lines = src.splitlines()
        self.assertLess(len(lines), 100, f"cherie still has {len(lines)} lines (expected < 100)")
        tree = ast.parse(src)
        defined_names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for forbidden in (
            "run_agent_loop",
            "CheckpointManager",
            "ProjectMemory",
            "SlidingWindowRateLimiter",
            "verify_bug_report_grounding",
            "verify_plan_and_commands",
            "tool_read_file",
        ):
            self.assertNotIn(forbidden, defined_names)
        self.assertNotIn("TOOLS_SCHEMA", src)
        self.assertIn("cherie_core", src)

    def test_f2_t2_symlink_chain_two_hops_from_tmp(self):
        with IsolatedCherieEnv() as env, tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            hop2 = Path(d2) / "cherie_hop2"
            hop1 = Path(d1) / "cherie_hop1"
            hop2.symlink_to(CHERIE_BIN)
            hop1.symlink_to(hop2)
            res = env.run_cli(["--version"], cwd="/", extra_env={"PYTHONSAFEPATH": "1"}, executable=hop1)
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertIn("v2.1.0", res.stdout)

    def test_f2_t2_missing_api_key_detached_tty_exits_1(self):
        with IsolatedCherieEnv(api_key=None) as env:
            res = env.run_cli(["--account"], include_api_key=False, timeout=15)
            self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
            self.assertIn("Setup cancelled", res.stdout)

    def test_f2_t2_importable_via_sourcefileloader_without_side_effects(self):
        # First confirm entry point is refactored (<100 lines) and imports cleanly without executing main()
        lines = CHERIE_BIN.read_text(encoding="utf-8").splitlines()
        self.assertLess(len(lines), 100, f"cherie has {len(lines)} lines; expected < 100 entry point")
        loader = importlib.machinery.SourceFileLoader("cherie_entry_loaded_e2e", str(CHERIE_BIN))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        self.assertTrue(hasattr(mod, "cherie_core"))


if __name__ == "__main__":
    unittest.main()
