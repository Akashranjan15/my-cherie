import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import (
    CHERIE_CORE_DIR,
    EXPECTED_MODULES,
    REPO_ROOT,
    lazy_import_cherie_core,
    normalize_rich_output,
    patch_cherie_runtime,
)


def _run_python_snippet(code, timeout=20):
    env = os.environ.copy()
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


class TestF1PackageStructure(unittest.TestCase):
    """F1: Package structure, 11-module DAG importability, PEP 562 __init__.py, and cross-module globals."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f1_t1_all_11_modules_exist_and_import(self):
        self.assertTrue(CHERIE_CORE_DIR.is_dir(), f"Missing package directory: {CHERIE_CORE_DIR}")
        for mod_file in EXPECTED_MODULES:
            self.assertTrue(
                (CHERIE_CORE_DIR / mod_file).is_file(),
                f"Missing expected module: {CHERIE_CORE_DIR / mod_file}",
            )

        submods = [m[:-3] for m in EXPECTED_MODULES if m != "__init__.py"]
        snippet = (
            "import importlib\n"
            "import cherie_core\n"
            f"for name in {submods!r}:\n"
            "    mod = importlib.import_module(f'cherie_core.{name}')\n"
            "    assert mod is not None\n"
            "print('IMPORTED_ALL_11')\n"
        )
        res = _run_python_snippet(snippet)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("IMPORTED_ALL_11", res.stdout)

    def test_f1_t1_arbitrary_import_orders_no_cycles(self):
        orders = [
            ["config", "grounding", "ui", "safety", "subagent", "utils", "memory", "tools", "api", "agent_loop"],
            ["agent_loop", "api", "tools", "memory", "utils", "subagent", "safety", "ui", "grounding", "config"],
            ["tools", "config", "api", "grounding", "memory", "agent_loop", "ui", "safety", "utils", "subagent"],
            ["memory", "safety", "subagent", "api", "ui", "tools", "utils", "grounding", "config", "agent_loop"],
        ]
        for order in orders:
            with self.subTest(order=order):
                snippet = (
                    "import importlib\n"
                    f"for name in {order!r}:\n"
                    "    importlib.import_module(f'cherie_core.{name}')\n"
                    "print('OK')\n"
                )
                res = _run_python_snippet(snippet)
                self.assertEqual(res.returncode, 0, msg=f"Order {order} failed:\n{res.stderr}")
                self.assertIn("OK", res.stdout)

    def test_f1_t1_pep562_lazy_init_exports(self):
        snippet = (
            "import sys\n"
            "import cherie_core\n"
            "import cherie_core.config as cfg\n"
            "assert 'cherie_core.agent_loop' not in sys.modules, 'agent_loop imported eagerly!'\n"
            "assert cherie_core.VERSION == cfg.VERSION == '2.1.0'\n"
            "assert callable(cherie_core.main)\n"
            "import cherie_core.agent_loop as al\n"
            "assert cherie_core.main is al.main\n"
            "print('PEP562_OK')\n"
        )
        res = _run_python_snippet(snippet)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("PEP562_OK", res.stdout)

    def test_f1_t1_cross_module_global_patch_propagation(self):
        config_mod = lazy_import_cherie_core("config")
        safety_mod = lazy_import_cherie_core("safety")
        grounding_mod = lazy_import_cherie_core("grounding")
        ui_mod = lazy_import_cherie_core("ui")
        tools_mod = lazy_import_cherie_core("tools")
        memory_mod = lazy_import_cherie_core("memory")
        utils_mod = lazy_import_cherie_core("utils")

        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp) as buf:
                ws_path = Path(ws_tmp).resolve()
                sample = ws_path / "sample.py"
                sample.write_text("def real_fn():\n    return 1\n", encoding="utf-8")

                # Verify config.WORKSPACE_ROOT propagation to safety & grounding
                self.assertEqual(config_mod.WORKSPACE_ROOT, str(ws_path))
                inside = safety_mod.resolve_in_workspace(str(sample))
                self.assertEqual(inside, str(sample))
                outside = safety_mod.resolve_in_workspace("/etc/passwd")
                self.assertTrue(outside.startswith("[ERROR]"))

                report = (
                    "## Confirmed Bugs\n\n"
                    "### 1. Issue in `real_fn`\n"
                    "- **File:** `sample.py` (lines 1-2)\n"
                    "- **Symbol:** `real_fn`\n"
                    "```python\n"
                    "def real_fn():\n"
                    "    return 1\n"
                    "```\n"
                )
                gr = grounding_mod.verify_bug_report_grounding(report, read_files_seen={"sample.py"})
                self.assertTrue(gr["ok"], msg=gr)

                # Verify ui.console propagation across ui, tools, memory, utils
                ui_mod.render_diff("a = 1\n", "a = 2\n", "sample.py")
                tools_mod.tool_write_file("sample2.py", "b = 1\n")
                with mock.patch.object(sys.stdin, "isatty", return_value=True), \
                        mock.patch("builtins.input", return_value="yes"):
                    ask_res = tools_mod.tool_ask_user(["Proceed?"], config={})
                self.assertIn("Proceed? -> yes", ask_res)
                mem = memory_mod.ProjectMemory(ws_path)
                mem.record_task("verified patch propagation")
                utils_mod.export_pr_summary(mem, str(ws_path), config={"model": "test-model"})
                ckpt = memory_mod.CheckpointManager(ws_path)
                ckpt.show_session_diff()
                out = buf.getvalue()
                self.assertIn("File Changes: sample.py", out)
                self.assertIn("File Changes: sample2.py", out)
                self.assertIn("Clarifying Question", out)
                expected_pr_file = ws_path / "PR_SUMMARY.md"
                norm_out = normalize_rich_output(out)
                self.assertIn("Generated Pull Request report:", norm_out)
                self.assertIn(
                    str(expected_pr_file).replace(" ", ""),
                    norm_out.replace(" ", ""),
                )
                self.assertTrue(expected_pr_file.is_file(), "PR_SUMMARY.md was not created on disk")

    def test_f1_t1_independent_pil_and_all_exports(self):
        cherie_core = lazy_import_cherie_core()
        ui_mod = lazy_import_cherie_core("ui")
        tools_mod = lazy_import_cherie_core("tools")

        self.assertTrue(hasattr(cherie_core, "__all__"))
        self.assertIn("VERSION", cherie_core.__all__)
        self.assertIn("main", cherie_core.__all__)
        self.assertTrue(hasattr(ui_mod, "Image"))
        self.assertTrue(hasattr(tools_mod, "Image"))

        with mock.patch.object(ui_mod, "Image", None):
            self.assertIsNone(ui_mod.Image)
            # tools_mod has its own Image binding and still inspects non-existent paths cleanly
            res = tools_mod.tool_inspect_image("/nonexistent_e2e_img.png", "describe", {})
            self.assertIn("[ERROR]", res)

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f1_t2_pep562_unknown_attribute_raises_attribute_error(self):
        cherie_core = lazy_import_cherie_core()
        with self.assertRaises(AttributeError):
            _ = getattr(cherie_core, "definitely_nonexistent_symbol_xyz")

    def test_f1_t2_submodule_imports_do_not_require_pil(self):
        snippet = (
            "import sys\n"
            "sys.modules['PIL'] = None\n"
            "import cherie_core.ui as ui\n"
            "import cherie_core.tools as tools\n"
            "assert ui.Image is None\n"
            "assert tools.Image is None\n"
            "print('NO_PIL_OK')\n"
        )
        res = _run_python_snippet(snippet)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("NO_PIL_OK", res.stdout)

    def test_f1_t2_submodule_imports_do_not_require_prompt_toolkit(self):
        snippet = (
            "import sys\n"
            "for k in ('prompt_toolkit', 'prompt_toolkit.completion', 'prompt_toolkit.formatted_text', "
            "'prompt_toolkit.history', 'prompt_toolkit.styles'):\n"
            "    sys.modules[k] = None\n"
            "import cherie_core.ui as ui\n"
            "assert ui._HAS_PROMPT_TOOLKIT is False\n"
            "print('NO_PT_OK')\n"
        )
        res = _run_python_snippet(snippet)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("NO_PT_OK", res.stdout)

    def test_f1_t2_no_top_level_cycle_when_importing_leaf_first(self):
        snippet = (
            "import sys\n"
            "import cherie_core.config\n"
            "for upper in ('cherie_core.ui', 'cherie_core.api', 'cherie_core.agent_loop', 'cherie_core.tools', 'cherie_core.memory'):\n"
            "    assert upper not in sys.modules, f'Unexpected eager import: {upper}'\n"
            "print('LEAF_CLEAN')\n"
        )
        res = _run_python_snippet(snippet)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("LEAF_CLEAN", res.stdout)

    def test_f1_t2_reexport_and_module_dir_clean(self):
        cherie_core = lazy_import_cherie_core()
        exported = set(getattr(cherie_core, "__all__", []))
        self.assertEqual(exported, {"VERSION", "main"})
        self.assertTrue(hasattr(cherie_core, "VERSION"))
        self.assertTrue(callable(cherie_core.main))
        self.assertNotIn("run_agent_loop", exported)
        self.assertNotIn("TOOLS_SCHEMA", exported)


if __name__ == "__main__":
    unittest.main()
