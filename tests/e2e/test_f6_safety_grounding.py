import os
import tempfile
import unittest
from pathlib import Path

from helpers import MockHttpServer, lazy_import_cherie_core, patch_cherie_runtime


class TestF6SafetyAndGrounding(unittest.TestCase):
    """F6: Safety boundaries, syntax checks, live URL verification, plan safety, and bug report grounding."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f6_t1_resolve_in_workspace_valid_paths(self):
        safety_mod = lazy_import_cherie_core("safety")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                self.assertEqual(safety_mod.resolve_in_workspace("."), ".")
                self.assertEqual(safety_mod.resolve_in_workspace("sub/file.py"), "sub/file.py")
                abs_inside = str(ws / "nested" / "mod.py")
                self.assertEqual(safety_mod.resolve_in_workspace(abs_inside), abs_inside)

    def test_f6_t1_validate_file_syntax_valid_py_json_sh(self):
        safety_mod = lazy_import_cherie_core("safety")
        self.assertIsNone(safety_mod._validate_file_syntax("ok.py", "def f(x):\n    return x + 1\n"))
        self.assertIsNone(safety_mod._validate_file_syntax("ok.json", '{"a": 1, "b": [true]}'))
        self.assertIsNone(safety_mod._validate_file_syntax("ok.sh", "#!/usr/bin/env bash\necho hi\n"))
        self.assertIsNone(safety_mod._validate_file_syntax("README.md", "# not checked\n{{{"))

    def test_f6_t1_verify_plan_and_commands_clean_plan(self):
        safety_mod = lazy_import_cherie_core("safety")
        clean_plan = """# Deployment Plan

## 1. Recommended Primary Path
Install from https://docs.vendor.example/install and bind admin UI locally.

## 2. Prerequisites
Ubuntu 24.04 with SSH access.

## 3. Verified Step-by-Step Commands
```bash
sudo ufw allow OpenSSH
sudo ufw allow 8443/tcp
sudo ufw enable
docker run -d --name panel -p 127.0.0.1:8000:8000 -p 8443:8443 vendor/panel:latest
```

## 4. Fallback Option
Use systemd service directly without Docker.
"""
        res = safety_mod.verify_plan_and_commands(
            clean_plan,
            verified_urls={"https://docs.vendor.example/install"},
            current_year=2026,
        )
        self.assertTrue(res["ok"], msg=res["errors"])
        self.assertEqual(res["errors"], [])

    def test_f6_t1_verify_urls_live_against_local_server(self):
        safety_mod = lazy_import_cherie_core("safety")
        with MockHttpServer() as srv:
            urls = [
                f"{srv.base_url}/ok",
                f"{srv.base_url}/head-405",
                f"{srv.base_url}/error-404",
            ]
            res = safety_mod.verify_urls_live(urls, timeout=3)
            self.assertEqual(res[f"{srv.base_url}/ok"], 200)
            self.assertEqual(res[f"{srv.base_url}/head-405"], 200)
            self.assertEqual(res[f"{srv.base_url}/error-404"], 404)

    def test_f6_t1_verify_bug_report_grounding_valid_py_and_js(self):
        grounding_mod = lazy_import_cherie_core("grounding")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / "calc.py").write_text(
                    "def divide(a, b):\n    return a / b\n",
                    encoding="utf-8",
                )
                (ws / "worker.js").write_text(
                    "async function processItem(item) {\n  return item.id;\n}\n",
                    encoding="utf-8",
                )

                report = (
                    "## Confirmed Bugs\n\n"
                    "### [H1] Zero division in `divide`\n"
                    "- **File:** `calc.py` (lines 1-2)\n"
                    "- **Symbol:** `divide`\n"
                    "- **Severity:** High\n"
                    "```python\n"
                    "def divide(a, b):\n"
                    "    return a / b\n"
                    "```\n\n"
                    "### [M1] Null item in `processItem`\n"
                    "- **File:** `worker.js` (lines 1-3)\n"
                    "- **Symbol:** `processItem`\n"
                    "- **Severity:** Medium\n"
                    "```javascript\n"
                    "async function processItem(item) {\n"
                    "  return item.id;\n"
                    "}\n"
                    "```\n"
                )
                res = grounding_mod.verify_bug_report_grounding(
                    report,
                    workspace_root=str(ws),
                    read_files_seen={"calc.py", "worker.js"},
                )
                self.assertTrue(res["ok"], msg=res["errors"])
                self.assertEqual(res["checked_findings"], 2)
                self.assertEqual(len(res["valid_findings"]), 2)
                self.assertEqual(res["failed_findings"], [])

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f6_t2_resolve_in_workspace_traversal_sibling_and_abs_escape(self):
        safety_mod = lazy_import_cherie_core("safety")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as parent_tmp:
            ws = Path(parent_tmp) / "ws"
            sibling = Path(parent_tmp) / "ws_evil"
            ws.mkdir()
            sibling.mkdir()
            with patch_cherie_runtime(home_tmp, ws):
                for bad in ("../outside.txt", "../ws_evil/secret.txt", "/etc/passwd"):
                    out = safety_mod.resolve_in_workspace(bad)
                    self.assertTrue(out.startswith("[ERROR]"), msg=f"Allowed escape path {bad}: {out}")

                # Relative path when cwd != WORKSPACE_ROOT must also be blocked
                os.chdir(sibling)
                out_cwd = safety_mod.resolve_in_workspace("secret.txt")
                self.assertTrue(out_cwd.startswith("[ERROR]"), msg=out_cwd)

    def test_f6_t2_validate_file_syntax_broken_py_json_sh(self):
        safety_mod = lazy_import_cherie_core("safety")
        py_err = safety_mod._validate_file_syntax("bad.py", "def broken(:\n    pass\n")
        self.assertIsNotNone(py_err)
        self.assertTrue(py_err.startswith("[SYNTAX ERROR]"))

        json_err = safety_mod._validate_file_syntax("bad.json", '{"unclosed": [1, 2}')
        self.assertIsNotNone(json_err)
        self.assertTrue(json_err.startswith("[SYNTAX ERROR]"))

        sh_err = safety_mod._validate_file_syntax("bad.sh", "if [ 1 -eq 1 ]; then\n  echo hi\n")
        self.assertIsNotNone(sh_err)
        self.assertTrue(sh_err.startswith("[SYNTAX ERROR]"))

    def test_f6_t2_verify_plan_blocks_all_8_anti_patterns(self):
        safety_mod = lazy_import_cherie_core("safety")
        bad_plan = """# Setup Plan (2024/2025)

## Option 1: Fast
Visit https://git.io/legacy-script and https://unverified.vendor.example/setup and https://dead.vendor.example/v1.tgz

## Option 2: Docker
```bash
curl -sSL https://unverified.vendor.example/install.sh | sudo bash
sudo ufw allow 8080/tcp
sudo ufw enable
docker run -d --name caddy -p 443:443 -p 8000:8000 caddy:latest
docker run -d --name xray -p 443:443 -p 9443:9443 xray:latest
```

## Option 3: Manual
See above.
"""
        res = safety_mod.verify_plan_and_commands(
            bad_plan,
            verified_urls=set(),
            current_year=2026,
            failed_urls={"https://dead.vendor.example/v1.tgz": "HTTP 404"},
        )
        self.assertFalse(res["ok"])
        blob = "\n".join(res["errors"])
        self.assertIn("git.io/legacy-script", blob)
        self.assertIn("Unverified external URL", blob)
        self.assertIn("HTTP 404", blob)
        self.assertIn("ufw enable", blob)
        self.assertIn("Unsafe remote script execution", blob)
        self.assertIn("127.0.0.1:8000:8000", blob)
        self.assertIn("Stale year framing", blob)
        self.assertIn("Bloated multi-option plan", blob)
        self.assertIn("Port collision detected", blob)
        self.assertIn("Incomplete firewall rules", blob)

    def test_f6_t2_grounding_blocks_missing_file_unread_file_invented_symbol_and_paraphrase(self):
        grounding_mod = lazy_import_cherie_core("grounding")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / "routes").mkdir()
                (ws / "models").mkdir()
                (ws / "routes" / "user.py").write_text(
                    "def create_user(email):\n"
                    "    return save_user(email)\n\n"
                    "def helper_fn():\n"
                    "    return True\n",
                    encoding="utf-8",
                )
                (ws / "models" / "user_model.py").write_text(
                    "def before_save(email):\n"
                    "    return email.strip().lower()\n",
                    encoding="utf-8",
                )

                bad_report = (
                    "## Confirmed Bugs\n\n"
                    "### [C1] Missing file bug\n"
                    "- **File:** `ghost.py` (lines 1-3)\n"
                    "```python\n"
                    "x = 1\n"
                    "```\n\n"
                    "### [H1] Unread & bad line & invented symbol & paraphrase & cross-file negative\n"
                    "- **File:** `routes/user.py` (lines 90-99)\n"
                    "- **Symbol:** `nonexistent_fn`\n"
                    "`email` normalization is not enforced on write.\n"
                    "```python\n"
                    "def create_user(email):\n"
                    "    return totally_paraphrased()\n"
                    "```\n"
                )
                res = grounding_mod.verify_bug_report_grounding(
                    bad_report,
                    workspace_root=str(ws),
                    read_files_seen=set(),
                )
                self.assertFalse(res["ok"])
                blob = "\n".join(res["errors"])
                self.assertIn("does not exist in workspace", blob)
                self.assertIn("were not read with `read_file`", blob)
                self.assertIn("out of bounds", blob)
                self.assertIn("nonexistent_fn", blob)
                self.assertIn("does not appear verbatim", blob)
                self.assertIn("Cross-file negative claim", blob)

    def test_f6_t2_grounding_accepts_ellipsis_and_ignores_fix_section(self):
        grounding_mod = lazy_import_cherie_core("grounding")
        with tempfile.TemporaryDirectory() as home_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with patch_cherie_runtime(home_tmp, ws_tmp):
                ws = Path(ws_tmp).resolve()
                (ws / "svc.py").write_text(
                    "def run_job(x):\n"
                    "    a = x + 1\n"
                    "    b = a * 2\n"
                    "    return b / 0\n",
                    encoding="utf-8",
                )
                report = (
                    "## Confirmed Bugs\n\n"
                    "### [H1] Division by zero in `run_job`\n"
                    "- **File:** `svc.py` (lines 1-4)\n"
                    "- **Symbol:** `run_job`\n"
                    "```python\n"
                    "def run_job(x):\n"
                    "    ...\n"
                    "    return b / 0\n"
                    "```\n\n"
                    "**Fix:**\n"
                    "```python\n"
                    "def run_job(x):\n"
                    "    return brand_new_safe_helper(x)\n"
                    "```\n"
                )
                res = grounding_mod.verify_bug_report_grounding(
                    report,
                    workspace_root=str(ws),
                    read_files_seen={"svc.py"},
                )
                self.assertTrue(res["ok"], msg=res["errors"])


if __name__ == "__main__":
    unittest.main()
