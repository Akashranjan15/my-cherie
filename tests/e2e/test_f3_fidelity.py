import ast
import hashlib
import inspect
import unittest

from helpers import (
    CHERIE_BIN,
    CHERIE_CORE_DIR,
    EXPECTED_MODULES,
    lazy_import_cherie_core,
    load_baseline_manifest,
)


def _collect_package_asts():
    """Parses all 11 cherie_core/*.py files and extracts top-level functions, classes (incl. try-blocks), and assigns."""
    assert CHERIE_CORE_DIR.is_dir(), f"cherie_core/ does not exist at {CHERIE_CORE_DIR}"
    missing = [m for m in EXPECTED_MODULES if not (CHERIE_CORE_DIR / m).is_file()]
    assert not missing, f"Missing cherie_core modules: {missing}"

    sources = {}
    trees = {}
    funcs = {}      # name -> list[(mod_name, FunctionDef)]
    classes = {}    # name -> list[(mod_name, ClassDef)]
    assigns = {}    # name -> list[(mod_name, Assign)]

    for fname in EXPECTED_MODULES:
        mod_name = fname[:-3]
        src = (CHERIE_CORE_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(CHERIE_CORE_DIR / fname))
        sources[mod_name] = src
        trees[mod_name] = tree

        def _visit_top_container(nodes):
            for node in nodes:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    funcs.setdefault(node.name, []).append((mod_name, node))
                elif isinstance(node, ast.ClassDef):
                    classes.setdefault(node.name, []).append((mod_name, node))
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            assigns.setdefault(tgt.id, []).append((mod_name, node))
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    if isinstance(node.target, ast.Name):
                        assigns.setdefault(node.target.id, []).append((mod_name, node))
                elif isinstance(node, ast.Try):
                    _visit_top_container(node.body)
                    _visit_top_container(node.orelse)
                    _visit_top_container(node.finalbody)
                    for h in node.handlers:
                        _visit_top_container(h.body)

        _visit_top_container(tree.body)

    return sources, trees, funcs, classes, assigns


def _canonical_signature(node):
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({ast.unparse(node.args)}){ret}:"


class TestF3RefactorFidelity(unittest.TestCase):
    """F3: Pure refactor fidelity (R2) against pre-refactor baseline_manifest.json."""

    # --- Tier 1: Happy Path (5 tests) ---

    def test_f3_t1_exact_symbol_count_and_no_duplicates(self):
        baseline = load_baseline_manifest()
        _, _, funcs, classes, _ = _collect_package_asts()

        expected_funcs = set(baseline["functions"].keys())
        expected_classes = set(baseline["classes"].keys())
        self.assertEqual(len(expected_funcs), 108)
        self.assertEqual(len(expected_classes), 7)

        missing_funcs = sorted(expected_funcs - set(funcs.keys()))
        self.assertEqual(missing_funcs, [], f"Missing pre-refactor functions: {missing_funcs}")

        dup_funcs = {fn: [m for m, _ in locs] for fn in expected_funcs if len(locs := funcs.get(fn, [])) != 1}
        self.assertEqual(dup_funcs, {}, f"Functions not in exactly one module: {dup_funcs}")

        missing_classes = sorted(expected_classes - set(classes.keys()))
        self.assertEqual(missing_classes, [], f"Missing pre-refactor classes: {missing_classes}")

        dup_classes = {cn: [m for m, _ in locs] for cn in expected_classes if len(locs := classes.get(cn, [])) != 1}
        self.assertEqual(dup_classes, {}, f"Classes not in exactly one module: {dup_classes}")

    def test_f3_t1_function_signatures_preserved(self):
        baseline = load_baseline_manifest()
        _, _, funcs, classes, _ = _collect_package_asts()

        mismatches = []
        for fn_name, spec in baseline["functions"].items():
            locs = funcs.get(fn_name, [])
            if len(locs) != 1:
                mismatches.append(f"{fn_name}: found {len(locs)} times")
                continue
            mod_name, node = locs[0]
            actual_sig = _canonical_signature(node)
            if actual_sig != spec["signature"]:
                mismatches.append(f"{mod_name}.{fn_name}: expected {spec['signature']!r}, got {actual_sig!r}")

        for cls_name, cls_spec in baseline["classes"].items():
            cls_locs = classes.get(cls_name, [])
            if len(cls_locs) != 1:
                mismatches.append(f"class {cls_name}: found {len(cls_locs)} times")
                continue
            mod_name, cls_node = cls_locs[0]
            actual_methods = {
                n.name: n for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for m_name, m_spec in cls_spec["methods"].items():
                if m_name not in actual_methods:
                    mismatches.append(f"{mod_name}.{cls_name}.{m_name}: missing method")
                    continue
                actual_sig = _canonical_signature(actual_methods[m_name])
                if actual_sig != m_spec["signature"]:
                    mismatches.append(
                        f"{mod_name}.{cls_name}.{m_name}: expected {m_spec['signature']!r}, got {actual_sig!r}"
                    )

        self.assertEqual(mismatches, [], "\n".join(mismatches[:20]))

    def test_f3_t1_docstrings_preserved(self):
        baseline = load_baseline_manifest()
        _, _, funcs, classes, _ = _collect_package_asts()

        mismatches = []
        for fn_name, spec in baseline["functions"].items():
            if not spec.get("docstring_sha256"):
                continue
            locs = funcs.get(fn_name, [])
            if len(locs) != 1:
                mismatches.append(f"{fn_name}: missing/duplicate")
                continue
            _, node = locs[0]
            ds = ast.get_docstring(node, clean=False) or ""
            actual_sha = hashlib.sha256(ds.encode("utf-8")).hexdigest()
            if actual_sha != spec["docstring_sha256"]:
                mismatches.append(f"Function {fn_name} docstring modified")

        for cls_name, cls_spec in baseline["classes"].items():
            cls_locs = classes.get(cls_name, [])
            if len(cls_locs) != 1:
                mismatches.append(f"Class {cls_name}: missing/duplicate")
                continue
            _, cls_node = cls_locs[0]
            if cls_spec.get("docstring_sha256"):
                ds = ast.get_docstring(cls_node, clean=False) or ""
                if hashlib.sha256(ds.encode("utf-8")).hexdigest() != cls_spec["docstring_sha256"]:
                    mismatches.append(f"Class {cls_name} docstring modified")
            actual_methods = {
                n.name: n for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for m_name, m_spec in cls_spec["methods"].items():
                if not m_spec.get("docstring_sha256"):
                    continue
                m_node = actual_methods.get(m_name)
                if m_node is None:
                    mismatches.append(f"Method {cls_name}.{m_name} missing")
                    continue
                ds = ast.get_docstring(m_node, clean=False) or ""
                if hashlib.sha256(ds.encode("utf-8")).hexdigest() != m_spec["docstring_sha256"]:
                    mismatches.append(f"Method {cls_name}.{m_name} docstring modified")

        self.assertEqual(mismatches, [], "\n".join(mismatches[:20]))

    def test_f3_t1_module_assignments_and_constants_preserved(self):
        baseline = load_baseline_manifest()
        _, _, _, _, assigns = _collect_package_asts()

        expected_assigns = set(baseline["assignments"].keys())
        missing = sorted(expected_assigns - set(assigns.keys()))
        self.assertEqual(missing, [], f"Missing top-level constants/globals: {missing}")

        config_mod = lazy_import_cherie_core("config")
        ui_mod = lazy_import_cherie_core("ui")
        tools_mod = lazy_import_cherie_core("tools")
        api_mod = lazy_import_cherie_core("api")
        loop_mod = lazy_import_cherie_core("agent_loop")

        consts = baseline["evaluated_constants"]
        self.assertEqual(config_mod.VERSION, consts["VERSION"])
        self.assertEqual(config_mod.DEFAULT_CONFIG, consts["DEFAULT_CONFIG"])
        self.assertEqual(sorted(config_mod.COST_PER_1M_TOKENS.keys()), sorted(consts["COST_PER_1M_TOKENS_KEYS"]))
        self.assertEqual(sorted(ui_mod.THEMES.keys()), sorted(consts["THEMES_KEYS"]))
        self.assertEqual(sorted(ui_mod.THEME_DESCRIPTIONS.keys()), sorted(consts["THEME_DESCRIPTIONS_KEYS"]))
        self.assertEqual(len(ui_mod.SLASH_COMMANDS_META), consts["SLASH_COMMANDS_META_COUNT"])
        self.assertEqual(len(ui_mod.SETTINGS_OPTIONS), consts["SETTINGS_OPTIONS_COUNT"])
        self.assertEqual(len(tools_mod.TOOLS_SCHEMA), consts["TOOLS_SCHEMA_COUNT"])
        self.assertIsNotNone(api_mod.NVIDIA_RATE_LIMITER)
        self.assertIn("RIGOROUS AUTONOMY", loop_mod.BASE_SYSTEM_PROMPT)

    def test_f3_t1_inline_comments_preserved(self):
        baseline = load_baseline_manifest()
        sources, _, _, _, _ = _collect_package_asts()
        combined_src = "\n".join(sources.values())

        critical_comments = [
            "# Global workspace root - defaults to current working directory",
            "# FEATURE B: Tab-complete image/video paths",
            "# Use os.path.abspath and Path.is_relative_to to prevent sibling-prefix escapes",
            "# Do NOT call record_done() on 429 — it would reset the cooldown",
            "# Anti-Loop & Repetition Circuit Breaker",
            "# Smart Context Compaction: ONLY prune older tool outputs under genuine token/length pressure,",
            "# Drop timestamps older than 60s",
        ]
        for comment in critical_comments:
            self.assertIn(comment, combined_src, f"Critical inline comment missing: {comment!r}")

        non_divider_comments = [
            c["text"]
            for c in baseline["comments"]
            if c["text"].strip("#= ").strip()
        ]
        missing = [c for c in non_divider_comments if c not in combined_src]
        preserved = len(non_divider_comments) - len(missing)
        self.assertEqual(
            missing,
            [],
            f"Only {preserved}/{len(non_divider_comments)} baseline comments preserved; missing={missing[:10]}",
        )

    # --- Tier 2: Boundary / Corner / Negative (5 tests) ---

    def test_f3_t2_no_function_left_in_entry_point(self):
        baseline = load_baseline_manifest()
        entry_tree = ast.parse(CHERIE_BIN.read_text(encoding="utf-8"))
        entry_defs = {
            n.name for n in ast.walk(entry_tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        leaked_funcs = sorted(entry_defs & set(baseline["functions"].keys()))
        leaked_classes = sorted(entry_defs & set(baseline["classes"].keys()))
        self.assertEqual(leaked_funcs, [], f"Monolith functions left in entry point: {leaked_funcs}")
        self.assertEqual(leaked_classes, [], f"Monolith classes left in entry point: {leaked_classes}")

    def test_f3_t2_exact_tools_schema_23_names_and_required_fields(self):
        baseline = load_baseline_manifest()
        tools_mod = lazy_import_cherie_core("tools")
        actual_names = [t["function"]["name"] for t in tools_mod.TOOLS_SCHEMA]
        self.assertEqual(len(actual_names), 23)
        self.assertEqual(actual_names, baseline["evaluated_constants"]["TOOLS_SCHEMA_NAMES"])

        expected_required = {
            "list_directory": [],
            "read_file": ["path"],
            "write_file": ["path", "content"],
            "edit_file": ["path", "target", "replacement"],
            "search_files": ["query"],
            "find_files": ["pattern"],
            "run_command": ["command"],
            "remember_fact": ["fact"],
            "learn_lesson": ["trigger", "mistake_or_issue", "correction_rule"],
            "consult_specialist": ["specialist_role", "task"],
            "inspect_image": ["path"],
            "analyze_video": ["path"],
            "web_search": ["query"],
            "fetch_url": ["url"],
            "delete_file": ["path"],
            "move_file": ["source", "destination"],
            "git_log": [],
            "http_request": ["url"],
            "patch_file": ["path", "patch_text"],
            "list_processes": [],
            "read_env_file": [],
            "ask_user": [],
            "finish_task": ["summary"],
        }
        for spec in tools_mod.TOOLS_SCHEMA:
            fn = spec["function"]
            req = fn["parameters"].get("required", [])
            self.assertEqual(req, expected_required[fn["name"]], f"Required mismatch for {fn['name']}")

    def test_f3_t2_no_duplicate_defs_across_modules(self):
        _, _, funcs, classes, _ = _collect_package_asts()
        dup_funcs = {k: [m for m, _ in v] for k, v in funcs.items() if len(v) > 1}
        dup_classes = {k: [m for m, _ in v] for k, v in classes.items() if len(v) > 1}
        self.assertEqual(dup_funcs, {}, f"Duplicate top-level functions across modules: {dup_funcs}")
        self.assertEqual(dup_classes, {}, f"Duplicate top-level classes across modules: {dup_classes}")

    def test_f3_t2_all_default_config_keys_and_themes_exact(self):
        baseline = load_baseline_manifest()
        config_mod = lazy_import_cherie_core("config")
        ui_mod = lazy_import_cherie_core("ui")

        self.assertEqual(config_mod.DEFAULT_CONFIG, baseline["evaluated_constants"]["DEFAULT_CONFIG"])
        self.assertEqual(set(ui_mod.THEMES.keys()), {"default", "dracula", "nord", "github", "monokai", "solarized"})
        for name, palette in ui_mod.THEMES.items():
            self.assertEqual(len(palette), 14, f"Theme {name} palette size changed: {len(palette)}")

    def test_f3_t2_no_global_keyword_or_signature_drift(self):
        _, trees, _, _, _ = _collect_package_asts()
        pkg_globals = set()
        for mod_name, tree in trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.Global):
                    pkg_globals.add((mod_name, tuple(sorted(node.names))))
        self.assertEqual(
            pkg_globals,
            {("config", ("_CLI_ARGS",))},
            f"Unexpected `global` keyword usage in cherie_core: {pkg_globals}",
        )

        entry_tree = ast.parse(CHERIE_BIN.read_text(encoding="utf-8"))
        entry_globals = [
            tuple(node.names) for node in ast.walk(entry_tree) if isinstance(node, ast.Global)
        ]
        self.assertEqual(entry_globals, [], f"Unexpected `global` keyword in entry point: {entry_globals}")

        loop_mod = lazy_import_cherie_core("agent_loop")
        sig_main = inspect.signature(loop_mod.main)
        self.assertEqual(len(sig_main.parameters), 0, f"main() signature drifted: {sig_main}")

        sig_loop = inspect.signature(loop_mod.run_agent_loop)
        params = list(sig_loop.parameters.values())
        self.assertEqual(
            [p.name for p in params],
            ["task", "config", "memory", "checkpoint_mgr", "tracker", "max_iterations", "history", "subagent_mgr"],
        )
        self.assertIsNone(params[5].default)
        self.assertIsNone(params[6].default)
        self.assertIsNone(params[7].default)


if __name__ == "__main__":
    unittest.main()
