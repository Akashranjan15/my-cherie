"""Grounding verification helpers for bug reports and code citations."""

import ast
import os
import re
from pathlib import Path

from . import config

_GROUNDING_IGNORE_DIRS = {".git", ".cherie", "node_modules", "__pycache__", ".venv", "dist", "build", ".pytest_cache"}
_GROUNDING_SKIP_SECTIONS = (
    "overview", "summary", "architectural", "improvement", "suggestion",
    "design risk", "priority", "safeguard", "verified active", "table",
    "recommendation", "conclusion"
)
_GROUNDING_BUG_SECTIONS = (
    "bug", "critical", "high", "medium", "low", "vulnerab", "defect", "issue", "finding"
)
_GROUNDING_SKIP_TOKENS = {
    "none", "true", "false", "null", "undefined", "select", "insert", "update",
    "delete", "from", "where", "order", "limit", "offset", "unique", "primary",
    "conflict", "exception", "attributeerror", "attributeerrors", "valueerror",
    "keyerror", "typeerror", "runtimeerror", "oserror", "indexerror", "get", "post",
    "put", "patch", "http", "https", "json", "html", "xml", "csv", "utc", "iso",
    "api", "url", "cli", "sql", "sqlite", "sqlite3", "dict", "list", "set", "str",
    "int", "float", "bool", "tuple", "bytes", "any", "try", "except", "finally",
    "async", "await", "def", "class", "return", "import", "with", "for", "while",
    "if", "else", "elif", "and", "or", "not", "in", "is", "lambda", "pass",
    "raise", "yield", "self", "cls", "args", "kwargs", "stdout", "stderr",
    "stdin", "eof", "utf-8", "ascii", "n/a", "todo", "fixme", "high", "medium",
    "low", "critical", "info", "debug", "warning", "error"
}
_SOURCE_EXTS = (".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".rb", ".php", ".c", ".cpp", ".h", ".sql", ".sh", ".json", ".yaml", ".yml", ".toml")


def is_bug_report_target(path, content):
    """Returns True when a file write or final summary represents a code bug/audit report."""
    text = content or ""
    name = Path(path or "").name.lower()
    if name.endswith(".md") and any(k in name for k in ("bug", "audit", "vulnerab", "security_report")):
        return True
    has_bug_heading = bool(re.search(
        r"(?im)^##+\s*(?:confirmed\s+bugs|critical\s+bugs|bugs\s+found|bug\s+analysis|high\s+severity|security\s+vulnerabilities)\b",
        text,
    ))
    has_structured_finding = bool(
        re.search(r"(?im)^###\s+(?:\[?(?:[CHML]\d+|BUG[-_]?\d+|\d+)\]?(?:[:.\s\-]|$))", text)
        and re.search(r"(?im)^[-*]?\s*\*\*(?:file|severity)\s*:\*\*", text)
    )
    return has_bug_heading or has_structured_finding


def _normalize_ws_rel(path_str, ws_root):
    """Normalizes a workspace file path (relative or absolute) to POSIX relative path."""
    s = os.path.expanduser(str(path_str).strip())
    ws = Path(ws_root).resolve()
    try:
        p = Path(s) if os.path.isabs(s) else (ws / s)
        return p.resolve().relative_to(ws).as_posix()
    except Exception:
        return s[2:] if s.startswith("./") else s

def _iter_workspace_files(ws_root):
    """Yields (rel_posix, Path) for non-ignored files under workspace root."""
    ws = Path(ws_root).resolve()
    for root, dirs, files in os.walk(ws):
        dirs[:] = [d for d in dirs if d not in _GROUNDING_IGNORE_DIRS]
        for fname in files:
            fpath = Path(root) / fname
            yield fpath.relative_to(ws).as_posix(), fpath


def _resolve_cited_file_paths(raw_refs, ws_root, all_ws_files=None):
    """
    Resolves cited file strings/globs against ws_root.
    Returns (resolved_paths_dict {rel_posix: Path}, unresolved_refs list, had_wildcard bool).
    """
    ws = Path(ws_root).resolve()
    if all_ws_files is None:
        all_ws_files = list(_iter_workspace_files(ws))
    resolved = {}
    unresolved = []
    had_wildcard = False

    for raw in raw_refs:
        ref = raw.strip().strip("`'\"()[].,;:")
        if not ref or ref.startswith(("http://", "https://")):
            continue
        if ref.startswith("./"):
            ref = ref[2:]
        if "*" in ref or "?" in ref:
            had_wildcard = True
            pat = ref.lstrip("/")
            matched = False
            for rel_posix, fpath in all_ws_files:
                if Path(rel_posix).match(pat) or (fpath.name and Path(fpath.name).match(Path(pat).name) and Path(pat).parent.name in ("", ".", Path(rel_posix).parent.name)):
                    resolved[rel_posix] = fpath
                    matched = True
            if not matched:
                # Fallback: match suffix path segments
                for rel_posix, fpath in all_ws_files:
                    if rel_posix.endswith(pat.replace("*", "")) or (pat.startswith("sources/") and "/sources/" in f"/{rel_posix}"):
                        resolved[rel_posix] = fpath
                        matched = True
            if not matched:
                unresolved.append(ref)
            continue

        direct = (ws / ref).resolve()
        if direct.is_file():
            try:
                rel = direct.relative_to(ws).as_posix()
            except ValueError:
                rel = ref
            resolved[rel] = direct
            continue

        matches = [
            (rel_posix, fpath)
            for rel_posix, fpath in all_ws_files
            if rel_posix == ref or rel_posix.endswith("/" + ref) or fpath.name == ref
        ]
        if matches:
            for rel_posix, fpath in matches:
                resolved[rel_posix] = fpath
        else:
            unresolved.append(ref)

    return resolved, unresolved, had_wildcard


def _extract_python_symbols(source_text):
    """Extracts defined/imported/attribute symbol names from Python source via AST."""
    symbols = set()
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return symbols
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Name):
            symbols.add(node.id)
        elif isinstance(node, ast.Attribute):
            symbols.add(node.attr)
        elif isinstance(node, ast.alias):
            symbols.add(node.asname or node.name.split(".")[0])
    return symbols


def _extract_js_symbols(source_text):
    """Extracts function, method, export, class, and property identifiers from JS/TS source."""
    symbols = set()
    for pat in (
        r"\b(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(",
        r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>",
        r"\b(?:exports|module\.exports)\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=",
        r"\bclass\s+([A-Za-z_$][A-Za-z0-9_$]*)",
        r"(?m)^\s*(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\([^;{}]*\)\s*\{",
        r"(?m)^\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*:\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>|\{)",
    ):
        for m in re.finditer(pat, source_text):
            name = m.group(1)
            if name not in ("if", "else", "for", "while", "switch", "catch", "try", "finally", "return", "new"):
                symbols.add(name)
    return symbols


def _find_enclosing_symbol(file_text, line_num, rel_path=""):
    """Returns the enclosing function/method name at 1-based line_num, or None if top-level/unknown."""
    if not file_text or not line_num or line_num < 1:
        return None
    if rel_path.endswith(".py"):
        try:
            tree = ast.parse(file_text)
            best = None
            best_span = 10**9
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = getattr(node, "lineno", 0)
                    end = getattr(node, "end_lineno", start)
                    if start <= line_num <= end and (end - start) < best_span:
                        best = node.name
                        best_span = end - start
            return best
        except SyntaxError:
            pass

    lines = file_text.splitlines()
    # Brace-depth scan for JS/TS/C-like languages tracking top-level/class function scopes
    scope_stack = []
    brace_depth = 0
    _CTRL = {"if", "else", "for", "while", "switch", "catch", "try", "finally", "do"}
    func_pats = (
        re.compile(r"(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\("),
        re.compile(r"(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"),
        re.compile(r"(?:exports|module\.exports)\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>)"),
        re.compile(r"^\s*(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\([^;{}]*\)\s*\{"),
    )
    for idx, raw in enumerate(lines[:line_num], start=1):
        stripped = raw.strip()
        if not stripped.startswith(("//", "/*", "*")):
            for pat in func_pats:
                m = pat.search(raw)
                if m and m.group(1) not in _CTRL:
                    scope_stack.append((m.group(1), brace_depth + 1 if "{" in raw else brace_depth))
                    break
        opens = raw.count("{")
        closes = raw.count("}")
        brace_depth = max(0, brace_depth + opens - closes)
        while scope_stack and brace_depth < scope_stack[-1][1] and idx < line_num:
            scope_stack.pop()
    return scope_stack[-1][0] if scope_stack else None


def _normalize_code_line_for_match(raw_line, strip_inline_comment=False):
    stripped = raw_line.strip()
    if not stripped or stripped in ("...", "# ...", "// ..."):
        return ""
    if stripped.startswith(("#", "//", "/*", "*")):
        return ""
    if strip_inline_comment:
        if "  #" in stripped:
            stripped = stripped.split("  #", 1)[0].rstrip()
        elif "#" in stripped and not re.search(r"['\"].*#.*['\"]", stripped):
            stripped = stripped.split("#", 1)[0].rstrip()
        if "  //" in stripped:
            stripped = stripped.split("  //", 1)[0].rstrip()
        elif "//" in stripped and not re.search(r"https?://|['\"].*//.*['\"]", stripped):
            stripped = stripped.split("//", 1)[0].rstrip()
    return " ".join(stripped.split())


def _locate_snippet_in_file(snippet_text, file_text):
    """
    Matches snippet_text strictly (ignoring indentation, blank lines, and comment-only lines)
    against contiguous code chunks in file_text (allowing explicit `...` ellipsis breaks).
    Returns (matched: bool, first_unmatched_line: str, start_line: int|None, end_line: int|None).
    """
    chunks = [[]]
    for raw_line in snippet_text.splitlines():
        s = raw_line.strip()
        if s in ("...", "# ...", "// ..."):
            if chunks[-1]:
                chunks.append([])
            continue
        norm = _normalize_code_line_for_match(raw_line, strip_inline_comment=False)
        norm_stripped = _normalize_code_line_for_match(raw_line, strip_inline_comment=True)
        if len(norm) >= 4 or len(norm_stripped) >= 4:
            chunks[-1].append((norm, norm_stripped))
    chunks = [c for c in chunks if c]
    if not chunks:
        return True, "", None, None

    file_code_lines = []
    for lineno, raw_fl in enumerate(file_text.splitlines(), start=1):
        norm_fl = _normalize_code_line_for_match(raw_fl, strip_inline_comment=False)
        if norm_fl:
            file_code_lines.append((lineno, norm_fl))
    if not file_code_lines:
        return False, chunks[0][0][0], None, None

    file_joined = " ".join(norm_fl for _, norm_fl in file_code_lines)

    def _line_ok(pair, fline):
        raw_c, clean_c = pair
        return (len(raw_c) >= 4 and raw_c in fline) or (len(clean_c) >= 4 and clean_c in fline)

    first_chunk = chunks[0]
    if len(chunks) == 1 and len(first_chunk) == 1:
        pair = first_chunk[0]
        for lineno, fl in file_code_lines:
            if _line_ok(pair, fl):
                return True, "", lineno, lineno
        probe = pair[1] if len(pair[1]) >= 4 else pair[0]
        if len(probe) >= 12 and probe in file_joined:
            # Find approximate start/end lines spanning wrapped line match
            for i in range(len(file_code_lines)):
                acc = ""
                for j in range(i, min(len(file_code_lines), i + 6)):
                    acc = (acc + " " + file_code_lines[j][1]).strip()
                    if probe in acc:
                        return True, "", file_code_lines[i][0], file_code_lines[j][0]
        return False, pair[0], None, None

    # Match chunks in order; within a contiguous chunk lines must match consecutively
    search_start = 0
    matched_start = None
    matched_end = None
    for chunk in chunks:
        found_chunk = False
        for s_idx in range(search_start, len(file_code_lines) - len(chunk) + 1):
            if all(_line_ok(chunk[k], file_code_lines[s_idx + k][1]) for k in range(len(chunk))):
                if matched_start is None:
                    matched_start = file_code_lines[s_idx][0]
                matched_end = file_code_lines[s_idx + len(chunk) - 1][0]
                search_start = s_idx + len(chunk)
                found_chunk = True
                break
        if not found_chunk:
            return False, chunk[0][0], None, None

    return True, "", matched_start, matched_end


def _verify_snippet_in_files(snippet_text, file_texts):
    """
    Verifies whether a quoted code snippet appears verbatim (ignoring indentation,
    blank lines, and comment-only lines) in at least one cited file.
    Returns (matched: bool, first_unmatched_line: str).
    """
    first_missed = ""
    for ftext in file_texts:
        ok, missed, _, _ = _locate_snippet_in_file(snippet_text, ftext)
        if ok:
            return True, ""
        if not first_missed:
            first_missed = missed
    return False, first_missed


def _extract_bug_sections(report_text):
    """Parses markdown report into (preface, sections) identifying bug-finding subsections."""
    lines = report_text.splitlines(keepends=True)
    sections = []
    current_h2 = ""
    cur_header = ""
    cur_lines = []
    cur_h2_for_sec = ""
    in_subsection = False
    preface_lines = []

    def _flush():
        if cur_header:
            sections.append({
                "h2": cur_h2_for_sec,
                "header": cur_header,
                "body": "".join(cur_lines),
                "raw": cur_header + "".join(cur_lines),
            })

    for line in lines:
        m_h2 = re.match(r"^##\s+(.+)$", line)
        m_h3 = re.match(r"^###\s+(.+)$", line)
        if m_h2:
            _flush()
            cur_header = ""
            cur_lines = []
            in_subsection = False
            current_h2 = m_h2.group(1).strip()
            if not sections:
                preface_lines.append(line)
            else:
                sections.append({"h2": current_h2, "header": line, "body": "", "raw": line, "is_h2_divider": True})
        elif m_h3:
            _flush()
            cur_header = line
            cur_lines = []
            cur_h2_for_sec = current_h2
            in_subsection = True
        else:
            if in_subsection:
                cur_lines.append(line)
            elif not sections:
                preface_lines.append(line)
            else:
                sections.append({"h2": current_h2, "header": "", "body": line, "raw": line, "is_passthrough": True})

    _flush()
    return "".join(preface_lines), sections


_NEGATIVE_CLAIM_RE = re.compile(
    r"\b(?:"
    r"not\s+(?:enforced|validated|normalized|sanitized|checked|verified|trimmed|lowercased|hashed|guarded|protected|restricted|applied|saved)"
    r"|never\s+(?:enforced|validated|normalized|checked|sanitized|called)"
    r"|(?:missing|lacks?|without|no)\s+(?:server-side\s+|schema\s+|model\s+|write\s+|input\s+)?(?:validation|normalization|enforcement|middleware|hook|guard|check|sanitization|auth(?:entication|orization)?)"
    r"|unenforced\b"
    r")\b",
    re.IGNORECASE,
)


def _extract_finding_id_and_severity(title, body, h2_text=""):
    """Extracts (explicit_id, numeric_id, normalized_severity) from a finding section."""
    explicit_id = None
    m_id = re.match(r"^\s*\[?([CHML]\d+|BUG[-_]?\d+)\]?(?:[:.\s\-]|$)", title)
    if m_id:
        explicit_id = m_id.group(1)
    else:
        m_meta_id = re.search(r"(?im)^[-*]?\s*\*\*(?:finding\s+)?id\s*:\*\*\s*`?([CHML]\d+|BUG[-_]?\d+)`?", body)
        if m_meta_id:
            explicit_id = m_meta_id.group(1)

    numeric_id = None
    if not explicit_id:
        m_num = re.match(r"^\s*(\d+)[.:)]\s+", title)
        if m_num:
            numeric_id = m_num.group(1)

    sev = ""
    m_sev = re.search(r"(?im)^[-*]?\s*\*\*severity\s*:\*\*\s*`?([A-Za-z]+)`?", body)
    if m_sev:
        s_raw = m_sev.group(1).strip().lower()
        for lvl in ("critical", "high", "medium", "low"):
            if lvl in s_raw:
                sev = lvl
                break
    if not sev and h2_text:
        h2_l = h2_text.lower()
        for lvl in ("critical", "high", "medium", "low"):
            if lvl in h2_l:
                sev = lvl
                break
    if not sev and explicit_id:
        prefix = explicit_id[0].upper()
        sev = {"C": "critical", "H": "high", "M": "medium", "L": "low"}.get(prefix, "")
    return explicit_id, numeric_id, sev


def _extract_local_imports(file_text, rel_path, ws_root, all_ws_files):
    """Resolves relative/local JS, TS, and Python imports from file_text to workspace relative paths."""
    imported = set()
    cur_dir = (ws_root / rel_path).parent
    raw_specs = []
    for pat in (
        r"""require\(\s*['"]([^'"]+)['"]\s*\)""",
        r"""import\s+[\s\S]*?\s+from\s+['"]([^'"]+)['"]""",
        r"""import\s+['"]([^'"]+)['"]""",
    ):
        raw_specs.extend(re.findall(pat, file_text))

    for spec in raw_specs:
        if not spec.startswith("."):
            continue
        base = (cur_dir / spec).resolve()
        candidates = [base]
        for ext in (".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs", ".py"):
            candidates.append(Path(str(base) + ext))
            candidates.append(base / ("index" + ext))
        for cand in candidates:
            if cand.is_file():
                try:
                    imported.add(cand.relative_to(ws_root).as_posix())
                    break
                except ValueError:
                    pass

    # Python `from pkg.mod import ...`
    if rel_path.endswith(".py"):
        for mod in re.findall(r"(?m)^\s*from\s+([A-Za-z0-9_.]+)\s+import\b", file_text):
            parts = mod.lstrip(".").split(".")
            rel_py = "/".join(parts) + ".py"
            for r_p, _ in all_ws_files:
                if r_p == rel_py or r_p.endswith("/" + rel_py):
                    imported.add(r_p)
    return imported


def _find_uncited_related_guard_files(title, claim_body, resolved_files, file_contents, all_ws_files, ws_root, norm_read):
    """
    Detects cross-file negative claims ('not enforced on write', 'missing validation/normalization', etc.)
    made solely from caller/route files without reading or addressing the corresponding model/schema/middleware file.
    """
    claim_text = f"{title}\n{re.sub(r'```[\\s\\S]*?```', ' ', claim_body)}"
    if not _NEGATIVE_CLAIM_RE.search(claim_text):
        return []

    # Collect claimed field/model/hook identifiers
    claim_idents = set()
    for tok in re.findall(r"`([^`\n]+)`", claim_text):
        t = tok.strip()
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", t) and len(t) >= 4 and t.lower() not in _GROUNDING_SKIP_TOKENS:
            for part in t.split("."):
                if len(part) >= 4 and part.lower() not in _GROUNDING_SKIP_TOKENS:
                    claim_idents.add(part)
    for tok in re.findall(r"\b([a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-zA-Z0-9]{3,}|[a-z]+_[a-z0-9_]+)\b", claim_text):
        if len(tok) >= 4 and tok.lower() not in _GROUNDING_SKIP_TOKENS:
            claim_idents.add(tok)

    imported_rels = set()
    for rel_p, txt in file_contents.items():
        imported_rels.update(_extract_local_imports(txt, rel_p, ws_root, all_ws_files))

    guard_dir_re = re.compile(r"(?:^|/)(?:models?|schemas?|middlewares?|validators?|hooks?|entities?|serializers?)/", re.IGNORECASE)
    guard_code_re = re.compile(r"\b(?:Schema|mongoose\.model|\.pre\s*\(|pre\s*\(\s*['\"]save['\"]|pre\s*\(\s*['\"]validate['\"]|lowercase\s*:|trim\s*:|validator|middleware|before_save|clean_)\b")
    skip_test_re = re.compile(r"(?:^|/)(?:tests?|__tests__|spec|docs?)/|\.(?:test|spec)\.[a-z]+$", re.IGNORECASE)

    reasons = []
    for rel_p, fpath in all_ws_files:
        if rel_p in resolved_files or skip_test_re.search(rel_p):
            continue
        if not any(rel_p.lower().endswith(ext) for ext in (".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".go", ".rb", ".java")):
            continue
        is_imported = rel_p in imported_rels
        is_guard_path = bool(guard_dir_re.search(rel_p))
        if not (is_imported or is_guard_path):
            continue
        try:
            cand_txt = fpath.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        matched_idents = [idn for idn in sorted(claim_idents) if re.search(r"\b" + re.escape(idn) + r"\b", cand_txt)]
        has_guard_construct = bool(guard_code_re.search(cand_txt))
        if not matched_idents and not (is_imported and has_guard_construct):
            continue

        if norm_read is not None and rel_p not in norm_read:
            ident_note = f" (references `{matched_idents[0]}`)" if matched_idents else ""
            reasons.append(
                f"Cross-file negative claim requires reading related model/schema/middleware file '{rel_p}'{ident_note} via `read_file` before claiming enforcement/validation is missing."
            )
        elif has_guard_construct and matched_idents:
            # Even if read or norm_read is None, reject a negative claim against a caller file that ignores an active pre-save/schema/middleware safeguard on the same field
            reasons.append(
                f"Cross-file negative claim ignores active schema/hook/middleware definition for `{matched_idents[0]}` in '{rel_p}'; verify and cite '{rel_p}' if an actual gap remains."
            )
    return reasons


def _rewrite_finding_lines_and_snippets(raw_sec, resolved_files, file_contents, matched_blocks):
    """
    Recalculates cited line ranges (`lines X-Y`) from matched disk locations and replaces
    contiguous verbatim code blocks with exact lines from the cited file.
    """
    if len(resolved_files) != 1 or not matched_blocks:
        return raw_sec
    only_rel, only_txt = next(iter(file_contents.items()))
    disk_lines = only_txt.splitlines()

    best_start = min(b["start_line"] for b in matched_blocks if b.get("start_line"))
    best_end = max(b["end_line"] for b in matched_blocks if b.get("end_line"))
    updated = raw_sec

    # 1. Recalculate cited line range in header / **File:** line
    if best_start and best_end:
        replacement_span = f"lines {best_start}-{best_end}" if best_start != best_end else f"line {best_start}"

        def _replace_lines_in_meta(line):
            return re.sub(r"\blines?\s+\d+(?:\s*[-–]\s*\d+)?", replacement_span, line, flags=re.IGNORECASE)

        out_lines = []
        for ln in updated.splitlines(keepends=True):
            if ln.lstrip().startswith("###") or re.match(r"^\s*[-*]?\s*\*\*files?\s*:\*\*", ln, re.IGNORECASE):
                ln = _replace_lines_in_meta(ln)
            out_lines.append(ln)
        updated = "".join(out_lines)

    # 2. Canonicalize single-chunk contiguous verbatim blocks with exact disk lines
    for b in matched_blocks:
        if not b.get("single_chunk") or not b.get("start_line") or not b.get("end_line"):
            continue
        s_l, e_l = b["start_line"], b["end_line"]
        if 1 <= s_l <= e_l <= len(disk_lines):
            exact_body = "\n".join(disk_lines[s_l - 1:e_l])
            old_block = b["raw_inner"]
            if old_block and old_block in updated and exact_body.strip():
                updated = updated.replace(old_block, exact_body + ("\n" if old_block.endswith("\n") else ""), 1)

    return updated


def _reconcile_non_bug_text(text, valid_findings, failed_findings):
    """
    Updates Executive Summary counts/tables and strips all references to dropped finding IDs
    from non-bug sections (Executive Summary, Recommended Immediate Fixes, priority tables, etc.).
    """
    if not text or not failed_findings:
        return text

    dropped_ids = {f["id"] for f in failed_findings if f.get("id")}
    kept_ids = {f["id"] for f in valid_findings if f.get("id")}
    dropped_nums = {f["num_id"] for f in failed_findings if f.get("num_id")}
    kept_nums = {f["num_id"] for f in valid_findings if f.get("num_id")}

    sev_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for vf in valid_findings:
        s = vf.get("severity")
        if s in sev_counts:
            sev_counts[s] += 1
    total_valid = len(valid_findings)

    id_token_re = re.compile(r"\b([CHML]\d+|BUG[-_]?\d+)\b")

    def _strip_dropped_ids_from_text(s):
        out = s
        for did in sorted(dropped_ids, key=len, reverse=True):
            out = re.sub(r"`?\b" + re.escape(did) + r"\b`?", "", out)
        for dnum in sorted(dropped_nums, key=len, reverse=True):
            out = re.sub(r"\b(?:Bug|Finding)\s*#?" + re.escape(dnum) + r"\b", "", out, flags=re.IGNORECASE)
            out = re.sub(r"(?<!\w)#" + re.escape(dnum) + r"\b", "", out)
        # Tidy punctuation left behind after ID removal
        out = re.sub(r"\(\s*[,;/\s]*\)", "", out)
        out = re.sub(r"\[\s*[,;/\s]*\]", "", out)
        out = re.sub(r",\s*,+", ",", out)
        out = re.sub(r"([(\[:\-])\s*,\s*", r"\1 ", out)
        out = re.sub(r"\s*,\s*([)\]|])", r"\1", out)
        out = re.sub(r"\s{2,}", " ", out)
        out = re.sub(r"\s+,", ",", out)
        return out.strip()

    def _update_count_cell(cell, new_val):
        m = re.match(r"^(\s*\**)(\d+)(\**\s*(?:\([^)]*\))?\s*)$", cell)
        if m:
            return f"{m.group(1)}{new_val}{m.group(3)}"
        return cell

    new_lines = []
    for raw_line in text.splitlines(keepends=True):
        eol = "\n" if raw_line.endswith("\n") else ""
        line = raw_line[:-1] if eol else raw_line
        stripped = line.strip()

        # Markdown table separator line
        if re.match(r"^\|[\s:\-|]+\|$", stripped):
            new_lines.append(raw_line)
            continue

        # Markdown table row
        if stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]:
            cells = line.split("|")
            inner = cells[1:-1]
            row_label = re.sub(r"[*_`\s]+", " ", inner[0]).strip().lower() if inner else ""

            matched_sev = None
            for lvl in ("critical", "high", "medium", "low"):
                if re.match(rf"^{lvl}(?:\s+(?:severity|bugs?|issues?|findings?))?$", row_label):
                    matched_sev = lvl
                    break
            is_total_row = bool(re.match(r"^(?:total|all)(?:\s+(?:confirmed\s+)?(?:bugs?|issues?|findings?))?$", row_label))

            row_ids = set(id_token_re.findall(line))
            row_has_dropped = bool(row_ids & dropped_ids) or any(
                re.search(rf"(?:^|\b)(?:Bug|Finding)?\s*#?{re.escape(dn)}\b", inner[0], re.IGNORECASE)
                for dn in dropped_nums
            )

            if matched_sev or is_total_row:
                target_val = total_valid if is_total_row else sev_counts[matched_sev]
                updated_count = False
                new_inner = []
                for idx_c, cell in enumerate(inner):
                    if idx_c > 0 and not updated_count and re.match(r"^\s*\**\d+\**\s*(?:\([^)]*\))?\s*$", cell):
                        new_inner.append(f" {_update_count_cell(cell, target_val).strip()} ")
                        updated_count = True
                    elif row_has_dropped and (set(id_token_re.findall(cell)) & dropped_ids):
                        cleaned_cell = _strip_dropped_ids_from_text(cell).strip(" ,;-")
                        new_inner.append(f" {cleaned_cell if cleaned_cell else '—'} ")
                    else:
                        new_inner.append(cell)
                new_lines.append("|" + "|".join(new_inner) + "|" + eol)
                continue

            if row_has_dropped and not (row_ids & kept_ids):
                # Drop orphan per-finding table row referencing only dropped IDs
                continue
            elif row_has_dropped:
                line = "|".join(_strip_dropped_ids_from_text(c) if (set(id_token_re.findall(c)) & dropped_ids) else c for c in cells)
                new_lines.append(line + eol)
                continue

        # Bullet / numbered recommendation line
        line_ids = set(id_token_re.findall(line))
        has_num_ref = any(
            re.search(rf"(?:\b(?:Bug|Finding)\s*#?{re.escape(dn)}\b|(?<!\w)#{re.escape(dn)}\b)", line, re.IGNORECASE)
            for dn in dropped_nums
        )
        is_bullet = bool(re.match(r"^\s*(?:[-*]|\d+\.)\s+", line))
        if (line_ids & dropped_ids) or has_num_ref:
            kept_num_ref = any(
                re.search(rf"(?:\b(?:Bug|Finding)\s*#?{re.escape(kn)}\b|(?<!\w)#{re.escape(kn)}\b)", line, re.IGNORECASE)
                for kn in kept_nums
            )
            if is_bullet and not (line_ids & kept_ids) and not kept_num_ref:
                continue
            cleaned_line = _strip_dropped_ids_from_text(line)
            if is_bullet and re.match(r"^\s*(?:[-*]|\d+\.)\s*[:\-–—*`]*\s*$", cleaned_line):
                continue
            # Preserve leading indentation for non-empty cleaned line
            indent = line[:len(line) - len(line.lstrip())]
            line = indent + cleaned_line

        # Reconcile prose summary counts
        line = re.sub(
            r"(\bTotal\s+(?:confirmed\s+)?(?:bugs?|findings?|issues?)\s*[:=]\s*\**)\d+(\**)",
            rf"\g<1>{total_valid}\g<2>",
            line,
            flags=re.IGNORECASE,
        )
        line = re.sub(
            r"(\b(?:found|identified|reported|detected|contains)\s+\**)\d+(\**\s+(?:total\s+)?(?:confirmed\s+)?(?:bugs?|findings?|issues?)\b)",
            rf"\g<1>{total_valid}\g<2>",
            line,
            flags=re.IGNORECASE,
        )
        line = re.sub(
            r"\b\d+(\**\s+total\s+(?:confirmed\s+)?(?:bugs?|findings?|issues?)\b)",
            rf"{total_valid}\g<1>",
            line,
            flags=re.IGNORECASE,
        )
        for lvl, cnt in sev_counts.items():
            line = re.sub(
                rf"(\b{lvl}\s*:\s*\**)\d+(\**)",
                rf"\g<1>{cnt}\g<2>",
                line,
                flags=re.IGNORECASE,
            )

        new_lines.append(line + eol)

    return "".join(new_lines)


def verify_bug_report_grounding(report_text, workspace_root=None, read_files_seen=None):
    """
    Programmatically verifies a markdown bug report against actual files in workspace_root.
    Checks:
      1. Cited file paths exist on disk (and were read via read_file when read_files_seen is tracked).
      2. Cited line ranges are within bounds and match the quoted snippet/enclosing symbol (auto-recalculates drifted ranges).
      3. Cited symbols (functions, classes, methods, fields, URLs) exist in the cited files.
      4. Non-fix quoted code snippets appear verbatim in the cited files via strict whitespace-normalized matching.
      5. Cross-file negative claims ('not enforced', 'missing validation', etc.) require inspecting related model/schema/middleware files.
      6. Drops ungrounded findings while reconciling Executive Summary counts and pruning orphan finding IDs.
    Returns dict: {ok, checked_findings, valid_findings, failed_findings, errors, filtered_report}.
    """
    ws = Path(workspace_root or config.WORKSPACE_ROOT).resolve()
    all_ws_files = list(_iter_workspace_files(ws))
    norm_read = None
    if read_files_seen is not None:
        norm_read = {_normalize_ws_rel(rp, ws) for rp in read_files_seen}

    preface, sections = _extract_bug_sections(report_text or "")
    valid_findings = []
    failed_findings = []
    all_errors = []
    chunk_records = [{"is_bug": False, "text": preface}]
    checked_count = 0

    for sec in sections:
        if sec.get("is_h2_divider") or sec.get("is_passthrough"):
            chunk_records.append({"is_bug": False, "text": sec["raw"]})
            continue

        h2_lower = sec["h2"].lower()
        title = sec["header"].strip().lstrip("#").strip()
        body = sec["body"]
        is_skip_h2 = any(k in h2_lower for k in _GROUNDING_SKIP_SECTIONS)
        is_bug_h2 = any(k in h2_lower for k in _GROUNDING_BUG_SECTIONS) and not is_skip_h2
        has_bug_meta = bool(re.search(r"(?im)^[-*]?\s*\*\*(?:file|severity)\s*:\*\*", body))

        if is_skip_h2 or (not is_bug_h2 and not has_bug_meta):
            chunk_records.append({"is_bug": False, "text": sec["raw"]})
            continue

        checked_count += 1
        reasons = []
        finding_id, finding_num_id, finding_sev = _extract_finding_id_and_severity(title, body, sec["h2"])

        # Split claim text from proposed Fix/Patch section so suggested new code isn't penalized
        fix_split = re.split(
            r"(?im)^[-*]?\s*\*\*(?:fix|patch|suggested\s+fix|recommendation|remediation)\s*:?\*\*|^(?:fix|patch)\s*:",
            body,
            maxsplit=1,
        )
        claim_body = fix_split[0]

        # 1. Extract cited file references from heading and **File:** metadata
        raw_file_refs = []
        file_line_match = re.search(r"(?im)^[-*]?\s*\*\*files?\s*:\*\*\s*(.+)$", claim_body)
        if file_line_match:
            file_line = file_line_match.group(1)
            raw_file_refs.extend(re.findall(r"`([^`]+)`", file_line))
            if not raw_file_refs:
                for tok in re.split(r"[,\s]+", file_line):
                    if any(tok.lower().endswith(ext) for ext in _SOURCE_EXTS) or "*" in tok:
                        raw_file_refs.append(tok)
        # Also inspect heading parenthetical like `(db.py)` or `(sources/linkedin.py, linkedin_posts.py)`
        for paren in re.findall(r"\(([^)]+)\)", title):
            for tok in re.split(r"[,\s]+", paren):
                tok_clean = tok.strip("` ")
                if any(tok_clean.lower().endswith(ext) for ext in _SOURCE_EXTS) or "*" in tok_clean:
                    raw_file_refs.append(tok_clean)

        # Keep only path-like references from raw_file_refs (exclude symbol names like `upsert_job`)
        file_refs_filtered = [
            r for r in raw_file_refs
            if any(r.lower().endswith(ext) for ext in _SOURCE_EXTS) or "*" in r or "/" in r
        ]

        resolved_files, unresolved_files, had_wildcard = _resolve_cited_file_paths(
            file_refs_filtered, ws, all_ws_files=all_ws_files
        )
        for uf in unresolved_files:
            reasons.append(f"Cited file '{uf}' does not exist in workspace.")

        if not file_refs_filtered:
            reasons.append("Missing cited file path (`**File:** ...`).")

        # 2. Check session read_file grounding if tracked
        if norm_read is not None and resolved_files:
            if not any(rel_p in norm_read for rel_p in resolved_files):
                cited_list = ", ".join(sorted(resolved_files.keys())[:3])
                reasons.append(f"Cited file(s) [{cited_list}] were not read with `read_file` in this session.")

        # Load contents & AST/JS symbols of resolved files
        file_contents = {}
        file_ast_symbols = set()
        for rel_p, fpath in resolved_files.items():
            try:
                txt = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception:
                txt = ""
            file_contents[rel_p] = txt
            if rel_p.endswith(".py"):
                file_ast_symbols.update(_extract_python_symbols(txt))
            elif rel_p.endswith((".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs")):
                file_ast_symbols.update(_extract_js_symbols(txt))

        combined_text = "\n".join(file_contents.values())
        combined_lower = combined_text.lower()

        # 3. Line range sanity check (when resolved to 1 file)
        if len(file_contents) == 1:
            only_rel, only_txt = next(iter(file_contents.items()))
            total_lines = len(only_txt.splitlines())
            line_source = (file_line_match.group(1) if file_line_match else "") + " " + title
            for lm in re.finditer(r"\blines?\s+(\d+)(?:\s*[-–]\s*(\d+))?", line_source, re.IGNORECASE):
                start_l = int(lm.group(1))
                if start_l < 1 or start_l > total_lines:
                    reasons.append(f"Cited line {start_l} is out of bounds for '{only_rel}' ({total_lines} lines).")

        # 4. Extract and verify cited symbol names & URLs from claim_body/title (excluding code blocks)
        claim_no_fences = re.sub(r"```[\s\S]*?```", "", claim_body)
        cited_symbols = []
        strict_named_symbols = []

        # Backticked tokens on File/Symbol lines and title are strict existing symbols
        if file_line_match:
            for bt in re.findall(r"`([^`\n]+)`", file_line_match.group(1)):
                if bt not in file_refs_filtered and not any(bt.lower().endswith(ext) for ext in _SOURCE_EXTS):
                    cited_symbols.append(("strict", bt))
                    strict_named_symbols.append(bt)

        sym_line = re.search(r"(?im)^[-*]?\s*\*\*symbol\s*:\*\*\s*(.+)$", claim_no_fences)
        if sym_line:
            for bt in re.findall(r"`([^`\n]+)`", sym_line.group(1)):
                cited_symbols.append(("strict", bt))
                strict_named_symbols.append(bt)

        for bt in re.findall(r"`([^`\n]+)`", title):
            if bt != finding_id and bt not in file_refs_filtered and not any(bt.lower().endswith(ext) for ext in _SOURCE_EXTS):
                cited_symbols.append(("strict", bt))
                strict_named_symbols.append(bt)

        # Backticked identifiers/URLs in claim prose (avoid negated phrases like "no `timeout`")
        for m_bt in re.finditer(r"`([^`\n]+)`", claim_no_fences):
            tok = m_bt.group(1).strip()
            if tok in file_refs_filtered or any(tok.lower().endswith(ext) for ext in _SOURCE_EXTS):
                continue
            prefix_ctx = claim_no_fences[max(0, m_bt.start() - 35):m_bt.start()].lower()
            if re.search(r"\b(?:no|not|lack|lacks|missing|without|zero|add|instead\s+of|replace\s+with)\s+$", prefix_ctx):
                continue
            cited_symbols.append(("prose", tok))

        if resolved_files:
            seen_sym_checks = set()
            for kind, raw_tok in cited_symbols:
                tok = raw_tok.strip()
                if not tok or tok in seen_sym_checks:
                    continue
                seen_sym_checks.add(tok)

                # URL / endpoint path check (e.g. linkedin.com/voyager/api/...)
                if "/" in tok and ("." in tok or tok.startswith("/")):
                    probe = tok.rstrip(".").rstrip("/")
                    if "..." in probe:
                        probe = probe.split("...", 1)[0].rstrip("/")
                    if len(probe) >= 6 and probe.lower() not in combined_lower:
                        reasons.append(f"Cited endpoint/path '{raw_tok}' not found in cited file(s).")
                    continue

                # Code identifier check
                ident = tok[:-2] if tok.endswith("()") else tok
                if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", ident):
                    continue
                if len(ident) < 3 or ident.lower() in _GROUNDING_SKIP_TOKENS:
                    continue
                if kind == "prose" and ident.lower() == "print" and not tok.endswith("()"):
                    continue

                parts = [p for p in ident.split(".") if p]
                leaf = parts[-1]
                in_ast = all(p in file_ast_symbols for p in parts) if file_ast_symbols else False
                in_text = all(re.search(r"\b" + re.escape(p) + r"\b", combined_text) for p in parts)
                if tok.endswith("()") and kind == "prose":
                    in_text = bool(re.search(r"\b" + re.escape(leaf) + r"\s*\(", combined_text))
                    in_ast = in_text

                if not (in_ast or in_text):
                    file_label = ", ".join(sorted(resolved_files.keys())[:3])
                    reasons.append(f"Cited symbol '{raw_tok}' does not exist in [{file_label}].")

        # 5. Quoted code snippet verification (anti-fabrication, strict whitespace match + line/symbol drift check)
        claim_blocks = []
        seen_blocks = set()
        for m_blk in re.finditer(r"```(?:[a-zA-Z0-9_+-]*)\n([\s\S]*?)```", claim_body):
            blk = m_blk.group(1)
            if blk not in seen_blocks:
                claim_blocks.append(blk)
                seen_blocks.add(blk)

        # Also catch any block labeled `# Current` / `# Vulnerable` / `# Verbatim` / `**Verbatim Code:**` anywhere in body
        for m_blk in re.finditer(r"```(?:[a-zA-Z0-9_+-]*)\n([\s\S]*?)```", body):
            blk = m_blk.group(1)
            if blk in seen_blocks:
                continue
            first_l = blk.lstrip().splitlines()[0].strip().lower() if blk.strip() else ""
            pre_ctx = body[max(0, m_blk.start() - 80):m_blk.start()].lower()
            is_tagged_blk = any(tag in first_l for tag in ("# current", "# vulnerable", "# existing", "# buggy", "# verbatim", "// current", "// vulnerable", "// existing", "// buggy", "// verbatim"))
            is_verbatim_labeled = bool(re.search(r"\bverbatim(?:\s+code)?\s*:?\**\s*$", pre_ctx.strip()))
            if is_tagged_blk or is_verbatim_labeled:
                claim_blocks.append(blk)
                seen_blocks.add(blk)

        matched_blocks = []
        if resolved_files:
            if not claim_blocks:
                reasons.append("Confirmed bug finding is missing a verbatim code snippet from the cited file.")
            else:
                for blk in claim_blocks:
                    blk_matched = False
                    first_missed = ""
                    for rel_p, ftext in file_contents.items():
                        ok, missed, s_l, e_l = _locate_snippet_in_file(blk, ftext)
                        if ok:
                            blk_matched = True
                            has_ellipsis = any(ln.strip() in ("...", "# ...", "// ...") for ln in blk.splitlines())
                            matched_blocks.append({
                                "rel_path": rel_p,
                                "start_line": s_l,
                                "end_line": e_l,
                                "raw_inner": blk,
                                "single_chunk": not has_ellipsis,
                            })
                            # Verify cited symbol isn't misattributed to another function (e.g. logoutCustomer cited as register)
                            if s_l and strict_named_symbols:
                                enc_sym = _find_enclosing_symbol(ftext, s_l, rel_p)
                                if enc_sym:
                                    strict_leaves = {
                                        s.rstrip("()").split(".")[-1]
                                        for s in strict_named_symbols
                                        if re.match(r"^[A-Za-z_][A-Za-z0-9_.()]*$", s)
                                    }
                                    if strict_leaves and enc_sym not in strict_leaves:
                                        # Reject if a cited symbol is actually defined as its own function/method elsewhere in the file
                                        defined_syms = _extract_python_symbols(ftext) if rel_p.endswith(".py") else _extract_js_symbols(ftext)
                                        conflicting = [sl for sl in strict_leaves if sl in defined_syms]
                                        if conflicting:
                                            reasons.append(
                                                f"Cited symbol '{conflicting[0]}' does not match snippet location (code at lines {s_l}-{e_l} is inside '{enc_sym}')."
                                            )
                            break
                        elif not first_missed:
                            first_missed = missed
                    if not blk_matched:
                        reasons.append(f"Quoted code snippet does not appear verbatim in cited file(s) (unmatched: `{first_missed[:80]}`).")

        # 6. Cross-file negative claim verification (e.g. 'not enforced on write' in route without checking model/schema)
        if resolved_files:
            reasons.extend(
                _find_uncited_related_guard_files(
                    title, claim_body, resolved_files, file_contents, all_ws_files, ws, norm_read
                )
            )

        if reasons:
            failed_findings.append({
                "id": finding_id,
                "num_id": finding_num_id,
                "severity": finding_sev,
                "title": title,
                "reasons": reasons,
                "raw": sec["raw"],
            })
            for r in reasons:
                all_errors.append(f"[{title}] {r}")
        else:
            canonical_raw = _rewrite_finding_lines_and_snippets(sec["raw"], resolved_files, file_contents, matched_blocks)
            valid_findings.append({
                "id": finding_id,
                "num_id": finding_num_id,
                "severity": finding_sev,
                "title": title,
                "raw": canonical_raw,
            })
            chunk_records.append({"is_bug": True, "text": canonical_raw})

    reconciled_chunks = []
    for rec in chunk_records:
        if rec["is_bug"] or not failed_findings:
            reconciled_chunks.append(rec["text"])
        else:
            reconciled_chunks.append(_reconcile_non_bug_text(rec["text"], valid_findings, failed_findings))

    filtered_report = "".join(reconciled_chunks).strip()
    if failed_findings and not valid_findings and checked_count > 0:
        filtered_report += (
            f"\n\n> [Grounding Verification] 0 verified confirmed bugs remained; "
            f"dropped {len(failed_findings)} ungrounded finding(s).\n"
        )
    elif failed_findings:
        filtered_report += (
            f"\n\n> [Grounding Verification] Dropped {len(failed_findings)} ungrounded finding(s) "
            f"that failed file/symbol/snippet verification.\n"
        )

    return {
        "ok": len(failed_findings) == 0,
        "checked_findings": checked_count,
        "valid_findings": valid_findings,
        "failed_findings": failed_findings,
        "errors": all_errors,
        "filtered_report": filtered_report,
    }
