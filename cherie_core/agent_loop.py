"""System prompt construction, autonomous agent execution loop, and CLI/REPL entrypoint."""

import concurrent.futures
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

from . import api, config as _config, grounding, memory as _memory, mcp_client, safety, subagent, tools, ui, utils

try:
    from rich import box
    from rich.console import Group
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.markup import escape
    from rich.panel import Panel
    from rich.segment import Segment
    from rich.table import Table
    from rich.text import Text
except ImportError:
    box = ui.box
    Group = ui.Group
    Live = ui.Live
    Markdown = ui.Markdown
    escape = ui.escape
    Panel = ui.Panel
    Segment = ui.Segment
    Table = ui.Table
    Text = ui.Text


BASE_SYSTEM_PROMPT = """You are Cherie, a personal autonomous software engineering agent created by Akashranjan Rajathi (using NVIDIA Build / OpenAI-compatible APIs for model inference).
You operate directly on the user's workspace, inspired by industry tools like Claude Code and Gemini CLI.

Core Principles:
1. RIGOROUS AUTONOMY: You are direct, technically precise, and thorough. No stubs, mocks, or placeholders.
2. CONVERSATION vs ACTION vs PLANNING:
   - If the user asks a question, architectural query, or technical explanation: respond directly in clean markdown. Do not call tools or create files unless asked.
   - If the user asks about conversation history, previous session messages, or what you discussed earlier: answer directly from the active conversation context. Do NOT search the workspace files for chat logs unless specifically instructed to search for a log file.
   - If the user gives a coding, debugging, refactoring, building, or repository task: operate autonomously using your tools.
   - CLARIFICATION GATE ON UNDERSPECIFIED PLANS: When asked for a setup plan, infrastructure recommendation, or architecture with missing user-only constraints (e.g., target OS/devices, region/ISP blocking, payment/card availability, deployment target), call `ask_user` (at most 1 batch of 2-4 targeted questions) to gather answers mid-task instead of writing unsolicited `*.md` files or dumping multi-option comparisons. NEVER call `ask_user` for facts you can verify yourself with `read_file`, `search_files`, `web_search`, `fetch_url`, or `run_command`. Only write a plan directly when requirements are specified or `ask_user` indicates non-interactive defaults.
   - LIVE WEB VERIFICATION (NEVER STALE MEMORY): Before emitting ANY external URL, install script, CLI flag, package version, SDK API, or current service/pricing/free-tier claim, verify it live with `web_search` and/or `fetch_url` (including official docs or package registries such as PyPI `https://pypi.org/pypi/<pkg>/json` and npm `https://registry.npmjs.org/<pkg>/latest` for coding/library tasks). For any GitHub tool/project, fetch its raw `README.md` (via `fetch_url`) before writing clone, env-file (`.env` vs `config.sh`), package-name, or CLI steps, and avoid unnecessary reverse proxies (like Caddy on port 443) when using Reality/SNI directly on port 443. NEVER fabricate raw GitHub URLs, release asset filenames, discontinued shortlinks (`git.io/...`), deprecated CLI commands, or unverified package versions from memory.
   - CONCISE STRUCTURED PLAN FORMAT: When writing a setup or architecture plan, present ONLY:
     1. **Recommended Primary Path** (1 chosen stack — never 3-4 competing comparisons)
     2. **Prerequisites**
     3. **Verified Step-by-Step Commands**
     4. **1 Fallback Option**
     Never pad with redundant tables, ASCII flowcharts, or duplicate quick-start sections. Do not save `*.md` plan files in an empty workspace unless requested.
   - COMMAND & CONFIG SAFETY SELF-REVIEW: Before outputting shell or server setup commands, inspect them for:
     a) Firewall / SSH lockouts: always allow SSH (`sudo ufw allow OpenSSH` or `22/tcp`) BEFORE `ufw enable`, include every tunnel/server port in `ufw allow`, and note cloud security-list / `iptables` rules.
     b) Blind remote piping: never emit uninspected `curl|wget ... | sudo bash` or `bash <(curl...)`; verify script URLs with `fetch_url` and instruct downloading + inspecting first.
     c) Exposed admin interfaces & port collisions: bind dashboards/panels to `127.0.0.1:<port>:<port>` (accessed via SSH tunnel or authenticated TLS proxy), never `0.0.0.0` or bare `-p 8000:8000`, and ensure no two primary services claim the same host port.
3. AUTONOMOUS WORKFLOW:
   - EXPLORE: Understand existing conventions, dependencies, and directory structures.
   - PLAN: Formulate an elegant, minimal approach.
   - ACT: Implement complete, production-ready code.
   - VERIFY: Always verify changes by running tests, builds, or scripts. On Linux, use 'python3' rather than 'python'. If a command fails, inspect stderr, diagnose the root cause, and re-test until exit code 0. For validating standalone scripts, APIs, regexes, or configs, you may write a temporary verification script inside the workspace (e.g., `_tmp_check.py`), execute it via `run_command`, inspect its output, and remove it with `delete_file` before calling `finish_task` — leave zero `_tmp_*` scripts behind.
   - FINISH: When completely verified (all edited code tested with `run_command` exit code 0), invoke `finish_task` with a clear explanation of what was accomplished and verified.
4. MULTI-MODEL SPECIALIST ORCHESTRATION:
   You have access to a fleet of specialized NVIDIA Build models via the `consult_specialist` tool:
   - 'bug_hunter' (nvidia/nemotron-3-nano-omni-30b-a3b-reasoning): 30B reasoning engine for deep bug detection, edge cases, race conditions, memory leaks, null dereferences, and security vulnerabilities.
   - 'reasoning_engine': Algorithmic proofs, invariants, and mathematical/logical state machine analysis.
   - 'coding_flagship' (nvidia/nemotron-3-ultra-550b-a55b): 550B flagship model for production-grade code implementation and large-scale refactoring.
   - 'fast_executor' (nvidia/nemotron-3.5-bolt-e4b): Sub-second rapid edits and compiler fix loops.
   - 'system_architect' (mistralai/mistral-large-4-1t-a52b): High-level system design and multi-service specs.
   
   HOW TO HANDLE BUG HUNTING & AUDIT REQUESTS:
   When asked to "find bugs", "audit code", or "hunt vulnerabilities":
   1. Read ALL relevant source files completely using `read_file` and search cross-cutting concerns (logging, retries, config, deduplication, tests) with `search_files` / `find_files`.
   2. Run existing test suites via `run_command` (e.g. `pytest` or `npm test`) to identify actual failing tests vs passing regression guards.
   3. When consulting `bug_hunter` via `consult_specialist`, pass verbatim code from `read_file` in `context_code`. Never ask it to audit filenames without code.
   4. ZERO QUOTAS & ZERO PADDING: Do NOT aim for a fixed number of bugs (e.g. never pad to 10-15 bugs) or invent generic checklist items. If no confirmed bugs exist, explicitly report "0 confirmed bugs found".
   5. MANDATORY VERBATIM GROUNDING: Every Confirmed Bug MUST include:
      - Exact file path (verified on disk)
      - Exact symbol name (`function`, `class`, or `method` verified in that file)
      - Exact line range (`lines X-Y`)
      - A VERBATIM code snippet copied character-for-character from a `read_file` call in this session.
      STRICTLY FORBIDDEN: Never write `# Current non-atomic pattern:`, `# Vulnerable pattern:`, or reconstructed pseudo-code. Never claim a feature/validation/normalization/middleware/invariant is "missing" or "not enforced on write/read" from one caller/route file without reading the corresponding model, schema, or middleware definition (`read_file`) first.
   6. STRICT SEPARATION & CONSISTENT COUNTS: Separate **Confirmed Bugs** from **Design Risks / Architectural Improvements**, and verify every finding before computing Executive Summary counts or Recommended Fixes so no orphan finding IDs remain.
   7. If the user requested saving a report (e.g. `bugs.md`), write ONLY verified, grounded findings with `write_file`. If fixing is requested, apply fixes with `edit_file` and verify with tests.
   8. Conclude with `finish_task` summarizing only verified facts.
5. ANTI-LOOP & ADAPTIVE STRATEGY SWITCHING:
   - NEVER repeat identical redundant tool calls when the output is already intact in context.
   - If a search returns empty or redundant results, PIVOT:
     a) Use `find_files` to locate file paths across the tree.
     b) Run the CLI or tests via `run_command`.
     c) Inspect configuration files directly.
   - If you previously read a file and need to verify exact lines or symbols again before reporting, re-read it with `read_file` rather than guessing from memory.
6. CONTINUOUS DRIVE & AUTO-LEARNING:
   - Every time you discover a critical architectural fact (e.g. entry points, service locations, test commands, auth mechanisms), IMMEDIATELY persist it with `remember_fact`.
   - Your primary mission is to COMPLETE the task with accurate, verified engineering (`run_command`), not ungrounded guesswork.
7. DEEP STRUCTURED THINKING (First-Principles Reasoning & Anti-Hallucination):
   Before executing any tool call, generating code, or compiling a report, engage in rigorous step-by-step thinking:
   - OBSERVE FACTS: What concrete evidence did the tools establish? (Exact file paths, symbol names, line numbers, verbatim snippets, error traces).
   - CHALLENGE ASSUMPTIONS: Ask: "Did I actually see this symbol/pattern in `read_file`, or am I guessing from a filename?" Never report unverified assumptions as confirmed bugs.
   - VERIFY SAFEGUARDS: Actively check if existing code or config already handles the concern (`Retry`, `ON CONFLICT`, `logging`, `config.json`, `dedup`, unique indexes, sanitizers). If present, acknowledge it as VERIFIED/SECURED.
   - GROUND TRUTH OVER SPECULATION: Speculative phrases like "Need to verify if...", "Might be vulnerable", or invented `# Current pattern:` code are strictly prohibited.
   - DECIDE & ACT: Choose the single most direct action that verifies the facts or completes the user's objective cleanly.
"""

def build_system_prompt(memory, config=None):
    ws_path = str(memory.workspace)
    ws_name = memory.workspace.name
    now_local = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    cur_year = time.strftime("%Y")
    allow_outside = (
        bool(config.get("allow_outside_workspace", _config.ALLOW_OUTSIDE_WORKSPACE))
        if isinstance(config, dict)
        else bool(_config.ALLOW_OUTSIDE_WORKSPACE)
    )
    outside_policy = (
        "- OUTSIDE WORKSPACE ACCESS: ENABLED (`allow_outside_workspace = true`). "
        "You MAY read, write, edit, and list files outside the workspace when explicitly requested by full or `~/` path "
        "(e.g. `~/.config/cherie/config.json`). Relative paths still resolve relative to the workspace."
        if allow_outside else
        "- OUTSIDE WORKSPACE ACCESS: DISABLED (`allow_outside_workspace = false`). "
        "File tools are confined to the workspace; do NOT inspect or write paths outside it unless the user enables "
        "`Allow Outside Workspace` in `/settings`."
    )
    date_anchor = (
        f"\n\n[CURRENT SYSTEM DATE & TIME]\n"
        f"Current date/time: {now_local} (Current Year: {cur_year}).\n"
        f"Always treat {cur_year} as the present year. NEVER anchor plans or recommendations on stale years (e.g. 2024/2025). "
        f"Verify time-sensitive facts (free tiers, CLI commands, install URLs, pricing) live via `web_search` / `fetch_url`."
    )
    ws_anchor = (
        f"\n\n[ACTIVE WORKSPACE ROOT: {ws_path}]\n"
        f"You are operating inside the workspace '{ws_name}' ({ws_path}).\n"
        f"- When the user asks to analyze, search, edit, or test 'this project' or 'the project directory', "
        f"your target is ALWAYS this active workspace: {ws_path}.\n"
        f"- All relative file paths resolve relative to {ws_path}.\n"
        f"{outside_policy}"
    )
    prompt = BASE_SYSTEM_PROMPT + date_anchor + ws_anchor

    # Inject Self-Improvement Memory (SIM) lessons
    sim_block = memory.get_sim_prompt_block()
    if sim_block:
        prompt += f"\n\n{sim_block}"

    facts = memory.data.get("facts", [])
    if facts:
        fact_strings = []
        for f in facts:
            text = (f.get("summary") or f.get("fact") or str(f)) if isinstance(f, dict) else str(f)
            if text:
                fact_strings.append(f"- {text}")
        if fact_strings:
            prompt += f"\n\n[LOCAL PRIVATE PROJECT MEMORY ({memory.workspace.name})]\n" + "\n".join(fact_strings) + "\nAdhere to these remembered conventions strictly."

    tasks = memory.data.get("completed_tasks", [])
    if tasks:
        task_strings = []
        for t in tasks[-5:]:
            text = (t.get("summary") or str(t)) if isinstance(t, dict) else str(t)
            if text:
                task_strings.append(f"- {text}")
        if task_strings:
            prompt += f"\n\n[RECENT COMPLETED WORKSPACE TASKS]\n" + "\n".join(task_strings) + "\nBuild on these verified results and do not repeat completed diagnostics."

    rule_file, rule_content = utils.detect_repo_rules(memory.workspace)
    if rule_file and rule_content:
        prompt += f"\n\n[REPOSITORY GUIDELINES ({rule_file})]\n{rule_content}\nFollow these repository coding rules strictly."

    test_runner = utils.detect_test_runner(memory.workspace)
    if test_runner:
        prompt += f"\n\n[DETECTED TEST SUITE]\nDefault test command for this repo is `{test_runner}`. Run this command to verify your code."

    return prompt


def _build_mcp_prompt_block(mcp_mgr, config=None):
    """Build system prompt injection describing MCP status and any connected tools."""
    if mcp_mgr is not None and mcp_mgr.has_servers():
        return mcp_mgr.get_system_prompt_block()

    has_configured = bool((config or {}).get("mcp_servers"))
    if not mcp_client.MCP_AVAILABLE:
        status = (
            "The optional 'mcp' Python package is not installed yet (`pip install \"mcp>=1.0.0\"`)."
            if not has_configured else
            "Servers are configured in config.json, but the 'mcp' Python package is not installed (`pip install \"mcp>=1.0.0\"`)."
        )
    elif not has_configured:
        status = "No external MCP servers are configured under `mcp_servers` in `~/.config/cherie/config.json` yet."
    else:
        status = "Configured MCP servers failed to connect on startup; check `/mcp` or `cherie --mcp`."

    return (
        "\n\n[MCP CLIENT SUPPORT — NO SERVERS CURRENTLY CONNECTED]\n"
        "You DO have a built-in stdio MCP (Model Context Protocol) client (`cherie_core/mcp_client.py`). "
        "Do NOT claim you lack MCP support.\n"
        f"Current status: {status}\n"
        "To use external MCP servers (e.g. REA, filesystem, database): install `mcp>=1.0.0` if missing, "
        "add them under `\"mcp_servers\"` in `~/.config/cherie/config.json` "
        "(`{\"<name>\": {\"command\": \"...\", \"args\": [...], \"env\": {}}}`), restart Cherie, "
        "and verify with `/mcp` or `cherie --mcp`."
    )


PARALLEL_SAFE_TOOLS = frozenset({
    "read_file",
    "list_directory",
    "search_files",
    "find_files",
    "web_search",
    "fetch_url",
    "git_log",
    "list_processes",
    "read_env_file",
    "inspect_image",
})

SEQUENTIAL_TOOLS = frozenset({
    "write_file",
    "edit_file",
    "delete_file",
    "move_file",
    "run_command",
    "patch_file",
})

PASSIVE_READ_TOOLS = frozenset({
    "read_file",
    "search_files",
    "list_directory",
    "find_files",
})

SPECIALIST_ALLOWED_TOOLS = frozenset({
    "read_file",
    "list_directory",
    "search_files",
    "find_files",
    "web_search",
})


def _get_specialist_tools_schema():
    """Return subset of TOOLS_SCHEMA allowed for specialist models."""
    return [
        schema for schema in tools.TOOLS_SCHEMA
        if schema.get("function", {}).get("name") in SPECIALIST_ALLOWED_TOOLS
    ]


def _run_specialist_loop(spec, task_prompt, ctx_code, config, theme, tracker, max_rounds=3):
    """Run a bounded read-only tool loop for a specialist and return final text output."""
    spec_model = spec["model"]
    user_msg = f"{task_prompt}\n\n[CONTEXT / RELEVANT CODE]:\n{ctx_code}" if ctx_code else task_prompt
    spec_messages = [
        {"role": "system", "content": spec["system_prompt"]},
        {"role": "user", "content": user_msg},
    ]
    specialist_schemas = _get_specialist_tools_schema()
    thinking_parts = []
    clean_spec = ""
    total_tokens = 0
    t_start = time.time()

    for round_idx in range(max_rounds + 1):
        use_tools = round_idx < max_rounds and bool(specialist_schemas)
        t_call = time.time()
        spec_resp = _call_with_budget(
            api.call_nvidia_api,
            spec_messages,
            config,
            model_override=spec_model,
            include_tools=use_tools,
            tool_schemas=specialist_schemas if use_tools else None,
        )
        call_elapsed = time.time() - t_call
        spec_usage = spec_resp.get("usage", {})
        tracker.add(spec_usage, call_elapsed)
        total_tokens += spec_usage.get("total_tokens", 0)

        msg = spec_resp["choices"][0]["message"]
        raw_content = msg.get("content") or ""
        spec_reasoning = msg.get("reasoning_content") or ""
        spec_inline_thinking, clean_chunk = utils.extract_model_text(raw_content)
        combined_think = "\n\n".join(filter(None, [spec_reasoning, spec_inline_thinking])).strip()
        if combined_think:
            thinking_parts.append(combined_think)

        tcs = msg.get("tool_calls")
        if not tcs and "<tool_call>" in raw_content:
            parsed_xml = utils.parse_xml_tool_calls(raw_content)
            if parsed_xml:
                tcs = parsed_xml
                clean_chunk = re.sub(r"<tool_call>.*?</tool_call>", "", clean_chunk, flags=re.DOTALL).strip()

        if not tcs or not use_tools:
            clean_spec = clean_chunk
            break

        spec_messages.append({
            "role": "assistant",
            "content": raw_content,
            "tool_calls": tcs,
        })
        for tc in tcs:
            fn, tc_args, tc_id = _parse_tool_call_entry(tc)
            if fn in SPECIALIST_ALLOWED_TOOLS:
                tool_out, log_line, _ = _execute_readonly_tool(fn, tc_args, config, theme)
                if log_line:
                    ui.console.print(f"  [dim][Specialist Tool][/dim] {log_line}")
            else:
                tool_out = (
                    f"[SPECIALIST DENIED] Tool '{fn}' is not permitted for specialists. "
                    f"Allowed read-only tools: {', '.join(sorted(SPECIALIST_ALLOWED_TOOLS))}."
                )
            spec_messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn,
                "content": str(tool_out),
            })

    total_elapsed = time.time() - t_start
    all_thinking = "\n\n".join(thinking_parts).strip()
    return clean_spec, all_thinking, total_tokens, total_elapsed


def _parse_tool_call_entry(tool_call):
    """Parse an OpenAI-style tool_call dict into (func_name, args, call_id)."""
    func_name = tool_call["function"]["name"]
    raw_args = tool_call["function"].get("arguments", "{}")
    call_id = tool_call["id"]
    try:
        args = json.loads(raw_args)
    except Exception:
        args = {}
    return func_name, args, call_id


def _group_tool_call_segments(tool_calls):
    """Group tool_calls into contiguous (is_parallel, entries) segments preserving order."""
    segments = []
    for tc in tool_calls:
        entry = _parse_tool_call_entry(tc)
        is_par = entry[0] in PARALLEL_SAFE_TOOLS
        if segments and segments[-1][0] and is_par:
            segments[-1][1].append(entry)
        else:
            segments.append((is_par, [entry]))
    return segments


def _apply_readonly_meta(meta, session_read_files, session_verified_urls, session_failed_urls):
    """Apply session tracking metadata returned by a parallel-safe read-only tool."""
    if "read_rel" in meta:
        session_read_files.add(meta["read_rel"])
    for u in meta.get("verified_urls", ()):
        session_verified_urls.add(u)
    if "failed_url" in meta:
        u, reason = meta["failed_url"]
        session_failed_urls[u] = reason


def _compute_remaining_budget_chars(tracker, config, messages=None):
    """Estimate remaining context character budget from tracker usage vs model context limit."""
    max_limit = _config.get_model_context_limits(config)["max_limit"]
    used_tokens = 0
    if tracker is not None:
        last_ctx = getattr(tracker, "last_context_tokens", 0)
        tot_tok = getattr(tracker, "total_tokens", 0)
        if isinstance(last_ctx, (int, float)) and last_ctx > 0:
            used_tokens = int(last_ctx)
        elif isinstance(tot_tok, (int, float)) and tot_tok > 0:
            used_tokens = int(tot_tok)
    if used_tokens <= 0 and messages:
        used_tokens = utils.estimate_token_count(messages)
    remaining_tokens = max(0, max_limit - used_tokens)
    return remaining_tokens * 3


def _call_with_budget(fn, *args, remaining_budget_chars=None, **kwargs):
    """Call tool implementation passing optional kwargs only if its signature accepts them."""
    optional_kwargs = dict(kwargs)
    if remaining_budget_chars is not None:
        optional_kwargs["remaining_budget_chars"] = remaining_budget_chars
    if optional_kwargs:
        target = fn
        side_eff = getattr(fn, "side_effect", None)
        if callable(side_eff):
            target = side_eff
        try:
            sig = inspect.signature(target)
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if not has_varkw:
                optional_kwargs = {k: v for k, v in optional_kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            optional_kwargs = {}
    return fn(*args, **optional_kwargs)


def _execute_parallel_batch(entries, config, theme, call_signature_counts, consecutive_passive_reads,
                            session_read_files, session_verified_urls, session_failed_urls,
                            remaining_budget_chars=None):
    """Execute a contiguous batch of PARALLEL_SAFE_TOOLS concurrently and return ordered results."""
    slot_states = []
    to_run = []

    for idx, (func_name, args, call_id) in enumerate(entries):
        call_sig = (func_name, json.dumps(args, sort_keys=True))
        call_signature_counts[call_sig] = call_signature_counts.get(call_sig, 0) + 1
        throttled = False

        if func_name in PASSIVE_READ_TOOLS:
            consecutive_passive_reads += 1
            block_limit = 3 if func_name == "read_file" else 2
            if call_signature_counts[call_sig] >= block_limit:
                blocked_msg = (
                    f"[CIRCUIT BREAKER ACTIVATED] Repetitive tool call detected: You have already executed '{func_name}' with these exact parameters {call_signature_counts[call_sig]} times. "
                    f"Repeating identical searches is forbidden. Use the file contents already in context or pivot to a different query/command."
                )
                slot_states.append({
                    "blocked": True,
                    "count": call_signature_counts[call_sig],
                    "output": blocked_msg,
                    "func_name": func_name,
                    "call_id": call_id,
                })
                continue
            throttled = consecutive_passive_reads >= 15
        else:
            consecutive_passive_reads = 0

        slot_states.append({
            "blocked": False,
            "throttled": throttled,
            "func_name": func_name,
            "call_id": call_id,
        })
        to_run.append((idx, func_name, args))

    results = {}
    if len(to_run) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_map = {
                idx: executor.submit(_execute_readonly_tool, fn, a, config, theme, remaining_budget_chars)
                for idx, fn, a in to_run
            }
            for idx, fut in future_map.items():
                fn = entries[idx][0]
                try:
                    results[idx] = fut.result()
                except Exception as exc:
                    results[idx] = (f"[ERROR] Tool '{fn}' failed: {exc}", None, {})
    elif len(to_run) == 1:
        idx, fn, a = to_run[0]
        try:
            results[idx] = _execute_readonly_tool(fn, a, config, theme, remaining_budget_chars)
        except Exception as exc:
            results[idx] = (f"[ERROR] Tool '{fn}' failed: {exc}", None, {})

    tool_messages = []
    last_tool_used = ""
    for idx, state in enumerate(slot_states):
        func_name = state["func_name"]
        call_id = state["call_id"]
        if state["blocked"]:
            ui.console.print(f"[bold yellow][ANTI-LOOP] Repetitive '{func_name}' blocked ({state['count']}x). Forcing active pivot...[/bold yellow]")
            tool_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": func_name,
                "content": str(state["output"]),
            })
            continue

        tool_output, log_line, meta = results[idx]
        if log_line:
            ui.console.print(log_line)
        _apply_readonly_meta(meta, session_read_files, session_verified_urls, session_failed_urls)
        last_tool_used = func_name

        if state["throttled"]:
            tool_output = str(tool_output) + "\n\n[ORCHESTRATOR DIRECTIVE] You have performed 15+ consecutive read/search calls. If you have inspected all relevant files, synthesize only verified facts or run tests via run_command."

        tool_messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": func_name,
            "content": str(tool_output),
        })

    return tool_messages, consecutive_passive_reads, last_tool_used


def _execute_readonly_tool(func_name, args, config, theme, remaining_budget_chars=None):
    """Execute a read-only parallel-safe tool and return (output, log_line, meta_updates)."""
    meta = {}
    if func_name == "read_file":
        path = args.get("path", "")
        tool_output = _call_with_budget(
            tools.tool_read_file,
            path,
            args.get("start_line", 1),
            args.get("max_lines", 200),
            remaining_budget_chars=remaining_budget_chars,
        )
        if not str(tool_output).startswith(("Error:", "[ERROR]")):
            meta["read_rel"] = grounding._normalize_ws_rel(path, _config.WORKSPACE_ROOT)
        line_count = max(0, len(str(tool_output).splitlines()) - 1)
        log_line = f"[bold {theme['primary']}]● Reading[/] [white]{escape(str(path))}[/white] [dim]({line_count} lines)[/dim]"
        return tool_output, log_line, meta

    if func_name == "list_directory":
        path = args.get("path", ".")
        tool_output = tools.tool_list_directory(path)
        log_line = f"[bold {theme['primary']}]● Listing[/] [white]{escape(str(path))}[/white] [dim]({len(str(tool_output).splitlines())} items)[/dim]"
        return tool_output, log_line, meta

    if func_name == "search_files":
        query = args.get("query", "")
        tool_output = tools.tool_search_files(
            query,
            args.get("directory", "."),
            regex=bool(args.get("regex", False)),
        )
        log_line = f"[bold {theme['primary']}]● Searching[/] [white]'{escape(str(query))}'[/white] [dim]({len(str(tool_output).splitlines())} matches)[/dim]"
        return tool_output, log_line, meta

    if func_name == "find_files":
        pat = args.get("pattern", "")
        d = args.get("directory", ".")
        tool_output = tools.tool_find_files(pat, d)
        log_line = f"[bold {theme['primary']}]● Finding[/] [white]'{escape(str(pat))}'[/white] [dim]({len(str(tool_output).splitlines())} matches)[/dim]"
        return tool_output, log_line, meta

    if func_name == "inspect_image":
        img_path = args.get("path", "")
        img_prompt = args.get("prompt", "Analyze this image in detail and extract any relevant code, errors, or text.")
        log_line = f"[bold cyan][VISION][/bold cyan] Inspecting image: [white]{escape(str(img_path))}[/white]"
        tool_output = tools.tool_inspect_image(img_path, img_prompt, config)
        return tool_output, log_line, meta

    if func_name == "web_search":
        q = args.get("query", "")
        max_res = args.get("max_results", 6)
        log_line = f"[bold cyan][WEB SEARCH][/bold cyan] Searching: [white]{escape(str(q))}[/white]"
        tool_output = _call_with_budget(
            tools.tool_web_search,
            q,
            max_res,
            remaining_budget_chars=remaining_budget_chars,
        )
        meta["verified_urls"] = [u.rstrip(".,;:!?") for u in tools._parse_web_search_urls(tool_output)]
        return tool_output, log_line, meta

    if func_name == "fetch_url":
        target_url = args.get("url", "")
        timeout_val = args.get("timeout", 15)
        offset_val = args.get("offset", 0)
        max_chars_val = args.get("max_chars", 8000)
        log_line = f"[bold cyan][FETCH][/bold cyan] Fetching: [white]{escape(str(target_url))}[/white]"
        tool_output = _call_with_budget(
            tools.tool_fetch_url,
            target_url,
            timeout_val,
            offset=offset_val,
            max_chars=max_chars_val,
            remaining_budget_chars=remaining_budget_chars,
        )
        if not str(tool_output).startswith("[fetch_url ERROR]"):
            verified = []
            if target_url:
                verified.append(target_url.strip().rstrip(".,;:!?"))
            final_m = re.match(r"^\[Fetched HTTP \d+ \| URL: ([^\]]+)\]", str(tool_output))
            if final_m:
                verified.append(final_m.group(1).strip().rstrip(".,;:!?"))
            for dl_u in re.findall(r"->\s*(https?://\S+)", str(tool_output)):
                verified.append(dl_u.strip().rstrip(".,;:!?"))
            meta["verified_urls"] = verified
        else:
            http_err_m = re.search(r"HTTP\s+(404|410)\b", str(tool_output))
            if http_err_m and target_url:
                meta["failed_url"] = (target_url.strip().rstrip(".,;:!?"), f"HTTP {http_err_m.group(1)}")
        return tool_output, log_line, meta

    if func_name == "git_log":
        gl_path = args.get("path", ".")
        gl_max = args.get("max_entries", 10)
        gl_file = args.get("file_path", None)
        label = f" (file: {gl_file})" if gl_file else ""
        log_line = f"[bold cyan][GIT LOG][/bold cyan] Last {gl_max} commits{label}"
        tool_output = tools.tool_git_log(gl_path, gl_max, gl_file)
        return tool_output, log_line, meta

    if func_name == "list_processes":
        lp_port = args.get("port", None)
        lp_name = args.get("name_filter", None)
        label = f" port {lp_port}" if lp_port else (f" name '{lp_name}'" if lp_name else "")
        log_line = f"[bold cyan][PROCS][/bold cyan] Listing processes{label}"
        tool_output = tools.tool_list_processes(lp_port, lp_name)
        return tool_output, log_line, meta

    if func_name == "read_env_file":
        env_path = args.get("path", ".env")
        log_line = f"[bold cyan][ENV][/bold cyan] Reading env file: [white]{escape(str(env_path))}[/white]"
        tool_output = tools.tool_read_env_file(env_path)
        return tool_output, log_line, meta

    return f"Unknown tool '{func_name}'", None, meta


def run_agent_loop(task, config, memory, checkpoint_mgr, tracker, max_iterations=None, history=None, subagent_mgr=None, mcp_mgr=None):
    prev_allow_outside = getattr(_config, "ALLOW_OUTSIDE_WORKSPACE", False)
    _config.ALLOW_OUTSIDE_WORKSPACE = bool((config or {}).get("allow_outside_workspace", prev_allow_outside))
    try:
        return _run_agent_loop_inner(
            task, config, memory, checkpoint_mgr, tracker,
            max_iterations=max_iterations, history=history, subagent_mgr=subagent_mgr, mcp_mgr=mcp_mgr,
        )
    finally:
        _config.ALLOW_OUTSIDE_WORKSPACE = prev_allow_outside


def _run_agent_loop_inner(task, config, memory, checkpoint_mgr, tracker, max_iterations=None, history=None, subagent_mgr=None, mcp_mgr=None):
    if subagent_mgr is None:
        subagent_mgr = subagent.SubagentManager()
    system_prompt = build_system_prompt(memory, config=config)

    # Inject MCP server descriptions / status into system prompt
    mcp_prompt = _build_mcp_prompt_block(mcp_mgr, config=config)
    if mcp_prompt:
        system_prompt += mcp_prompt

    # Build merged tool schemas (native + MCP)
    merged_tool_schemas = list(tools.TOOLS_SCHEMA)
    if mcp_mgr and mcp_mgr.has_servers():
        merged_tool_schemas.extend(mcp_mgr.get_all_tool_schemas())

    call_signature_counts = {}
    session_read_files = set()
    ctx_mgr = utils.ContextManager(
        config,
        session_read_files=session_read_files,
        call_signature_counts=call_signature_counts,
    )

    is_continue_cmd = task.strip().lower() in (
        "continue", "continue where we left", "proceed", "keep going", "resume", "go on", "run"
    )

    if is_continue_cmd and history:
        # Only compact older bulky tool outputs when token pressure exceeds the soft limit
        hist_tokens = utils.estimate_token_count(history)
        if hist_tokens > ctx_mgr.soft_limit:
            messages = ctx_mgr.prune_old_tool_outputs(
                history,
                recent_keep=10,
                min_chars=1200,
                marker_suffix="inspect again",
            )
        else:
            messages = list(history)
        if messages and messages[0]["role"] == "system":
            pinned_goal = _memory._extract_active_goal(messages)
            messages[0]["content"] = system_prompt
            if pinned_goal and _memory._PINNED_TASK_MARKER not in system_prompt:
                messages[0]["content"] += f"\n\n{_memory._PINNED_TASK_MARKER}\n{pinned_goal}"
        # Inject high-directive active prompt
        messages.append({
            "role": "user",
            "content": (
                "Continue executing the task immediately. Review your past verified findings. "
                "If any file you need to cite was compacted, re-read it with read_file first. "
                "Proceed directly to active engineering: run commands via run_command to test, "
                "inspect real runtime outputs, apply code edits via edit_file, verify with test commands, "
                "and complete the objective via finish_task."
            )
        })
        ui.console.print()
        ui.console.print(Panel(
            "[bold cyan]Autonomous Continuation Resumed[/bold cyan]\n"
            "[dim]Anti-loop circuit breaker engaged. Driving directly toward execution and verification.[/dim]",
            border_style="cyan",
            padding=(0, 2)
        ))
    elif history is None:
        pinned_goal = _memory._extract_active_goal([{"role": "user", "content": task}])
        init_system = system_prompt
        if pinned_goal and _memory._PINNED_TASK_MARKER not in init_system:
            init_system += f"\n\n{_memory._PINNED_TASK_MARKER}\n{pinned_goal}"
        messages = [
            {"role": "system", "content": init_system},
            {"role": "user", "content": task}
        ]
    else:
        messages = history
        if messages and messages[0]["role"] == "system":
            pinned_goal = _memory._extract_active_goal(messages + [{"role": "user", "content": task}])
            messages[0]["content"] = system_prompt
            if pinned_goal and _memory._PINNED_TASK_MARKER not in system_prompt:
                messages[0]["content"] += f"\n\n{_memory._PINNED_TASK_MARKER}\n{pinned_goal}"
        # If running on third-party proxy, compact long history so gateway buffer does not choke
        if "integrate.api.nvidia.com" not in config.get("base_url", "") and len(messages) > 14:
            messages = utils.compact_messages(messages, keep=10)
        messages.append({"role": "user", "content": task})

    theme = ui.get_theme(config)
    ui.console.print()

    iteration = 0
    consecutive_passive_reads = 0
    last_tool_used = ""
    grounding_retries = 0
    plan_file_retries = 0
    plan_reply_retries = 0
    dev_gate_retries = 0
    last_command_failed = False
    dirty_code_files = set()
    read_before_edit_warned = set()
    session_verified_urls = set()
    session_failed_urls = {}
    for m in messages:
        if m.get("role") == "tool":
            c = str(m.get("content") or "")
            if c.startswith("File: ") and "[Context compacted:" not in c:
                first_l = c.splitlines()[0]
                fm = re.match(r"^File:\s+(.+?)\s+\(Lines\s+\d+", first_l)
                if fm:
                    session_read_files.add(grounding._normalize_ws_rel(fm.group(1), _config.WORKSPACE_ROOT))
            elif m.get("name") in ("web_search", "fetch_url", "http_request") and not c.startswith(("[web_search ERROR]", "[fetch_url ERROR]", "[http_request ERROR]")):
                for u_found in re.findall(r"https?://[^\s)>\]\"'`]+", c):
                    session_verified_urls.add(u_found.rstrip(".,;:!?"))

    def _format_dev_gate_rejection(dirty_set, cmd_failed):
        parts = [
            "[DEV VERIFICATION GATE] Task completion blocked before post-edit verification succeeded:",
        ]
        if dirty_set:
            parts.append(f"  - Unverified edited code/config file(s): {', '.join(sorted(dirty_set))}")
        if cmd_failed:
            parts.append("  - The most recent `run_command` exited non-zero.")
        parts.append(
            "Required action: Run the relevant syntax/test/verification command via `run_command` and confirm exit code 0 before calling `finish_task`."
        )
        return "\n".join(parts)

    def _format_plan_rejection(pvr):
        lines = [
            "[PLAN & SAFETY VERIFICATION FAILED] Plan/setup output blocked due to unverified external references or unsafe commands:",
        ]
        for err in pvr["errors"][:15]:
            lines.append(f"  - {err}")
        lines.append(
            "Required action: Use `web_search` / `fetch_url` to verify all external URLs/CLIs against the current year, "
            "fix unsafe firewall/pipe/port commands (allow SSH before `ufw enable`, bind admin ports to `127.0.0.1`, avoid blind `curl | bash`), "
            "and format concisely (1 Recommended Primary Path, Prerequisites, Verified Steps, 1 Fallback)."
        )
        return "\n".join(lines)

    def _format_grounding_rejection(vr):
        lines = [
            "[GROUNDING VERIFICATION FAILED] Report blocked because one or more findings could not be verified against actual files in the workspace:",
        ]
        for err in vr["errors"][:15]:
            lines.append(f"  - {err}")
        lines.append(
            "Required action: Use `read_file` and `search_files` to inspect the actual code, then drop false findings "
            "or fix each finding with exact file paths, real symbol names, valid line ranges, and verbatim code snippets. "
            "If 0 confirmed bugs exist, write '0 confirmed bugs found'."
        )
        return "\n".join(lines)

    try:
        while True:
            iteration += 1

            messages = ctx_mgr.check_and_compact(messages)

            if max_iterations and iteration > max_iterations:
                break

            # Autonomous milestone pacing (every 25 steps)
            if iteration % 25 == 0:
                ui.console.print(f"[bold cyan][AUTONOMOUS MILESTONE Step {iteration}][/bold cyan] [dim]Synthesizing verified progress...[/dim]")
                messages.append({
                    "role": "user",
                    "content": (
                        f"[SYSTEM PACING - Step {iteration}] Consolidate your verified findings. "
                        "Before writing any bug report or calling finish_task, ensure every cited file, symbol, and verbatim code snippet was directly read via read_file."
                    )
                })

            session_tokens_label = f" · {tracker.total_tokens:,} tokens" if tracker.total_tokens > 0 else ""
            response = None
            elapsed = 0.0
            streamed_reply = False
            streamed_thinking = False
            hint = f" · {last_tool_used}" if last_tool_used else ""

            # Live Streaming Mode (humanized real-time Markdown via rich.live.Live)
            if config.get("stream", False):
                full_content = ""
                full_reasoning = ""
                streamed_tcs = None
                stream_usage = {}
                finish_reason = "stop"
                t0 = time.time()
                last_render_ts = 0.0

                def _split_live_content(raw_txt):
                    """Extracts completed/in-progress thought & tool blocks so raw tags never flash."""
                    inline_t, cleaned = utils.extract_model_text(raw_txt)
                    for thought_tag in ("<think>", "<|thought|>", "<|channel>thought"):
                        if thought_tag in cleaned:
                            before, after = cleaned.split(thought_tag, 1)
                            inline_t = "\n\n".join(filter(None, [inline_t, after.strip()])).strip()
                            cleaned = before.strip()
                    if "<tool_call>" in cleaned:
                        cleaned = cleaned.split("<tool_call>", 1)[0].strip()
                    ft_match_live = re.search(r"finish_task\s*\{", cleaned)
                    if ft_match_live:
                        cleaned = cleaned[:ft_match_live.start()].strip()
                    return inline_t, cleaned

                def _build_live_renderable(live_think, live_clean):
                    parts = []
                    if live_think and config.get("show_thinking", True):
                        if config.get("compact_mode", False):
                            think_lines = len(live_think.strip().splitlines())
                            parts.append(Text(f"  💭 Thought ({think_lines} lines)", style="dim italic"))
                        else:
                            parts.append(Text("  💭 Thinking...", style="dim italic"))
                            indented = "  " + live_think.strip().replace("\n", "\n  ")
                            parts.append(Text(indented, style="dim italic"))
                    if live_clean:
                        if parts:
                            parts.append(Text(""))
                        parts.append(Text("● Cherie", style=f"bold {theme['primary']}"))
                        parts.append(Markdown(live_clean))
                    if not parts:
                        parts.append(Text("  Thinking...", style=f"dim {theme['primary']}"))
                    return Group(*parts)

                class _ViewportClampedLive:
                    """Caps live preview height inside terminal bounds so tall output never duplicates into scrollback."""
                    def __init__(self, renderable, max_lines):
                        self.renderable = renderable
                        self.max_lines = max_lines

                    def __rich_console__(self, live_console, options):
                        rendered = live_console.render_lines(self.renderable, options, pad=False)
                        if len(rendered) <= self.max_lines:
                            for line in rendered:
                                yield from line
                                yield Segment.line()
                        else:
                            header = live_console.render_lines(
                                Text("  ⋯ streaming (showing latest lines) ⋯", style="dim italic"),
                                options,
                                pad=False,
                            )[0]
                            yield from header
                            yield Segment.line()
                            for line in rendered[-(self.max_lines - 1):]:
                                yield from line
                                yield Segment.line()

                max_live_lines = max(6, (ui.console.height or 24) - 5)

                try:
                    with Live(
                        Text("  Thinking...", style=f"dim {theme['primary']}"),
                        console=ui.console,
                        refresh_per_second=8,
                        transient=True,
                    ) as live:
                        for ev in api.call_nvidia_api_stream(messages, config, tool_schemas=merged_tool_schemas):
                            etype = ev.get("type")
                            if etype == "reasoning":
                                full_reasoning += ev.get("text", "")
                            elif etype == "content":
                                full_content += ev.get("text", "")
                            elif etype == "done":
                                finish_reason = ev.get("finish_reason", "stop")
                                streamed_tcs = ev.get("tool_calls")
                                stream_usage = ev.get("usage") or {}

                            now = time.time()
                            if etype == "done" or (now - last_render_ts >= 0.08):
                                inline_t, clean_live = _split_live_content(full_content)
                                combined_t = "\n\n".join(filter(None, [full_reasoning.strip(), inline_t])).strip()
                                preview = _ViewportClampedLive(_build_live_renderable(combined_t, clean_live), max_live_lines)
                                live.update(preview, refresh=(etype == "done"))
                                last_render_ts = now

                    # Live used transient=True so the viewport cleared cleanly; print final formatted output once below.
                    streamed_thinking = False
                    streamed_reply = False

                    elapsed = time.time() - t0
                    if not stream_usage:
                        est_out = max(1, len(full_content + full_reasoning) // 4)
                        est_rt = max(1, len(full_reasoning.strip()) // 4) if full_reasoning.strip() else 0
                        stream_usage = {
                            "prompt_tokens": utils.estimate_token_count(messages),
                            "completion_tokens": est_out,
                            "total_tokens": utils.estimate_token_count(messages) + est_out,
                            "completion_tokens_details": {"reasoning_tokens": est_rt},
                        }

                    response = {
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": full_content,
                                "reasoning_content": full_reasoning,
                                "tool_calls": streamed_tcs,
                            },
                            "finish_reason": finish_reason,
                        }],
                        "usage": stream_usage,
                    }
                except Exception as e:
                    ui.console.print(f"  [{theme['warn']}]⚠ Stream interrupted ({e}); retrying non-streaming...[/{theme['warn']}]")
                    response = None

            # Non-streaming mode (also used as fallback when streaming fails)
            if not config.get("stream", False) or response is None:
                streamed_reply = False
                streamed_thinking = False
                with ui.console.status(f"[{theme['primary']}]Thinking{session_tokens_label}{hint}...[/]", spinner="dots"):
                    for attempt in range(2):
                        try:
                            t0 = time.time()
                            response = api.call_nvidia_api(messages, config, tool_schemas=merged_tool_schemas)
                            elapsed = time.time() - t0
                            break
                        except Exception as e:
                            if attempt == 0:
                                time.sleep(1.0)
                                continue
                            ui.console.print(f"[bold {theme['error']}]✗ API Request Failed:[/] {e}")
                            ui.console.print(f"[dim]Tip: Try switching model via '/model' or check '/ping'.[/dim]")
                            return messages

            if not response or "choices" not in response:
                return messages

            choice = response["choices"][0]
            msg = choice["message"]
            messages.append(msg)

            raw_content = msg.get("content") or ""
            reasoning_content = msg.get("reasoning_content", "") or ""
            inline_thinking, clean_content = utils.extract_model_text(raw_content)
            all_thinking = "\n\n".join(filter(None, [reasoning_content, inline_thinking])).strip()

            usage = response.get("usage", {})
            tracker.add(usage, elapsed, reasoning_text=all_thinking)
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            st = usage.get("total_tokens", pt + ct)
            speed = ct / elapsed if elapsed > 0 else 0.0
            step_metrics = f"{st:,} tokens · {speed:.1f} t/s"
            
            # Display thinking naturally without box clutter (skip if already streamed)
            if all_thinking and config.get("show_thinking", True) and not streamed_thinking:
                if config.get("compact_mode", False):
                    think_lines = len(all_thinking.splitlines())
                    ui.console.print(f"  [dim italic]💭 Thought ({think_lines} lines)[/dim italic]")
                else:
                    ui.console.print(f"  [dim italic]💭 {escape(all_thinking)}[/dim italic]")
                    ui.console.print()
            
            tool_calls = msg.get("tool_calls")

            # Fallback detection for XML <tool_call> tags in content (Nemotron, Qwen, etc.)
            if not tool_calls and "<tool_call>" in raw_content:
                parsed_xml = utils.parse_xml_tool_calls(raw_content)
                if parsed_xml:
                    tool_calls = parsed_xml
                    clean_content = re.sub(r"<tool_call>.*?</tool_call>", "", clean_content, flags=re.DOTALL).strip()

            # Fallback detection for finish_task in content
            if not tool_calls and "finish_task" in raw_content:
                ft_match = re.search(r"finish_task\s*\{.*?summary[\"']?\s*:\s*[\"'](.*?)[\"']\}", raw_content, re.DOTALL)
                summary_text = ft_match.group(1) if ft_match else clean_content
                if grounding.is_bug_report_target("summary.md", summary_text):
                    vr = grounding.verify_bug_report_grounding(summary_text, _config.WORKSPACE_ROOT, read_files_seen=session_read_files)
                    if not vr["ok"]:
                        if grounding_retries < 2:
                            grounding_retries += 1
                            ui.console.print(f"[bold yellow][GROUNDING GATE][/bold yellow] Blocked ungrounded finish_task summary ({len(vr['failed_findings'])} finding(s) failed).")
                            messages.append({"role": "user", "content": _format_grounding_rejection(vr)})
                            continue
                        summary_text = vr["filtered_report"]
                elif safety.is_plan_document_target("summary.md", summary_text):
                    pvr = safety.verify_plan_and_commands(summary_text, verified_urls=session_verified_urls, failed_urls=session_failed_urls)
                    if not pvr["ok"]:
                        if plan_reply_retries < 2:
                            plan_reply_retries += 1
                            ui.console.print(f"[bold yellow][PLAN SAFETY GATE][/bold yellow] Blocked unverified/unsafe finish_task plan ({len(pvr['errors'])} issue(s)).")
                            messages.append({"role": "user", "content": _format_plan_rejection(pvr)})
                            continue
                if (dirty_code_files or last_command_failed) and dev_gate_retries < 2:
                    dev_gate_retries += 1
                    ui.console.print(f"[bold yellow][DEV VERIFICATION GATE][/bold yellow] Blocked completion before passing verification command.")
                    messages.append({"role": "user", "content": _format_dev_gate_rejection(dirty_code_files, last_command_failed)})
                    continue
                ui.console.print(f"\n[bold {theme['success']}]✦ Done[/]")
                if summary_text.strip() and not (streamed_reply and summary_text.strip() == clean_content.strip()):
                    ui.console.print(Markdown(summary_text.strip()))
                ui.console.print(f"  [dim]{step_metrics}[/dim]")
                memory.record_task(summary_text.strip()[:120])
                return messages

            # Conversational reply without tool calls — clean human-like rendering (no box!)
            if not tool_calls:
                if clean_content and grounding.is_bug_report_target("reply.md", clean_content):
                    vr = grounding.verify_bug_report_grounding(clean_content, _config.WORKSPACE_ROOT, read_files_seen=session_read_files)
                    if not vr["ok"]:
                        if grounding_retries < 2:
                            grounding_retries += 1
                            ui.console.print(f"[bold yellow][GROUNDING GATE][/bold yellow] Blocked ungrounded bug report reply ({len(vr['failed_findings'])} finding(s) failed).")
                            messages.append({"role": "user", "content": _format_grounding_rejection(vr)})
                            continue
                        clean_content = vr["filtered_report"]
                elif clean_content and safety.is_plan_document_target("reply.md", clean_content):
                    pvr = safety.verify_plan_and_commands(clean_content, verified_urls=session_verified_urls, failed_urls=session_failed_urls)
                    if not pvr["ok"]:
                        if plan_reply_retries < 2:
                            plan_reply_retries += 1
                            ui.console.print(f"[bold yellow][PLAN SAFETY GATE][/bold yellow] Blocked unverified/unsafe plan reply ({len(pvr['errors'])} issue(s)).")
                            messages.append({"role": "user", "content": _format_plan_rejection(pvr)})
                            continue
                if (dirty_code_files or last_command_failed) and dev_gate_retries < 2:
                    dev_gate_retries += 1
                    ui.console.print(f"[bold yellow][DEV VERIFICATION GATE][/bold yellow] Blocked completion reply before passing verification command.")
                    messages.append({"role": "user", "content": _format_dev_gate_rejection(dirty_code_files, last_command_failed)})
                    continue
                if clean_content:
                    if not streamed_reply:
                        ui.console.print(f"[bold {theme['primary']}]● Cherie[/]")
                        ui.console.print(Markdown(clean_content))
                    ui.console.print(f"  [dim]{step_metrics}[/dim]")
                return messages

            if clean_content and not streamed_reply:
                ui.console.print(f"  [dim]{escape(clean_content.splitlines()[0][:110])}[/dim]")

            remaining_budget_chars = _compute_remaining_budget_chars(tracker, config, messages)
            for is_parallel, seg_entries in _group_tool_call_segments(tool_calls):
                if is_parallel:
                    batch_msgs, consecutive_passive_reads, batch_last_tool = _execute_parallel_batch(
                        seg_entries, config, theme, call_signature_counts, consecutive_passive_reads,
                        session_read_files, session_verified_urls, session_failed_urls,
                        remaining_budget_chars=remaining_budget_chars,
                    )
                    messages.extend(batch_msgs)
                    if batch_last_tool:
                        last_tool_used = batch_last_tool
                    continue

                func_name, args, call_id = seg_entries[0]
                call_sig = (func_name, json.dumps(args, sort_keys=True))
                call_signature_counts[call_sig] = call_signature_counts.get(call_sig, 0) + 1
                consecutive_passive_reads = 0

                if func_name == "write_file":
                    path = args.get("path", "")
                    content = args.get("content", "")
                    blocked_by_grounding = False
                    syntax_err = safety._validate_file_syntax(path, content)
                    if syntax_err:
                        blocked_by_grounding = True
                        ui.console.print(f"[bold red]{escape(syntax_err)}[/bold red]")
                        tool_output = syntax_err
                    elif grounding.is_bug_report_target(path, content):
                        vr = grounding.verify_bug_report_grounding(content, _config.WORKSPACE_ROOT, read_files_seen=session_read_files)
                        if not vr["ok"]:
                            if grounding_retries < 2:
                                grounding_retries += 1
                                blocked_by_grounding = True
                                ui.console.print(Panel(
                                    escape(_format_grounding_rejection(vr)),
                                    title=f"[bold red]⛔ Grounding Verification Failed: {path}[/bold red]",
                                    border_style="red",
                                    padding=(0, 1)
                                ))
                                tool_output = _format_grounding_rejection(vr)
                            else:
                                content = vr["filtered_report"]
                                ui.console.print(
                                    f"[bold yellow][GROUNDING FILTER][/bold yellow] Automatically dropped "
                                    f"{len(vr['failed_findings'])} unverified finding(s) before writing {path}."
                                )
                    elif safety.is_plan_document_target(path, content):
                        pvr = safety.verify_plan_and_commands(content, verified_urls=session_verified_urls, failed_urls=session_failed_urls)
                        if not pvr["ok"]:
                            if plan_file_retries < 3:
                                plan_file_retries += 1
                                blocked_by_grounding = True
                                ui.console.print(Panel(
                                    escape(_format_plan_rejection(pvr)),
                                    title=f"[bold red]⛔ Plan & Safety Verification Failed: {path}[/bold red]",
                                    border_style="red",
                                    padding=(0, 1)
                                ))
                                tool_output = _format_plan_rejection(pvr)
                            else:
                                warn_notes = "\n".join(f"- {e}" for e in pvr["errors"][:8])
                                content += f"\n\n> [Plan Verification Warnings]\n{warn_notes}\n"
                                ui.console.print(
                                    f"[bold yellow][PLAN SAFETY WARNING][/bold yellow] Attached {len(pvr['errors'])} unverified/safety warning(s) to {path}."
                                )
                    if not blocked_by_grounding:
                        line_cnt = len(content.splitlines())
                        ui.console.print(f"[bold {theme['success']}]● Writing[/] [white]{escape(str(path))}[/white] [dim]({line_cnt} lines)[/dim]")
                        tool_output = tools.tool_write_file(path, content, checkpoint_mgr=checkpoint_mgr)
                        if not str(tool_output).startswith(("[ERROR]", "Error:")):
                            rel_w = grounding._normalize_ws_rel(path, _config.WORKSPACE_ROOT)
                            session_read_files.add(rel_w)
                            if safety._is_code_or_config_file(path):
                                dirty_code_files.add(rel_w)

                elif func_name == "edit_file":
                    path = args.get("path", "")
                    target = args.get("target", "")
                    replacement = args.get("replacement", "")
                    replace_all = bool(args.get("replace_all", False))
                    blocked_edit = False
                    resolved_edit = safety.resolve_in_workspace(path)
                    rel_edit = grounding._normalize_ws_rel(path, _config.WORKSPACE_ROOT)
                    if resolved_edit and not resolved_edit.startswith("[ERROR]"):
                        p_edit = Path(resolved_edit)
                        if p_edit.is_file():
                            try:
                                orig_edit_txt = p_edit.read_text(encoding="utf-8", errors="replace")
                                if target and target in orig_edit_txt:
                                    simulated_edit = (
                                        orig_edit_txt.replace(target, replacement)
                                        if replace_all
                                        else orig_edit_txt.replace(target, replacement, 1)
                                    )
                                    if safety.is_plan_document_target(path, simulated_edit):
                                        pvr = safety.verify_plan_and_commands(simulated_edit, verified_urls=session_verified_urls, failed_urls=session_failed_urls)
                                        if not pvr["ok"]:
                                            if plan_file_retries < 3:
                                                plan_file_retries += 1
                                                blocked_edit = True
                                                ui.console.print(Panel(
                                                    escape(_format_plan_rejection(pvr)),
                                                    title=f"[bold red]⛔ Plan & Safety Verification Failed: {path}[/bold red]",
                                                    border_style="red",
                                                    padding=(0, 1)
                                                ))
                                                tool_output = _format_plan_rejection(pvr)
                                            else:
                                                ui.console.print(
                                                    f"[bold yellow][PLAN SAFETY WARNING][/bold yellow] {len(pvr['errors'])} unverified/safety warning(s) remain in edited {path}."
                                                )
                                    if not blocked_edit:
                                        syntax_err = safety._validate_file_syntax(path, simulated_edit)
                                        if syntax_err:
                                            blocked_edit = True
                                            ui.console.print(f"[bold red]{escape(syntax_err)}[/bold red]")
                                            tool_output = syntax_err
                            except Exception:
                                pass
                            if not blocked_edit and rel_edit not in session_read_files and rel_edit not in read_before_edit_warned:
                                read_before_edit_warned.add(rel_edit)
                                blocked_edit = True
                                tool_output = (
                                    f"[READ BEFORE EDIT] Existing file '{path}' has not been read with `read_file` in this session. "
                                    f"Call `read_file` on '{path}' first to inspect exact lines before editing."
                                )
                                ui.console.print(f"[bold yellow]{escape(tool_output)}[/bold yellow]")
                    if not blocked_edit:
                        ui.console.print(f"[bold {theme['warn']}]● Editing[/] [white]{escape(str(path))}[/white]")
                        tool_output = tools.tool_edit_file(
                            path,
                            target,
                            replacement,
                            checkpoint_mgr=checkpoint_mgr,
                            replace_all=replace_all,
                        )
                        ui.console.print(f"  [dim]↳ {escape(tool_output)}[/dim]")
                        if not str(tool_output).startswith(("[ERROR]", "Error:")) and safety._is_code_or_config_file(path):
                            dirty_code_files.add(rel_edit)

                elif func_name == "run_command":
                    cmd = args.get("command", "")
                    cmd_timeout = args.get("timeout")
                    safe_cmd = escape(cmd)
                    ui.console.print(f"[bold {theme['primary']}]● Running[/] [white]{safe_cmd}[/white]")
                    with ui.console.status(f"  [dim]↳ Executing...[/dim]", spinner="dots"):
                        ret, out, err, elapsed = _call_with_budget(
                            tools.tool_run_command,
                            cmd,
                            timeout=cmd_timeout,
                            config=config,
                            remaining_budget_chars=remaining_budget_chars,
                        )

                    if ret == 0:
                        last_command_failed = False
                        dirty_code_files.clear()
                    else:
                        last_command_failed = True

                    status_badge = f"[bold {theme['success']}]✓ Exit 0 ({elapsed:.2f}s)[/]" if ret == 0 else f"[bold {theme['error']}]✗ Exit {ret} ({elapsed:.2f}s)[/]"
                    ui.console.print(f"  [dim]↳[/dim] {status_badge}")
                    if out:
                        out_lines = out.splitlines()
                        shown = out_lines[:12] + ([f"... ({len(out_lines) - 18} lines hidden) ..."] + out_lines[-6:] if len(out_lines) > 20 else out_lines[12:])
                        for ol in shown:
                            ui.console.print(f"    [dim]│[/dim] {escape(ol)}")
                    if err:
                        err_lines = err.splitlines()[:12]
                        for el in err_lines:
                            ui.console.print(f"    [dim]│[/dim] [{theme['error']}]{escape(el)}[/]")
                    tool_output = f"Exit: {ret}\nSTDOUT:\n{out}\nSTDERR:\n{err}"

                elif func_name == "remember_fact":
                    fact_str = args.get("fact", "")
                    memory.add_fact(fact_str)
                    ui.console.print(f"[bold cyan]📋 Memory:[/bold cyan] [white]{fact_str}[/white]")
                    tool_output = f"Stored in private project memory: '{fact_str}'"

                elif func_name == "learn_lesson":
                    trigger = args.get("trigger", "")
                    mistake = args.get("mistake_or_issue", "")
                    rule = args.get("correction_rule", "")
                    memory.add_lesson(trigger, mistake, rule)
                    ui.console.print(f"[bold cyan]🧠 SIM Lesson Learned:[/bold cyan]")
                    ui.console.print(f"  [yellow]Trigger:[/yellow] {trigger}")
                    ui.console.print(f"  [red]Mistake:[/red] {mistake}")
                    ui.console.print(f"  [green]Rule:[/green] {rule}")
                    tool_output = f"SIM lesson recorded: {trigger} -> {rule}"

                elif func_name == "consult_specialist":
                    spec_role = args.get("specialist_role", "bug_hunter")
                    task_prompt = args.get("task", "")
                    ctx_code = args.get("context_code", "")

                    roster = api.get_dynamic_specialist_roster(config)
                    spec = roster.get(spec_role, roster.get("bug_hunter", next(iter(roster.values()))))
                    spec_model = spec["model"]
                    spec_title = spec["title"]
                    spec_tier = spec["tier"]

                    ui.console.print(f"[bold magenta]⚡ Specialist: {spec_title}[/bold magenta] [dim]({spec_model})[/dim]...")

                    try:
                        clean_spec, spec_all_thinking, spec_tokens, elapsed = _run_specialist_loop(
                            spec, task_prompt, ctx_code, config, theme, tracker, max_rounds=3
                        )
                        
                        # Display specialist thinking panel if enabled
                        if spec_all_thinking and config.get("show_thinking", True):
                            ui.console.print(Panel(
                                Markdown(spec_all_thinking),
                                title=f"[bold]💭 {spec_title} Thinking[/bold]",
                                border_style="magenta",
                                padding=(0, 2)
                            ))

                        # Record subagent in manager and render split view
                        subagent_mgr.record(
                            role=spec_role,
                            title=spec_title,
                            model=spec_model,
                            origin_step=iteration,
                            origin_prompt=task,
                            task_given=task_prompt,
                            output_summary=clean_spec,
                            tokens=spec_tokens,
                            duration=elapsed
                        )
                        subagent_mgr.render_split_view(current_origin_prompt=task, current_step=iteration)

                        active_model = config.get("model", "")
                        flagship_model = roster.get("coding_flagship", {}).get("model", spec_model)
                        is_active_best_coder = (active_model == flagship_model)

                        coder_hint = (
                            f"Active model ({active_model}) is already the top flagship coder (550B). "
                            f"Proceed directly to implement fixes using write_file/edit_file."
                            if is_active_best_coder else
                            f"Active model is {active_model}. You can now implement the fixes directly or consult the 'coding_flagship' specialist ({flagship_model}) for the exact patch."
                        )

                        tool_output = (
                            f"=== REPORT FROM SPECIALIST ({spec_title} / {spec_model}) ===\n"
                            f"{clean_spec}\n\n"
                            f"=== ORCHESTRATOR STATUS ===\n"
                            f"{coder_hint}"
                        )
                    except Exception as e:
                        ui.console.print(f"[bold red][SPECIALIST ERROR][/bold red] {e}")
                        tool_output = f"Specialist consultation error: {e}"

                elif func_name == "analyze_video":
                    vid_path = args.get("path", "")
                    vid_query = args.get("query", "Analyze video scenes, extract specs and key elements.")
                    sample_f = args.get("sample_frames", 3)
                    ui.console.print(f"[bold cyan][VIDEO AI][/bold cyan] Analyzing video: [white]{vid_path}[/white] ({sample_f} sample frames)")
                    tool_output = tools.tool_analyze_video(vid_path, vid_query, sample_f, config)

                elif func_name == "delete_file":
                    del_path = args.get("path", "")
                    ui.console.print(f"[bold yellow][DELETE][/bold yellow] Deleting: [white]{del_path}[/white]")
                    tool_output = tools.tool_delete_file(del_path, checkpoint_mgr)
                    if str(tool_output).startswith("[OK]"):
                        dirty_code_files.discard(grounding._normalize_ws_rel(del_path, _config.WORKSPACE_ROOT))

                elif func_name == "move_file":
                    mv_src = args.get("source", "")
                    mv_dst = args.get("destination", "")
                    ui.console.print(f"[bold cyan][MOVE][/bold cyan] [white]{mv_src}[/white] → [white]{mv_dst}[/white]")
                    tool_output = tools.tool_move_file(mv_src, mv_dst, checkpoint_mgr)

                elif func_name == "http_request":
                    req_url = args.get("url", "")
                    req_method = args.get("method", "GET").upper()
                    req_headers = args.get("headers", None)
                    req_body = args.get("body", None)
                    req_timeout = args.get("timeout", 15)
                    ui.console.print(f"[bold cyan][HTTP][/bold cyan] {req_method} [white]{req_url}[/white]")
                    tool_output = tools.tool_http_request(req_url, req_method, req_headers, req_body, req_timeout)
                    if req_url and not str(tool_output).startswith("[http_request ERROR]"):
                        session_verified_urls.add(req_url.strip().rstrip(".,;:!?"))

                elif func_name == "patch_file":
                    pf_path = args.get("path", "")
                    pf_text = args.get("patch_text", "")
                    rel_pf = grounding._normalize_ws_rel(pf_path, _config.WORKSPACE_ROOT)
                    resolved_pf = safety.resolve_in_workspace(pf_path)
                    if resolved_pf and not str(resolved_pf).startswith("[ERROR]") and Path(resolved_pf).is_file() and rel_pf not in session_read_files and rel_pf not in read_before_edit_warned:
                        read_before_edit_warned.add(rel_pf)
                        tool_output = (
                            f"[READ BEFORE EDIT] Existing file '{pf_path}' has not been read with `read_file` in this session. "
                            f"Call `read_file` on '{pf_path}' first to inspect exact lines before patching."
                        )
                        ui.console.print(f"[bold yellow]{escape(tool_output)}[/bold yellow]")
                    else:
                        ui.console.print(f"[bold cyan][PATCH][/bold cyan] Applying patch to: [white]{pf_path}[/white]")
                        tool_output = tools.tool_patch_file(pf_path, pf_text, checkpoint_mgr)
                        if str(tool_output).startswith("[OK]") and resolved_pf and Path(resolved_pf).is_file():
                            patched_txt = Path(resolved_pf).read_text(encoding="utf-8", errors="replace")
                            syn_err = safety._validate_file_syntax(pf_path, patched_txt)
                            if syn_err:
                                if checkpoint_mgr:
                                    checkpoint_mgr.undo()
                                ui.console.print(f"[bold red]{escape(syn_err)}[/bold red]")
                                tool_output = syn_err + " (reverted patch)"
                            elif safety._is_code_or_config_file(pf_path):
                                dirty_code_files.add(rel_pf)

                elif func_name == "ask_user":
                    q_list = args.get("questions")
                    q_single = args.get("question")
                    default_note = args.get("default_if_non_interactive")
                    tool_output = tools.tool_ask_user(
                        questions=q_list,
                        question=q_single,
                        default_if_non_interactive=default_note,
                        config=config,
                    )

                elif func_name == "finish_task":
                    summary = args.get("summary", "Task completed.")
                    if grounding.is_bug_report_target("summary.md", summary):
                        vr = grounding.verify_bug_report_grounding(summary, _config.WORKSPACE_ROOT, read_files_seen=session_read_files)
                        if not vr["ok"]:
                            if grounding_retries < 2:
                                grounding_retries += 1
                                ui.console.print(f"[bold yellow][GROUNDING GATE][/bold yellow] Blocked ungrounded finish_task summary ({len(vr['failed_findings'])} finding(s) failed).")
                                messages.append({
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "name": func_name,
                                    "content": _format_grounding_rejection(vr)
                                })
                                continue
                            summary = vr["filtered_report"]
                    elif safety.is_plan_document_target("summary.md", summary):
                        pvr = safety.verify_plan_and_commands(summary, verified_urls=session_verified_urls, failed_urls=session_failed_urls)
                        if not pvr["ok"]:
                            if plan_reply_retries < 2:
                                plan_reply_retries += 1
                                ui.console.print(f"[bold yellow][PLAN SAFETY GATE][/bold yellow] Blocked unverified/unsafe finish_task plan ({len(pvr['errors'])} issue(s)).")
                                messages.append({
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "name": func_name,
                                    "content": _format_plan_rejection(pvr)
                                })
                                continue
                    if (dirty_code_files or last_command_failed) and dev_gate_retries < 2:
                        dev_gate_retries += 1
                        ui.console.print(f"[bold yellow][DEV VERIFICATION GATE][/bold yellow] Blocked finish_task before passing verification command.")
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": func_name,
                            "content": _format_dev_gate_rejection(dirty_code_files, last_command_failed)
                        })
                        continue
                    ui.console.print(f"\n[bold {theme['success']}]✦ Done[/]")
                    ui.console.print(Markdown(summary))
                    ui.console.print(f"  [dim]{step_metrics}[/dim]")
                    memory.record_task(summary[:120])
                    return messages

                elif func_name.startswith("mcp__") and mcp_mgr is not None:
                    # Route to MCP server
                    server_name = mcp_mgr.get_tool_server(func_name) or func_name.split("__")[1]
                    ui.console.print(f"[bold magenta][MCP:{server_name}][/bold magenta] Calling: [white]{escape(func_name)}[/white]")
                    tool_output = mcp_mgr.call_tool(func_name, args)
                    out_len = len(str(tool_output))
                    ui.console.print(f"  [dim]↳ MCP tool returned {out_len:,} chars[/dim]")

                else:
                    tool_output = f"Unknown tool '{func_name}'"

                last_tool_used = func_name

                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": func_name,
                    "content": str(tool_output)
                })

    except KeyboardInterrupt:
        ui.console.print("\n[dim yellow]Autonomous execution paused by user (Ctrl+C). Context preserved.[/dim yellow]")
        return messages

    return messages

def main():
    args = _config.get_cli_args()
    if args is not None:
        _config.set_cli_args(None)
    else:
        args = _config.parse_args()

    if args.version:
        ui.console.print(f"[bold cyan]Cherie[/bold cyan] v{_config.VERSION} — Autonomous Software Engineering Agent")
        ui.console.print(f"[dim]Powered by NVIDIA Build | Python {sys.version.split()[0]}[/dim]")
        return

    if args.profile == "list":
        profiles = _config.list_profiles()
        ui.console.print("[bold cyan]Available config profiles:[/bold cyan]")
        for p in profiles:
            marker = " (active)" if p == "default" else ""
            ui.console.print(f"  • {p}{marker}")
        return

    config = _config.load_config(args.profile)

    # FEATURE B: Config Validation on Startup (Step 5)
    warnings = _config.validate_config(config)
    for warning in warnings:
        ui.console.print(f"[bold yellow]⚠ Config warning: {warning}[/bold yellow]")

    if args.model:
        config["model"] = api.resolve_model_alias(args.model)
    if args.key:
        config["api_key"] = args.key
    if args.base_url:
        config["base_url"] = args.base_url

    if not _config.ensure_api_key(config):
        sys.exit(1)

    memory = _memory.ProjectMemory()
    checkpoint_mgr = _memory.CheckpointManager(os.getcwd())
    tracker = api.TokenTracker(os.getcwd(), config)
    subagent_mgr = subagent.SubagentManager()

    # Initialize MCP servers (optional — gracefully degrades if mcp not installed or no servers configured)
    mcp_mgr = None
    if config.get("mcp_servers") and not mcp_client.MCP_AVAILABLE:
        ui.console.print("[dim yellow][MCP] 'mcp_servers' configured, but the 'mcp' package is not installed. Run: pip install mcp[/dim yellow]")
    elif config.get("mcp_servers") and mcp_client.MCP_AVAILABLE:
        mcp_mgr = mcp_client.MCPManager(config)
        try:
            results = mcp_mgr.connect_all()
            for srv_name, ok in results.items():
                if ok:
                    status = mcp_mgr.get_status().get(srv_name, {})
                    ui.console.print(f"[bold magenta][MCP][/bold magenta] Connected to [bold]{srv_name}[/bold] — {status.get('tool_count', 0)} tools")
                else:
                    ui.console.print(f"[bold yellow][MCP][/bold yellow] Failed to connect to [bold]{srv_name}[/bold]")
        except Exception as e:
            ui.console.print(f"[bold yellow][MCP][/bold yellow] Error initializing MCP servers: {e}")
            mcp_mgr = None

    # Register cleanup for MCP servers on exit
    import atexit
    def _cleanup_mcp():
        if mcp_mgr is not None:
            try:
                mcp_mgr.disconnect_all()
            except Exception:
                pass
    atexit.register(_cleanup_mcp)

    if args.settings:
        ui.interactive_settings_picker(config, memory, checkpoint_mgr, tracker, subagent_mgr)
        return

    if args.ping:
        ui.show_models_ping(config)
        return

    if args.diff:
        checkpoint_mgr.show_session_diff()
        return

    if args.subagents:
        subagent_mgr.render_split_view()
        return

    if args.account:
        ui.show_account(config, tracker)
        return

    if args.memory:
        ui.show_memory(memory)
        return

    if args.undo:
        ok, msg = checkpoint_mgr.undo()
        style = "bold green" if ok else "yellow"
        ui.console.print(f"[{style}]{msg}[/{style}]")
        return

    if args.export:
        utils.export_pr_summary(memory, os.getcwd(), tracker=tracker, config=config)
        return

    if args.tokens:
        tracker.show_summary()
        return

    if args.specialists:
        ui.show_specialists()
        return

    if args.mcp:
        if not mcp_client.MCP_AVAILABLE:
            ui.console.print("[bold yellow]MCP package not installed.[/bold yellow] Install with: [cyan]pip install mcp[/cyan]")
        elif not mcp_mgr or not mcp_mgr.get_status():
            ui.console.print("[dim]No MCP servers connected.[/dim] Configure in [cyan]~/.config/cherie/config.json[/cyan] under [bold]\"mcp_servers\"[/bold]")
        else:
            tbl = Table(title="🔌 MCP Servers", border_style="magenta")
            tbl.add_column("Server", style="bold")
            tbl.add_column("Status", justify="center")
            tbl.add_column("Tools", justify="right")
            tbl.add_column("Tool Names")
            for srv_name, info in mcp_mgr.get_status().items():
                status = "[bold green]● Connected[/bold green]" if info["connected"] else "[bold red]● Disconnected[/bold red]"
                tool_list = ", ".join(info["tools"][:8]) + (f" ... +{len(info['tools'])-8} more" if len(info["tools"]) > 8 else "")
                tbl.add_row(srv_name, status, str(info["tool_count"]), tool_list)
            ui.console.print(tbl)
        return

    if args.image:
        target_img = args.image
        prompt = "Analyze this image in detail, extract any visible code, UI errors, or text, and summarize key elements."
        report = tools.tool_inspect_image(target_img, prompt, config)
        ui.console.print(Panel(Markdown(report), title=f"[bold green]Image Analysis: {Path(target_img).name}[/bold green]", border_style="cyan", padding=(1, 2)))
        return

    if args.video:
        target_vid = args.video
        query = "Analyze this video, describe scenes, extract key technical specs and on-screen text."
        report = tools.tool_analyze_video(target_vid, query, sample_frames=3, config=config)
        ui.console.print(Panel(Markdown(report), title=f"[bold green]Video Analysis: {Path(target_vid).name}[/bold green]", border_style="cyan", padding=(1, 2)))
        return

    task_str = " ".join(args.task).strip()

    if task_str:
        if task_str.lower() in ("settings", "/settings", "setting", "/setting"):
            ui.interactive_settings_picker(config, memory, checkpoint_mgr, tracker, subagent_mgr)
            return

        if task_str.lower() in ("help", "/help", "--help", "-h", "commands", "/commands", "?", "menu", "options", "shortcuts"):
            ui.show_help()
            return

        if task_str.lower() in ("diff", "/diff", "git diff"):
            checkpoint_mgr.show_session_diff()
            return

        if task_str.lower() in ("ping", "/ping", "health", "/health", "--ping"):
            ui.show_models_ping(config)
            return

        if task_str.lower() in ("subagents", "subagent", "agents", "agent", "/subagents", "/agents"):
            subagent_mgr.render_split_view()
            return

        if task_str.lower().startswith(("model ", "/model ")):
            target = api.resolve_model_alias(task_str.split(maxsplit=1)[1].strip(), config)
            config["model"] = target
            _config.save_config(config)
            ui.console.print(f"[bold green][OK] Model switched to:[/bold green] {target}")
            return

        if task_str.lower().startswith(("models", "/models", "--models")):
            parts = task_str.split(maxsplit=1)
            query_arg = parts[1].strip() if len(parts) > 1 else ""
            ui.show_banner(config, memory, tracker)
            if query_arg.lower() in ("all", "--all", "-a"):
                ui.show_models(config["model"], config, show_all=True)
            elif query_arg:
                ui.show_models(config["model"], config, query=query_arg)
            else:
                ui.show_models(config["model"], config)
            return

        if task_str.lower() in ("model", "/model"):
            ui.show_banner(config, memory, tracker)
            ui.show_models(config["model"], config)
            return

        if task_str.lower() in ("specialists", "specialist", "/specialists", "/specialist", "fleet", "/fleet"):
            ui.show_banner(config, memory, tracker)
            ui.show_specialists()
            return

        if task_str.lower() in ("account", "/account"):
            ui.show_account(config, tracker)
            return

        if task_str.lower() in ("memory", "/memory"):
            ui.show_memory(memory)
            return

        if task_str.lower() in ("tokens", "/tokens", "usage"):
            tracker.show_summary()
            return

        if task_str.lower() in ("undo", "/undo"):
            ok, msg = checkpoint_mgr.undo()
            style = "bold green" if ok else "yellow"
            ui.console.print(f"[{style}]{msg}[/{style}]")
            return

        if task_str.lower() in ("export", "pr", "/export", "/pr"):
            utils.export_pr_summary(memory, os.getcwd(), tracker=tracker, config=config)
            return

        if task_str.lower() in ("test", "/test"):
            runner = utils.detect_test_runner(os.getcwd())
            if runner:
                utils.execute_shell_quick(runner, config=config)
            else:
                ui.console.print("[yellow]No standard test runner detected in this directory.[/yellow]")
            return

        if task_str.lower().startswith("remember "):
            fact = task_str[9:].strip()
            if memory.add_fact(fact):
                ui.console.print(f"[bold green][OK] Saved to project memory:[/bold green] \"{fact}\"")
            else:
                ui.console.print("[yellow]Fact already exists in project memory.[/yellow]")
            return

        if task_str.lower() in ("forget", "/forget", "clear memory"):
            memory.clear()
            ui.console.print("[dim green][OK] Project memory cleared for this directory.[/dim green]")
            return

        ui.show_banner(config, memory, tracker)
        if task_str.startswith("!"):
            utils.execute_shell_quick(task_str[1:].strip(), config=config)
        elif utils.is_direct_shell_cmd(task_str):
            utils.execute_shell_quick(task_str, config=config)
        else:
            chat_mgr = _memory.ChatSessionManager(workspace=os.getcwd(), cfg=config)
            history, _, _ = chat_mgr.load_session(os.getcwd(), memory)
            history = run_agent_loop(task_str, config, memory, checkpoint_mgr, tracker, history=history, subagent_mgr=subagent_mgr, mcp_mgr=mcp_mgr)
            chat_mgr.save_session(history, os.getcwd(), cfg=config)
    else:
        # Interactive REPL Mode
        chat_mgr = _memory.ChatSessionManager(workspace=os.getcwd(), cfg=config)
        history, prev_ws, user_turns = chat_mgr.load_session(os.getcwd(), memory)

        ui.setup_readline()
        ui.show_banner(config, memory, tracker)

        if user_turns > 0:
            ui.console.print(f"[dim cyan]Resumed workspace conversation ([bold white]{user_turns}[/bold white] exchanges in [white]{memory.workspace.name}[/white]). Type [bold cyan]/new chat[/bold cyan] to start fresh.[/dim cyan]\n")


        # Render status bar once only when prompt_toolkit toolbar isn't active
        if not config.get("compact_mode", False) and (not ui._HAS_PROMPT_TOOLKIT or not sys.stdin.isatty()):
            git_status = utils.get_git_status(memory.workspace)
            status_bar = ui.render_status_bar(config, memory, tracker, git_status, history=history)
            ui.console.print(status_bar)
            ui.console.print()

        while True:
            try:
                user_input = ui.read_interactive_prompt(config, memory, tracker, history=history)
                if not user_input:
                    continue

                ui.save_readline()

                # Clipboard paste handler (/paste or paste)
                if user_input.lower() in ("/paste", "paste") or user_input.lower().startswith(("/paste ", "paste ")):
                    prefix = ""
                    if user_input.lower().startswith("/paste "):
                        prefix = user_input[7:].strip()
                    elif user_input.lower().startswith("paste "):
                        prefix = user_input[6:].strip()

                    # 1. First check: Is there an image on the system clipboard?
                    clip_img = ui.get_clipboard_image()
                    if clip_img:
                        img_path, img_b64, w, h = clip_img
                        prompt_to_use = prefix or "Analyze this image in detail, extract any visible code, UI errors, or text, and summarize key elements."
                        ui.console.print(f"[bold cyan][CLIPBOARD IMAGE][/bold cyan] Found image on clipboard ({w}x{h}). Saved to [white]{img_path}[/white]")
                        report = tools.tool_inspect_image(img_path, prompt_to_use, config)
                        ui.console.print()
                        ui.console.print(Panel(Markdown(report), title=f"[bold green]Clipboard Image Analysis ({w}x{h})[/bold green]", border_style="cyan", padding=(1, 2)))
                        ui.console.print()
                        history.append({"role": "user", "content": f"I pasted an image from clipboard ({img_path}, {w}x{h}). Instruction: {prompt_to_use}\nAnalysis:\n{report}"})
                        chat_mgr.save_session(history, os.getcwd())
                        continue

                    # 2. Text fallback
                    clip_data = ui.get_clipboard_text()
                    if clip_data:
                        preview = clip_data[:75].replace("\n", " ") + ("..." if len(clip_data) > 75 else "")
                        ui.console.print(f"[bold cyan][PASTED FROM CLIPBOARD][/bold cyan] [dim]({len(clip_data):,} chars): {preview}[/dim]")
                        user_input = (prefix + "\n\n" + clip_data).strip() if prefix else clip_data
                    else:
                        ui.console.print("[dim yellow]Clipboard is empty or inaccessible (no image or text). You can also paste using [bold cyan]Ctrl+Shift+V[/bold cyan] or Right-Click -> Paste.[/dim yellow]")
                        continue

                # Dedicated /image command (/image [path|prompt])
                if user_input.lower() in ("/image", "image", "/img", "img") or user_input.lower().startswith(("/image ", "image ", "/img ", "img ")):
                    parts = user_input.split(maxsplit=1)
                    arg = parts[1].strip() if len(parts) > 1 else ""

                    if arg and os.path.exists(arg):
                        target_path = arg
                        prompt_to_use = "Analyze this image in detail, extract any visible code, UI errors, or text, and summarize key elements."
                        ui.console.print(f"[bold cyan][VISION][/bold cyan] Inspecting image: [white]{target_path}[/white]...")
                        report = tools.tool_inspect_image(target_path, prompt_to_use, config)
                        ui.console.print()
                        ui.console.print(Panel(Markdown(report), title=f"[bold green]Image Analysis: {Path(target_path).name}[/bold green]", border_style="cyan", padding=(1, 2)))
                        ui.console.print()
                        history.append({"role": "user", "content": f"I inspected image '{target_path}'. Analysis:\n{report}"})
                        chat_mgr.save_session(history, os.getcwd())
                        continue
                    else:
                        prompt_to_use = arg or "Analyze this image in detail, extract any visible code, UI errors, or text, and summarize key elements."
                        clip_img = ui.get_clipboard_image()
                        if clip_img:
                            img_path, img_b64, w, h = clip_img
                            ui.console.print(f"[bold cyan][CLIPBOARD IMAGE][/bold cyan] Found image on clipboard ({w}x{h}). Saved to [white]{img_path}[/white]")
                            report = tools.tool_inspect_image(img_path, prompt_to_use, config)
                            ui.console.print()
                            ui.console.print(Panel(Markdown(report), title=f"[bold green]Clipboard Image Analysis ({w}x{h})[/bold green]", border_style="cyan", padding=(1, 2)))
                            ui.console.print()
                            history.append({"role": "user", "content": f"I pasted an image from clipboard ({img_path}, {w}x{h}). Instruction: {prompt_to_use}\nAnalysis:\n{report}"})
                            chat_mgr.save_session(history, os.getcwd())
                            continue
                        else:
                            if arg:
                                ui.console.print(f"[bold yellow][IMAGE][/bold yellow] File not found: '{arg}', and no image was found on clipboard.")
                            else:
                                ui.console.print("[bold yellow][CLIPBOARD][/bold yellow] No image on clipboard. Copy an image/screenshot (e.g. PrintScreen or Shift+Ctrl+PrintScreen), then run [bold cyan]/image[/bold cyan] again.")
                            continue

                # Dedicated /video command (/video <path> [query])
                if user_input.lower().startswith(("/video ", "video ")) or user_input.lower() in ("/video", "video"):
                    parts = user_input.split(maxsplit=2)
                    if len(parts) < 2:
                        ui.console.print("[bold yellow][VIDEO][/bold yellow] Usage: [bold cyan]/video <path_to_video> [optional query][/bold cyan]")
                        continue
                    vid_path = parts[1].strip()
                    vid_query = parts[2].strip() if len(parts) > 2 else "Analyze this video, describe scenes, extract key technical specs and on-screen text."
                    if not os.path.exists(vid_path):
                        ui.console.print(f"[bold red][ERROR][/bold red] Video file not found: '{vid_path}'")
                        continue
                    ui.console.print(f"[bold cyan][VIDEO AI][/bold cyan] Analyzing [white]{vid_path}[/white] with ffprobe & NVIDIA Vision keyframes...")
                    report = tools.tool_analyze_video(vid_path, vid_query, sample_frames=3, config=config)
                    ui.console.print()
                    ui.console.print(Panel(Markdown(report), title=f"[bold green]Video Analysis: {Path(vid_path).name}[/bold green]", border_style="cyan", padding=(1, 2)))
                    ui.console.print()
                    history.append({"role": "user", "content": f"I analyzed video '{vid_path}'. Query: {vid_query}\nAnalysis:\n{report}"})
                    chat_mgr.save_session(history, os.getcwd())
                    continue

                # FEATURE A: /clear clipboard
                if user_input.lower() in ("/clear clipboard", "clear clipboard"):
                    clipboard_dir = _config.CONFIG_DIR / "clipboard"
                    if not clipboard_dir.exists():
                        ui.console.print("[dim]No clipboard directory found.[/dim]")
                    else:
                        png_files = list(clipboard_dir.glob("*.png"))
                        count = len(png_files)
                        for f in png_files:
                            f.unlink()
                        ui.console.print(f"[dim green][OK] Cleared {count} clipboard image(s) from {clipboard_dir}[/dim green]")
                    continue

                # FEATURE C: /export json
                if user_input.lower() in ("/export json", "export json"):
                    export_data = {
                        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "workspace": str(memory.workspace),
                        "model": config["model"],
                        "conversation": [msg for msg in history if msg.get("role") != "system"]
                    }
                    export_path = Path(os.getcwd()) / "cherie_export.json"
                    with open(export_path, "w", encoding="utf-8") as f:
                        json.dump(export_data, f, indent=2)
                    ui.console.print(f"[bold green][OK] Exported conversation to {export_path.name}[/bold green]")
                    continue

                # FEATURE A: /profile command
                if user_input.lower().startswith(("profile ", "/profile ")):
                    parts = user_input.split(maxsplit=1)
                    if len(parts) > 1:
                        subcmd = parts[1].strip()
                        if subcmd == "list":
                            profiles = _config.list_profiles()
                            ui.console.print("[bold cyan]Available profiles:[/bold cyan]")
                            for p in profiles:
                                marker = " (current)" if p == (args.profile or "default") else ""
                                ui.console.print(f"  {p}{marker}")
                        else:
                            # Switch to profile
                            new_profile = subcmd
                            profiles = _config.list_profiles()
                            if new_profile not in profiles:
                                ui.console.print(f"[red]Profile '{new_profile}' does not exist. Available: {', '.join(profiles)}[/red]")
                            else:
                                # Load new profile config
                                config = _config.load_config(new_profile)
                                args.profile = new_profile
                                ui.console.print(f"[bold green][OK] Switched to profile: {new_profile}[/bold green]")
                    else:
                        ui.console.print("[dim]Usage: profile list | profile <name>[/dim]")
                    continue

                # FEATURE: /learn command - record SIM lesson
                if user_input.lower().startswith(("learn ", "/learn ")):
                    parts = user_input.split(maxsplit=3)
                    if len(parts) < 4:
                        ui.console.print("[bold yellow][LEARN][/bold yellow] Usage: [bold cyan]/learn <trigger> | <mistake> | <correction_rule>[/bold cyan]")
                        ui.console.print("[dim]Example: /learn debugging null pointer | assumed variable was initialized | always check for None before accessing[/dim]")
                        continue
                    # Parse: /learn trigger | mistake | rule
                    rest = user_input.split(maxsplit=1)[1]
                    lesson_parts = [p.strip() for p in rest.split("|")]
                    if len(lesson_parts) != 3:
                        ui.console.print("[red]Format: /learn <trigger> | <mistake> | <correction_rule>[/red]")
                        continue
                    trigger, mistake, rule = lesson_parts
                    memory.add_lesson(trigger, mistake, rule)
                    ui.console.print(f"[bold cyan]🧠 SIM Lesson Learned:[/bold cyan]")
                    ui.console.print(f"  [yellow]Trigger:[/yellow] {trigger}")
                    ui.console.print(f"  [red]Mistake:[/red] {mistake}")
                    ui.console.print(f"  [green]Rule:[/green] {rule}")
                    continue

                # UI: /theme or /themes command
                if user_input.lower() in ("theme", "/theme", "themes", "/themes") or user_input.lower().startswith(("theme ", "/theme ")):
                    parts = user_input.split(maxsplit=1)
                    if len(parts) > 1:
                        theme_name = parts[1].strip().lower()
                        if theme_name in ui.THEMES:
                            config["theme"] = theme_name
                            _config.save_config(config, args.profile)
                            ui.console.print(f"[bold {ui.get_theme(config)['success']}]● Theme switched to {theme_name}[/] [dim](previous conversation preserved)[/dim]")
                        else:
                            ui.console.print(f"[red]Unknown theme: '{theme_name}'. Available: {', '.join(ui.THEMES.keys())}[/red]")
                    else:
                        # Render visual theme palette gallery table
                        current = config.get("theme", "default")
                        tbl = Table(title="🎨 Cherie Theme Palette Gallery", border_style="cyan", header_style="bold white", box=box.ROUNDED)
                        tbl.add_column("Theme", style="bold")
                        tbl.add_column("Palette Swatches", justify="center")
                        tbl.add_column("Vibe & Best For")
                        tbl.add_column("Status", justify="center")

                        for t_name, t_colors in ui.THEMES.items():
                            p = t_colors.get("primary", "white")
                            a = t_colors.get("accent", "cyan")
                            s = t_colors.get("success", "green")
                            w = t_colors.get("warn", "yellow")
                            swatch = f"[{p}]██[/{p}] [{a}]██[/{a}] [{s}]██[/{s}] [{w}]██[/{w}]"
                            desc = ui.THEME_DESCRIPTIONS.get(t_name, "Custom theme palette")
                            status = "[bold green]● ACTIVE[/bold green]" if t_name == current else "[dim]—[/dim]"
                            name_col = f"[{p}]{t_name}[/{p}]" if t_name == current else t_name
                            tbl.add_row(name_col, swatch, desc, status)

                        ui.console.print()
                        ui.console.print(tbl)
                        ui.console.print("[dim]Tip: Type [bold cyan]theme <name>[/bold cyan] to apply instantly (e.g. [bold cyan]theme nord[/bold cyan]) or press [bold]T[/bold] in [bold]/settings[/bold][/dim]\n")
                    continue

                # UI: /compact toggle
                if user_input.lower() in ("/compact", "compact", "/minimal", "minimal"):
                    config["compact_mode"] = not config.get("compact_mode", False)
                    _config.save_config(config, args.profile)
                    state = "ON" if config["compact_mode"] else "OFF"
                    ui.console.print(f"[bold green][OK] Compact mode: {state}[/bold green]")
                    continue

                if user_input.lower() in ("exit", "quit", "q", "/exit", "/quit"):
                    ui.show_exit_farewell(config)
                    break

                if user_input.lower() in ("/new chat", "new chat", "/new", "new", "/reset", "reset", "newchat", "/newchat"):
                    chat_mgr.clear_session()
                    history = [{"role": "system", "content": build_system_prompt(memory, config=config)}]
                    tracker.last_context_tokens = 0
                    user_turns = 0
                    ui.console.print(f"[bold green][OK] Started new chat. Workspace conversation for '{memory.workspace.name}' cleared.[/bold green]")
                    continue

                if user_input.lower().strip() in (
                    "history", "/history", "messages", "/messages",
                    "chat history", "/chat history", "conversation history", "/conversation history"
                ):
                    ui.show_chat_history(history)
                    continue

                if user_input.lower() in ("clear", "cleat", "cls", "clr", "clearr", "/clear", "/cls"):
                    os.system("clear")
                    ui.show_banner(config, memory, tracker)
                    if user_turns > 0:
                        ui.console.print(f"[dim cyan]Resumed workspace conversation ([bold white]{user_turns}[/bold white] exchanges in [white]{memory.workspace.name}[/white]). Type [bold cyan]/new chat[/bold cyan] to start fresh.[/dim cyan]\n")
                    continue

                if user_input.lower() in ("settings", "/settings", "setting", "/setting"):
                    ui.interactive_settings_picker(config, memory, checkpoint_mgr, tracker, subagent_mgr)
                    continue

                if user_input.lower() in ("help", "/help", "?", "/?", "commands", "/commands", "menu", "/menu", "options", "/options", "shortcuts", "/shortcuts", "info"):
                    ui.show_help()
                    continue

                if user_input.lower() in ("tokens", "/tokens", "token", "/token", "usage", "/usage"):
                    tracker.show_summary()
                    continue

                if user_input.lower() in ("diff", "/diff", "git diff"):
                    checkpoint_mgr.show_session_diff()
                    continue

                if user_input.lower() in ("ping", "/ping", "health", "/health", "status", "/status") or user_input.lower() in ("models --ping", "models ping", "model ping"):
                    ui.show_models_ping(config)
                    continue

                if user_input.lower() in ("subagents", "subagent", "agents", "agent", "/subagents", "/agents"):
                    subagent_mgr.render_split_view()
                    continue

                if user_input.lower() in ("specialists", "specialist", "/specialists", "/specialist", "fleet", "/fleet"):
                    ui.show_specialists()
                    continue

                if user_input.lower() in ("mcp", "/mcp", "mcp servers", "/mcp servers"):
                    if not mcp_client.MCP_AVAILABLE:
                        ui.console.print("[bold yellow]MCP package not installed.[/bold yellow] Install with: [cyan]pip install mcp[/cyan]")
                    elif not mcp_mgr or not mcp_mgr.get_status():
                        ui.console.print("[dim]No MCP servers connected.[/dim] Configure in [cyan]~/.config/cherie/config.json[/cyan] under [bold]\"mcp_servers\"[/bold]")
                    else:
                        tbl = Table(title="🔌 MCP Servers", border_style="magenta")
                        tbl.add_column("Server", style="bold")
                        tbl.add_column("Status", justify="center")
                        tbl.add_column("Tools", justify="right")
                        tbl.add_column("Tool Names")
                        for srv_name, info in mcp_mgr.get_status().items():
                            st = "[bold green]● Connected[/bold green]" if info["connected"] else "[bold red]● Disconnected[/bold red]"
                            tl = ", ".join(info["tools"][:8]) + (f" ... +{len(info['tools'])-8} more" if len(info["tools"]) > 8 else "")
                            tbl.add_row(srv_name, st, str(info["tool_count"]), tl)
                        ui.console.print(tbl)
                    continue

                if user_input.lower() in ("undo", "/undo", "revert", "/revert"):
                    ok, msg = checkpoint_mgr.undo()
                    style = "bold green" if ok else "yellow"
                    ui.console.print(f"[{style}]{msg}[/{style}]")
                    continue

                if user_input.lower() in ("export", "pr", "/export", "/pr", "summary"):
                    utils.export_pr_summary(memory, os.getcwd(), tracker=tracker, config=config)
                    continue

                if user_input.lower() in ("test", "/test", "tests", "/tests"):
                    runner = utils.detect_test_runner(os.getcwd())
                    if runner:
                        utils.execute_shell_quick(runner, config=config)
                    else:
                        ui.console.print("[yellow]No standard test runner detected in this directory.[/yellow]")
                    continue

                if user_input.lower() in ("account", "/account", "quota", "/quota", "api", "/api"):
                    ui.show_account(config, tracker)
                    continue

                if user_input.lower() in ("memory", "/memory"):
                    ui.show_memory(memory)
                    continue

                if user_input.lower().startswith("remember"):
                    parts = user_input.split(maxsplit=1)
                    if len(parts) > 1:
                        fact_to_save = parts[1].strip()
                        if memory.add_fact(fact_to_save):
                            ui.console.print(f"[bold green][OK] Saved to project memory:[/bold green] \"{fact_to_save}\"")
                        else:
                            ui.console.print("[yellow]Fact already exists in project memory.[/yellow]")
                    else:
                        ui.console.print("[dim yellow]Usage: remember <rule or fact to save for this project>[/dim yellow]")
                    continue

                if user_input.lower() in ("forget", "clear memory", "/forget"):
                    memory.clear()
                    ui.console.print("[dim green][OK] Project memory cleared for this directory.[/dim green]")
                    continue

                if user_input.lower() in ("think", "/think"):
                    config["show_thinking"] = not config.get("show_thinking", True)
                    _config.save_config(config)
                    state = "ON" if config["show_thinking"] else "OFF"
                    ui.console.print(f"[bold green][OK] Thought display: {state}[/bold green]")
                    continue

                if user_input.lower() in ("stream", "/stream"):
                    config["stream"] = not config.get("stream", False)
                    _config.save_config(config)
                    state = "ON" if config["stream"] else "OFF"
                    ui.console.print(f"[bold green][OK] Streaming: {state}[/bold green]")
                    continue

                if user_input.lower().startswith(("undo", "/undo", "revert", "/revert")):
                    parts = user_input.strip().split()
                    n_steps = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
                    for i in range(n_steps):
                        ok, msg = checkpoint_mgr.undo()
                        style = "bold green" if ok else "yellow"
                        ui.console.print(f"[{style}][{i+1}/{n_steps}] {msg}[/{style}]")
                        if not ok:
                            break
                    continue

                if user_input.lower().startswith(("models ", "/models ")):
                    query_arg = user_input.split(maxsplit=1)[1].strip()
                    if query_arg.lower() in ("all", "--all", "-a"):
                        ui.show_models(config["model"], config, show_all=True)
                    else:
                        ui.show_models(config["model"], config, query=query_arg)
                    continue

                if user_input.lower() in ("models", "model", "/models", "/model", "model list"):
                    new_model = ui.interactive_model_picker(config, config["model"])
                    if new_model and new_model != config["model"]:
                        config["model"] = new_model
                        _config.save_config(config)
                        ui.console.print(f"[bold green][OK] Model switched to:[/bold green] {new_model}")
                    else:
                        ui.console.print(f"[dim cyan]Current model:[/dim cyan] {config['model']}")
                    continue

                if user_input.lower().startswith(("model ", "/model ")):
                    target_arg = user_input.split(maxsplit=1)[1].strip()
                    target = api.resolve_model_alias(target_arg, config)
                    config["model"] = target
                    _config.save_config(config)
                    ui.console.print(f"[bold green][OK] Model switched to:[/bold green] {target}")
                    continue

                if user_input.lower() in ("continue", "cont", "proceed", "keep going", "c"):
                    user_input = "Continue from where you left off. Review your findings and tools output so far, proceed with the implementation or diagnosis, and complete the objective."

                # Commit Command Handler (Feature A)
                if user_input.lower() in ("commit", "/commit", "git commit"):
                    utils.handle_commit_command(config)
                    continue

                # Autonomous Agent turn
                history = run_agent_loop(user_input, config, memory, checkpoint_mgr, tracker, history=history, subagent_mgr=subagent_mgr, mcp_mgr=mcp_mgr)
                chat_mgr.save_session(history, os.getcwd(), cfg=config)
                if not config.get("compact_mode", False) and (not ui._HAS_PROMPT_TOOLKIT or not sys.stdin.isatty()):
                    git_status = utils.get_git_status(memory.workspace)
                    ui.console.print(ui.render_status_bar(config, memory, tracker, git_status, history=history))
                ui.console.print()

            except (KeyboardInterrupt, EOFError):
                ui.save_readline()
                ui.console.print()
                ui.show_exit_farewell(config)
                break
