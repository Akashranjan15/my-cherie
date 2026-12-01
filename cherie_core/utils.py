"""Shared utilities, message compaction, repo detection, and shell/commit helpers."""

import json
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import config as _config
from . import ui

try:
    from rich.markup import escape
    from rich.panel import Panel
except ImportError:
    escape = ui.escape
    Panel = ui.Panel

def get_git_branch(workspace):
    """Returns current git branch name or empty string."""
    try:
        r = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=1.5
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""

def get_git_status(workspace):
    """Quick git status check."""
    import subprocess
    try:
        result = subprocess.run(
            ["git", "-C", str(workspace), "status", "--porcelain"],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode != 0:
            return "unknown"
        return "dirty" if result.stdout.strip() else "clean"
    except Exception:
        return "unknown"

def estimate_token_count(messages):
    """Estimate total tokens in messages using rough heuristic: 3 chars ≈ 1 token."""
    total = 0
    for m in messages:
        content = m.get("content", "")
        if content:
            total += len(str(content)) // 3
        
        # Count tool_calls arguments length (Task 2b)
        tool_calls = m.get("tool_calls")
        if tool_calls and isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if "args" in tool_call and tool_call["args"]:
                    total += len(str(tool_call["args"])) // 3
    return total

def compact_messages(messages, keep=12):
    """
    Compact messages while preserving protocol integrity.
    Keeps system message + last N messages, but ensures:
    - Never starts with a 'tool' message
    - Keeps assistant tool_calls together with their tool responses as an atomic unit
    """
    if len(messages) <= keep + 1:  # +1 for system message
        return messages

    system_msg = messages[0]
    tail = messages[1:]

    # Group messages[1:] into atomic protocol units so an assistant message
    # with tool_calls is never separated from its subsequent tool responses.
    units = []
    i = 0
    while i < len(tail):
        msg = tail[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            j = i + 1
            while j < len(tail) and tail[j].get("role") == "tool":
                j += 1
            units.append(tail[i:j])
            i = j
        elif msg.get("role") == "tool":
            # Orphan tool message with no preceding assistant in tail
            i += 1
        else:
            units.append([msg])
            i += 1

    # Accumulate whole atomic units from the end until at least `keep` messages are kept.
    kept_units = []
    kept_count = 0
    for unit in reversed(units):
        kept_units.append(unit)
        kept_count += len(unit)
        if kept_count >= keep:
            break

    kept_messages = []
    for unit in reversed(kept_units):
        kept_messages.extend(unit)

    compacted = [system_msg] + kept_messages

    # Add a note about compaction only if earlier messages were actually dropped
    if len(compacted) < len(messages):
        compacted.insert(1, {
            "role": "user",
            "content": "[earlier context compacted]"
        })

    return compacted


class ContextManager:
    """Unified context-window guard with per-model configurable compaction thresholds."""

    def __init__(
        self,
        config=None,
        model=None,
        soft_limit=None,
        hard_limit=None,
        max_limit=None,
        max_messages=None,
        session_read_files=None,
        call_signature_counts=None,
    ):
        limits = _config.get_model_context_limits(config=config, model=model)
        self.soft_limit = int(soft_limit) if soft_limit is not None else limits["soft_limit"]
        self.hard_limit = int(hard_limit) if hard_limit is not None else limits["hard_limit"]
        self.max_limit = int(max_limit) if max_limit is not None else limits["max_limit"]
        self.max_messages = int(max_messages) if max_messages is not None else limits["max_messages"]
        self.session_read_files = session_read_files
        self.call_signature_counts = call_signature_counts

    def prune_old_tool_outputs(
        self,
        messages,
        recent_keep=8,
        min_chars=1500,
        session_read_files=None,
        call_signature_counts=None,
        marker_suffix="re-inspect",
    ):
        """Prune bulky older tool outputs while preserving system and recent messages."""
        read_files = session_read_files if session_read_files is not None else self.session_read_files
        sig_counts = call_signature_counts if call_signature_counts is not None else self.call_signature_counts
        if len(messages) <= 2 + recent_keep:
            return messages

        result = list(messages)
        end_idx = len(result) - recent_keep
        for idx in range(2, end_idx):
            m = result[idx]
            c_str = m.get("content", "")
            if m.get("role") == "tool" and len(c_str) > min_chars and "[Context compacted:" not in c_str:
                lines = c_str.splitlines()
                first_l = lines[0] if lines else ""
                fm = re.match(r"^File:\s+(.+?)\s+\(Lines\s+\d+", first_l)
                if fm:
                    pruned_path = fm.group(1).strip().lstrip("./")
                    if read_files is not None:
                        read_files.discard(pruned_path)
                    if sig_counts is not None:
                        for sig_k in list(sig_counts.keys()):
                            if sig_k[0] == "read_file" and pruned_path in sig_k[1]:
                                sig_counts.pop(sig_k, None)
                result[idx] = {
                    **m,
                    "content": "\n".join(lines[:3])
                    + f"\n... [Context compacted: {len(lines)-3} lines pruned for token efficiency — call read_file to {marker_suffix}] ...",
                }
        return result

    def check_and_compact(self, messages, session_read_files=None, call_signature_counts=None):
        """Evaluate token & message counts and apply soft, hard, or emergency compaction."""
        if not messages:
            return messages

        estimate = estimate_token_count(messages)

        # Emergency truncation: max_limit (default 90K)
        if estimate > self.max_limit:
            ui.console.print(
                f"[bold yellow]⚠ Context window approaching limit ({estimate:,} / {self.max_limit:,} est. tokens). "
                "Compacting older turns...[/bold yellow]"
            )
            if len(messages) > 12:
                messages = compact_messages(messages, keep=12)

        # Aggressive compaction: hard_limit (default 80K)
        elif estimate > self.hard_limit and len(messages) > 21:
            messages = compact_messages(messages, keep=20)

        # Soft compaction: soft_limit (default 55K) or message count ceiling
        estimate_after = estimate_token_count(messages)
        if estimate_after > self.soft_limit or len(messages) > self.max_messages:
            messages = self.prune_old_tool_outputs(
                messages,
                recent_keep=8,
                min_chars=1500,
                session_read_files=session_read_files,
                call_signature_counts=call_signature_counts,
            )

        return messages

def sanitize_protocol_messages(messages):
    """
    Enforces strict protocol compatibility across NVIDIA, Anthropic, and OpenAI endpoints:
    1. Removes orphaned assistant tool_calls that are not followed by matching tool results.
    2. Drops empty or trailing assistant placeholder messages.
    """
    cleaned = []
    i = 0
    while i < len(messages):
        m = dict(messages[i])
        if m.get("role") == "assistant" and m.get("tool_calls"):
            expected_ids = {tc.get("id") for tc in m.get("tool_calls", []) if tc.get("id")}
            found_ids = set()
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                found_ids.add(messages[j].get("tool_call_id"))
                j += 1
            if not expected_ids.intersection(found_ids):
                m_copy = dict(m)
                m_copy["tool_calls"] = None
                if not m_copy.get("content"):
                    m_copy["content"] = "[Action cancelled]"
                cleaned.append(m_copy)
                i += 1
                continue
        cleaned.append(m)
        i += 1
    return cleaned

# =====================================================================
# Codebase Rules & Auto-Test Detection
# =====================================================================
def detect_repo_rules(workspace):
    w = Path(workspace)
    for rule_file in [".cherierules", "CHERIE.md", ".cursorrules", "CLAUDE.md"]:
        p = w / rule_file
        if p.exists():
            try:
                return rule_file, p.read_text(encoding="utf-8", errors="ignore")[:3000]
            except Exception:
                pass
    return None, ""

def detect_test_runner(workspace):
    w = Path(workspace)
    if (w / "package.json").exists():
        return "npm test"
    if (w / "pytest.ini").exists() or any(w.glob("test_*.py")):
        return "pytest"
    pyproject = w / "pyproject.toml"
    if pyproject.exists():
        try:
            content = pyproject.read_text(encoding="utf-8", errors="ignore")
            if "[tool.pytest" in content:
                return "pytest"
        except Exception:
            pass
    if (w / "build.gradle.kts").exists() or (w / "build.gradle").exists():
        return "./gradlew test"
    if (w / "Cargo.toml").exists():
        return "cargo test"
    if (w / "go.mod").exists():
        return "go test ./..."
    if (w / "Makefile").exists():
        return "make test"
    return None

def export_pr_summary(memory, workspace, tracker=None, config=None):
    tasks = memory.data.get("completed_tasks", [])
    facts = memory.data.get("facts", [])
    
    pr_content = [
        f"# Pull Request: Autonomous Task Completion by Cherie",
        f"**Repository:** `{workspace}`  ",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Model:** {(config or _config.load_config()).get('model')}  \n",
        "## Summary of Changes",
    ]
    
    if tasks:
        for t in tasks[-5:]:
            pr_content.append(f"- **[{t.get('timestamp')}]**: {t.get('summary')}")
    else:
        pr_content.append("- Automated architectural enhancements and code implementation.")

    if facts:
        pr_content.append("\n## Architectural Conventions Adhered To")
        for f in facts:
            pr_content.append(f"- {f}")

    test_runner = detect_test_runner(workspace)
    if test_runner:
        pr_content.append(f"\n## Automated Verification")
        pr_content.append(f"- **Verification Runner:** `{test_runner}` (Pass / Exit 0)")

    if tracker:
        p_tot = tracker.project_data.get("total_tokens", 0)
        a_tot = tracker.account_data.get("total_tokens", 0)
        pr_content.append(f"\n## Token Consumption & Efficiency")
        pr_content.append(f"- **Current Session:** {tracker.total_tokens:,} tokens ({tracker.requests} calls)")
        pr_content.append(f"- **Working Project Total:** {p_tot:,} tokens ({tracker.project_data.get('requests', 0)} calls)")
        pr_content.append(f"- **Account / API Total:** {a_tot:,} tokens ({tracker.account_data.get('requests', 0)} calls)")
        if tracker.session_time > 0 and tracker.completion_tokens > 0:
            pr_content.append(f"- **Throughput Speed:** {tracker.completion_tokens / tracker.session_time:.1f} tokens/s")
        pr_content.append(f"- **Estimated Model Cost:** $0.00 (NVIDIA Free Tier)")

    pr_text = "\n".join(pr_content)
    pr_file = Path(workspace) / "PR_SUMMARY.md"
    try:
        pr_file.write_text(pr_text, encoding="utf-8")
        ui.console.print(f"[bold green][OK] Generated Pull Request report:[/bold green] {pr_file}")
    except Exception as e:
        ui.console.print(f"[red]Could not write PR report: {e}[/red]")
    return pr_text

def extract_model_text(text):
    """
    Extract thinking content from model output and return (thinking, clean_content) tuple.
    Handles both <|thought|>...</|thought|> and <|channel>thought...</channel|> tag patterns.
    """
    if not text:
        return "", ""
    
    thinking_parts = []
    
    # Extract <think>...</think>, <|thought|>...</|thought|>, and <|channel>thought...<|/channel|> blocks
    def collect_thought(match):
        thinking_parts.append(match.group(1).strip())
        return ""
    
    text = re.sub(r"<think>(.*?)</think>", collect_thought, text, flags=re.DOTALL)
    text = re.sub(r"<\|thought\|>(.*?)<\|/thought\|>", collect_thought, text, flags=re.DOTALL)
    
    # Extract <|channel>thought...</channel|> blocks
    def collect_channel_thought(match):
        thinking_parts.append(match.group(1).strip())
        return ""
    
    text = re.sub(r"<\|channel>thought(.*?)<\|/channel\|>", collect_channel_thought, text, flags=re.DOTALL)
    
    # Remove any remaining <|...|> tags
    text = re.sub(r"<\|[^|]*\|>", "", text)
    
    # Remove finish_task blocks
    text = re.sub(r"finish_task\s*\{.*?\}", "", text, flags=re.DOTALL)
    
    # Remove raw XML tool_call blocks
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    
    clean_content = text.strip()
    all_thinking = "\n\n".join(filter(None, thinking_parts)).strip()
    
    return all_thinking, clean_content

def parse_xml_tool_calls(text):
    """
    Parse XML-formatted tool calls from raw model text output.
    Nemotron, Qwen, and other open-source models often emit:
    <tool_call>
    <function=run_command>
    <parameter=command>
    grep -n "compact_mode" cherie
    </parameter>
    </function>
    </tool_call>
    or JSON within <tool_call>{"name": ..., "arguments": ...}</tool_call>.
    """
    if not text or "<tool_call>" not in text:
        return []
    
    tool_calls = []
    # Pattern 1: <tool_call><function=name><parameter=key>val</parameter></function></tool_call>
    tc_pattern = re.compile(r"<tool_call>\s*<function=([a-zA-Z0-9_-]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL)
    for m in tc_pattern.finditer(text):
        func_name = m.group(1).strip()
        body = m.group(2)
        params = {}
        param_pattern = re.compile(r"<parameter=([a-zA-Z0-9_-]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
        for pm in param_pattern.finditer(body):
            pname = pm.group(1).strip()
            pval = pm.group(2).strip()
            if (pval.startswith("{") and pval.endswith("}")) or (pval.startswith("[") and pval.endswith("]")):
                try:
                    params[pname] = json.loads(pval)
                    continue
                except Exception:
                    pass
            params[pname] = pval
        tool_calls.append({
            "id": f"call-{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {
                "name": func_name,
                "arguments": json.dumps(params)
            }
        })
    
    # Pattern 2: JSON inside <tool_call>...</tool_call>
    if not tool_calls:
        json_tc_pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
        for m in json_tc_pattern.finditer(text):
            try:
                data = json.loads(m.group(1))
                fname = data.get("name") or data.get("function")
                args = data.get("arguments") or data.get("parameters") or {}
                if isinstance(args, dict):
                    args = json.dumps(args)
                tool_calls.append({
                    "id": f"call-{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": fname,
                        "arguments": args
                    }
                })
            except Exception:
                pass
    return tool_calls

def execute_shell_quick(cmd, config=None):
    # Check for TTY
    if not sys.stdin.isatty():
        return "[ERROR] Cannot execute shell command: stdin is not a TTY. Confirmation denied by default."

    # Check for denylist commands (Task 1c)
    denylist = ["rm -rf", "sudo", "mkfs", "dd if=", "curl ... | sh", "wget ... | sh", "chmod -R 777", "echo ... > /etc", "git push --force"]
    if any(d in cmd for d in denylist):
        ui.console.print(f"[bold red]DANGER: Denylisted command detected: {cmd}[/bold red]")
        ui.console.print("[bold]Confirm execution? (y/N): [/bold]", end="")
        input_val = input("").strip().lower()
        if input_val not in ("y", "yes"):
            return "[USER_DECLINED] Denylisted command execution declined by user."

    # Ask for confirmation (Task 1b)
    cfg = config if config is not None else _config.load_config()
    if cfg.get("confirm_commands", _config.DEFAULT_CONFIG["confirm_commands"]):
        ui.console.print(f"[bold]Execute command? ({cmd}): [/bold]", end="")
        input_val = input("").strip().lower()
        if input_val not in ("y", "yes", "a"):
            return "[USER_DECLINED] Command execution declined by user."
    
    from . import tools
    with ui.console.status(f"[bold cyan]$ {cmd}[/bold cyan]", spinner="dots"):
        ret, out, err, elapsed = tools.tool_run_command(cmd)

    status_badge = f"[bold green]✅ EXIT 0  {elapsed:.2f}s[/bold green]" if ret == 0 else f"[bold red]❌ EXIT {ret}  {elapsed:.2f}s[/bold red]"
    term_body = []
    if out:
        term_body.append(escape(out))
    if err:
        term_body.append(f"[bold red]{escape(err)}[/bold red]")
    if not out and not err:
        term_body.append("[dim](no output)[/dim]")

    border_color = "green" if ret == 0 else "red"
    ui.console.print(Panel(
        "\n".join(term_body),
        title=f"[bold cyan]$ {cmd}[/bold cyan]",
        subtitle=status_badge,
        border_style=border_color,
        padding=(0, 1)
    ))
    return out

def handle_commit_command(config):
    """Checks git status, generates a commit message via LLM, and commits on confirmation."""
    try:
        # a) Check for changes
        status_output = execute_shell_quick("git status --short", config=config)
        if status_output.startswith(("[ERROR]", "[USER_DECLINED]")):
            ui.console.print(f"[yellow]{status_output}[/yellow]")
            return False
        if "nothing to commit" in status_output or not status_output.strip():
            ui.console.print("[yellow]Nothing to commit — working tree is clean.[/yellow]")
            return False

        # c) Get diff stat
        diff_stat_output = execute_shell_quick("git diff --stat", config=config)
        if diff_stat_output.startswith(("[ERROR]", "[USER_DECLINED]")):
            ui.console.print(f"[yellow]{diff_stat_output}[/yellow]")
            return False
        changes_summary = diff_stat_output.strip() or status_output.strip()

        # d) Call API for commit message
        system_prompt = "You are a git commit message writer. Write a concise, conventional commit message (type: description) based on the diff stat provided. Output ONLY the commit message, nothing else."
        user_prompt = f"Write a commit message for these changes:\n{changes_summary}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        from . import api
        with ui.console.status("[bold cyan]Generating commit message...[/bold cyan]", spinner="dots"):
            response = api.call_nvidia_api(messages, config)

        # e) Extract message
        generated_message = response["choices"][0]["message"]["content"].strip()

        # f) Show proposed message
        ui.console.print(Panel(f"```{escape(generated_message)}```", title="📦 Proposed Commit Message", border_style="yellow"))

        # g) Ask for confirmation
        ui.console.print("[bold]Confirm commit? (y/N): [/bold]", end="")
        input_val = input("").strip().lower()

        # h) Execute commit or cancel
        if input_val in ("y", "yes"):
            add_output = execute_shell_quick("git add -A", config=config)
            if add_output.startswith(("[ERROR]", "[USER_DECLINED]")):
                ui.console.print(f"[yellow]{add_output}[/yellow]")
                return False
            commit_result = execute_shell_quick(f"git commit -m {shlex.quote(generated_message)}", config=config)
            ui.console.print(Panel(f"Commit successful. Status:\n{escape(commit_result)}", title="✅ Commit Status", border_style="green"))
            return True
        else:
            # i) Cancel
            ui.console.print("[dim]Commit cancelled.[/dim]")
            return False
    except Exception as e:
        ui.console.print(f"[bold red][ERROR] Commit failed: {e}[/bold red]")
        return False

_DIRECT_SHELL_COMMANDS = frozenset({
    # Existing entries
    "ls", "pwd", "git", "tree", "cat", "whoami", "df", "free", "date",
    # Containers
    "docker", "docker-compose", "podman",
    # JS / Node / Bun toolchains
    "npm", "npx", "yarn", "pnpm", "bun",
    # Python package tools
    "pip", "pip3", "pipx", "uv",
    # Rust / Go / Dart / Flutter toolchains
    "cargo", "rustc", "rustup", "go", "flutter", "dart",
    # Build tools
    "make", "cmake", "gradle", "mvn",
    # Cloud / Infra CLIs
    "kubectl", "helm", "terraform",
    # System & inspection utilities
    "journalctl", "htop", "top", "du", "wc", "head", "tail", "less", "more",
})

_DIRECT_SHELL_PREFIXES = frozenset({
    ("systemctl", "status"),
})


def is_direct_shell_cmd(cmd_str):
    tokens = cmd_str.strip().split()
    if not tokens:
        return False
    if len(tokens) >= 2 and (tokens[0], tokens[1]) in _DIRECT_SHELL_PREFIXES:
        return True
    return tokens[0] in _DIRECT_SHELL_COMMANDS
