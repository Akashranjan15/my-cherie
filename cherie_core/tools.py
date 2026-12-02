"""Tool schemas and implementations for Cherie."""

import base64
import builtins
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

try:
    from PIL import Image, ImageGrab
except ImportError:
    Image = None

from . import config as _config, safety, ui

try:
    from rich.markup import escape
except ImportError:
    escape = ui.escape

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and directories in the given path (defaults to current directory).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to list (default: '.')"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of the file to read"},
                    "start_line": {"type": "integer", "description": "1-based line number to start reading from"},
                    "max_lines": {"type": "integer", "description": "Maximum number of lines to return"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or completely overwrite an existing file with the provided content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of the file to write"},
                    "content": {"type": "string", "description": "Full text content to write into the file"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Perform an exact search-and-replace edit on an existing file. By default (replace_all=false) only the first occurrence of target is replaced; set replace_all=true to replace every occurrence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of the file to edit"},
                    "target": {"type": "string", "description": "Exact text sequence to be replaced"},
                    "replacement": {"type": "string", "description": "Replacement text sequence"},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences of target (default: false — replaces only the first occurrence)"}
                },
                "required": ["path", "target", "replacement"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for plain text (default) or a case-insensitive regex pattern (set regex=true) across codebase files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text query or regex pattern to search for"},
                    "directory": {"type": "string", "description": "Directory to search in (default '.')"},
                    "regex": {"type": "boolean", "description": "Treat query as a regex pattern when true; plain substring match when false (default: false)"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": "Quickly locate files or directories across the project by keyword, substring, or pattern (e.g. 'amazon', 'amzn', 'auth', 'config', 'service'). Use this first when looking for a module, file, or component.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Keyword or substring to match against file and folder names"},
                    "directory": {"type": "string", "description": "Base directory to start search (default: '.')"}
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a bash shell command in the project directory (e.g. tests, builds, package managers, git). Note: on Linux, use 'python3' rather than 'python'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The exact shell command line string to run"},
                    "timeout": {"type": "integer", "description": "Optional timeout in seconds (default: 180, max: 600)"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Save an important architectural rule, preference, tech stack detail, or convention into the project's private local memory (.cherie/memory.json).",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "The rule or fact to remember for this project"}
                },
                "required": ["fact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "learn_lesson",
            "description": "Record a self-improvement lesson from a past mistake or error into the Self-Improvement Memory (SIM). Use this after fixing a bug, correcting a wrong assumption, or learning from a failed approach. This ensures the agent never repeats the same mistake.",
            "parameters": {
                "type": "object",
                "properties": {
                    "trigger": {"type": "string", "description": "What task, error, or context triggered this lesson (e.g. 'debugging null pointer in user auth', 'running pytest on new feature')"},
                    "mistake_or_issue": {"type": "string", "description": "What went wrong or was falsely assumed (e.g. 'assumed config file existed without checking', 'forgot to await async function')"},
                    "correction_rule": {"type": "string", "description": "The permanent ground-truth rule to follow going forward (e.g. 'always check file existence before reading', 'always await async calls')"}
                },
                "required": ["trigger", "mistake_or_issue", "correction_rule"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "consult_specialist",
            "description": "Consult or delegate a specialized sub-task to the top domain expert model in the NVIDIA fleet (e.g. 'bug_hunter' for finding deep bugs and edge-case vulnerabilities, 'reasoning_engine' for algorithmic proofs, 'system_architect' for high-level design, 'coding_flagship' for flagship code generation). The specialist conducts deep analysis and returns an expert report.",
            "parameters": {
                "type": "object",
                "properties": {
                    "specialist_role": {
                        "type": "string",
                        "enum": ["bug_hunter", "reasoning_engine", "coding_flagship", "fast_executor", "system_architect"],
                        "description": "Specialist capability needed ('bug_hunter', 'reasoning_engine', 'coding_flagship', 'fast_executor', 'system_architect')"
                    },
                    "task": {
                        "type": "string",
                        "description": "Specific task instructions and prompt for the specialist model"
                    },
                    "context_code": {
                        "type": "string",
                        "description": "Relevant code snippets, files, or technical context to analyze"
                    }
                },
                "required": ["specialist_role", "task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image",
            "description": "Inspect and visually analyze a local image or screenshot file (e.g. error popups, UI diagrams, wireframes, charts, logs, screenshots). Returns detailed visual scene analysis and extracted text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the local image file (PNG, JPG, JPEG, WEBP, BMP)"},
                    "prompt": {"type": "string", "description": "Specific query or instruction for what to look for or extract from the image"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_video",
            "description": "Deeply inspect and analyze a local video file (MP4, MKV, MOV, WEBM, etc.). Decodes container streams, codecs, resolutions, HDR/SDR color spaces, and audio layouts via ffprobe, and extracts keyframes across the video for visual scene analysis via Vision AI.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the video file to analyze"},
                    "query": {"type": "string", "description": "What to look for or inspect across the video scenes"},
                    "sample_frames": {"type": "integer", "description": "Number of keyframes to visually inspect across the video duration (default: 3, max: 8)"}
                },
                "required": ["path"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live web for up-to-date documentation, current pricing/free-tier limits, active repository URLs, and current CLI syntax. Always use this before writing setup plans, external URLs, or time-sensitive recommendations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise 3-6 word search query (avoid long sentences; e.g., 'Cloudflare WARP split tunnel linux')"},
                    "max_results": {"type": "integer", "description": "Maximum results to return (default: 6, max: 10)"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch and read the text content of a URL — documentation pages, raw GitHub files, GitHub Releases APIs (returns compact asset download URLs), REST API responses, or any public web resource. Supports paging via offset and max_chars (up to 16000).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to fetch (must start with http:// or https://)"},
                    "timeout": {"type": "integer", "description": "Request timeout in seconds (default: 15)"},
                    "offset": {"type": "integer", "description": "Character offset for paging long responses (default: 0)"},
                    "max_chars": {"type": "integer", "description": "Max characters to return per page (default: 8000, max: 16000)"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file from the workspace. A checkpoint is saved first so the deletion can be undone. Only empty directories can be deleted (use run_command with rm -rf for non-empty dirs, with confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to delete"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "move_file",
            "description": "Move or rename a file or directory within the workspace. Parent directories of the destination are created automatically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Current relative path of the file or directory"},
                    "destination": {"type": "string", "description": "New relative path (name or location) for the file or directory"}
                },
                "required": ["source", "destination"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "git_log",
            "description": "Show recent git commit history for the project or a specific file. Use this to understand what changed recently, find the commit that introduced a bug, or get context before making changes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository root or subdirectory path (default: '.')"},
                    "max_entries": {"type": "integer", "description": "Number of recent commits to show (default: 10)"},
                    "file_path": {"type": "string", "description": "Optional: filter log to commits that touched this specific file"}
                }
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "http_request",
            "description": "Make an HTTP GET, POST, PUT, or DELETE request to any URL or REST API endpoint. Use this to test API endpoints, call webhooks, verify server responses, or interact with local dev servers (e.g. localhost:3000).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL including protocol (http:// or https://)"},
                    "method": {"type": "string", "description": "HTTP method: GET, POST, PUT, DELETE, PATCH (default: GET)"},
                    "headers": {"type": "object", "description": "Optional HTTP headers as a JSON object (e.g. {\"Authorization\": \"Bearer token\"})"},
                    "body": {"type": "object", "description": "Optional request body (will be JSON-encoded)"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default: 15)"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Apply a unified diff patch to a file. Use this for multi-hunk edits that are more reliable than multiple edit_file calls. The patch must be a valid unified diff format string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to patch"},
                    "patch_text": {"type": "string", "description": "Unified diff patch content (output of git diff or diff -u)"}
                },
                "required": ["path", "patch_text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_processes",
            "description": "List running system processes. Can filter by port number (e.g. 'what is on port 3000?') or by process name. Without filters, shows top 20 processes by CPU usage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "port": {"type": "integer", "description": "Filter to show only the process listening on this port number"},
                    "name_filter": {"type": "string", "description": "Filter by process name substring (e.g. 'node', 'python', 'postgres')"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_env_file",
            "description": "Read and display a .env or environment configuration file. Secret values (API keys, passwords, tokens) are automatically masked for safety. Use this to understand the app's environment configuration without exposing credentials.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the .env file (default: '.env'). Also tries .env.local, .env.development, .env.example automatically."}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "Ask the user 1-4 concise clarifying questions mid-task when critical user-only constraints (e.g. OS/device, region/ISP, card/payment availability, deployment target) are missing, and wait for their answers so you can continue the same task. NEVER use this for facts you can verify with tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 1-4 short, specific clarifying questions"
                    },
                    "question": {"type": "string", "description": "Single clarifying question (alternative to questions list)"},
                    "default_if_non_interactive": {"type": "string", "description": "Optional fallback assumption summary if stdin is non-interactive"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Signal that the task is completely finished, verified, and provide a final summary report.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Detailed explanation of what was done, files changed, and verification results"}
                },
                "required": ["summary"]
            }
        }
    }
]

def tool_list_directory(path="."):
    resolved = safety.resolve_in_workspace(path)
    if resolved.startswith("[ERROR]"):
        return resolved
    p = Path(resolved)
    if not p.exists():
        return f"Error: Path '{path}' does not exist."
    if not p.is_dir():
        return f"Error: '{path}' is a file, not a directory."
    entries = []
    ignore = {".git", ".cherie", "node_modules", "__pycache__", ".next", "dist", "build", ".venv", ".gradle"}
    try:
        for item in sorted(p.iterdir()):
            if item.name in ignore:
                continue
            if item.is_dir():
                entries.append(f"[DIR]  {item.name}/")
            else:
                size = item.stat().st_size
                entries.append(f"[FILE] {item.name} ({size} B)")
        return "\n".join(entries) if entries else "(empty directory)"
    except Exception as e:
        return f"Error listing directory: {e}"

def _budget_char_limit(remaining_budget_chars, hard_cap=50000):
    """Compute character output cap from remaining context budget (30% of remaining chars)."""
    if remaining_budget_chars is None:
        return None
    budget_cap = max(0, int(remaining_budget_chars * 0.3))
    if hard_cap is not None:
        return min(budget_cap, hard_cap)
    return budget_cap


def _truncate_text_to_cap(text, cap, label="output"):
    """Truncate text cleanly to fit within character budget cap."""
    if cap is None or len(text) <= cap:
        return text
    marker = f"\n... [truncated {label} to {cap} chars due to remaining context budget]"
    if cap > len(marker):
        return text[:cap - len(marker)] + marker
    return text[:cap] + f"\n... [truncated, {len(text) - cap} chars omitted]"


def tool_read_file(path, start_line=1, max_lines=200, remaining_budget_chars=None):
    resolved = safety.resolve_in_workspace(path)
    if resolved.startswith("[ERROR]"):
        return resolved
    p = Path(resolved)
    if not p.exists():
        return f"Error: File '{path}' does not exist."
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        total = len(lines)
        start_idx = max(0, (start_line or 1) - 1)
        end_idx = min(total, start_idx + (max_lines or 200))
        output = [f"File: {path} (Lines {start_idx+1}-{end_idx} of {total})"]
        for idx in range(start_idx, end_idx):
            output.append(f"{idx+1:4d} | {lines[idx].rstrip()}")
        full_text = "\n".join(output)
        char_limit = _budget_char_limit(remaining_budget_chars, hard_cap=None)
        if char_limit is not None and len(full_text) > char_limit:
            header = output[0]
            kept = [header]
            used_len = len(header)
            shown_count = 0
            for line_str in output[1:]:
                addition = 1 + len(line_str)
                if used_len + addition > char_limit:
                    break
                kept.append(line_str)
                used_len += addition
                shown_count += 1
            remaining = max(1, total - (start_idx + shown_count))
            return "\n".join(kept) + f"\n... [truncated, {remaining} more lines. Use offset to read more.]"
        return full_text
    except Exception as e:
        return f"Error reading file '{path}': {e}"

def tool_write_file(path, content, checkpoint_mgr=None):
    resolved = safety.resolve_in_workspace(path)
    if resolved.startswith("[ERROR]"):
        return resolved
    p = Path(resolved)
    old_content = ""
    if p.exists():
        try:
            old_content = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if checkpoint_mgr:
        checkpoint_mgr.save_snapshot(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        ui.render_diff(old_content, content, path)
        return f"Wrote {len(content)} characters to '{path}'."
    except Exception as e:
        return f"Error writing file '{path}': {e}"

def tool_edit_file(path, target, replacement, checkpoint_mgr=None, replace_all=False):
    resolved = safety.resolve_in_workspace(path)
    if resolved.startswith("[ERROR]"):
        return resolved
    p = Path(resolved)
    if not p.exists():
        return f"Error: File '{path}' does not exist."
    if checkpoint_mgr:
        checkpoint_mgr.save_snapshot(path)
    try:
        with open(p, "r", encoding="utf-8") as f:
            content = f.read()
        if not target or target not in content:
            return f"Error: Target text not found in '{path}'."
        count = content.count(target)
        if replace_all:
            new_content = content.replace(target, replacement)
            with open(p, "w", encoding="utf-8") as f:
                f.write(new_content)
            ui.render_diff(content, new_content, path)
            noun = "occurrence" if count == 1 else "occurrences"
            return f"Replaced {count} {noun} of target text in '{path}'."
        new_content = content.replace(target, replacement, 1)
        with open(p, "w", encoding="utf-8") as f:
            f.write(new_content)
        ui.render_diff(content, new_content, path)
        msg = f"Replaced 1 occurrence of target text in '{path}'."
        if count > 1:
            msg += (
                f"\n⚠ Target string found {count} times; only the first occurrence was replaced. "
                "Use replace_all=true to replace all."
            )
        return msg
    except Exception as e:
        return f"Error editing file '{path}': {e}"

def tool_search_files(query, directory=".", regex=False):
    resolved = safety.resolve_in_workspace(directory)
    if resolved.startswith("[ERROR]"):
        return resolved
    compiled = None
    if regex:
        try:
            compiled = re.compile(query, re.IGNORECASE)
        except re.error as e:
            return f"[ERROR] Invalid regex pattern '{query}': {e}"
    results = []
    p = Path(resolved)
    ignore = {".git", ".cherie", "node_modules", "__pycache__", ".next", "dist", "build", ".venv", ".gradle"}
    max_matches = 50
    try:
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in ignore]
            for file in files:
                fpath = os.path.join(root, file)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        for lineno, line in enumerate(f, 1):
                            matched = bool(compiled.search(line)) if regex else (query.lower() in line.lower())
                            if matched:
                                results.append(f"{fpath}:{lineno}: {line.strip()[:120]}")
                                if len(results) >= max_matches:
                                    results.append(f"... [truncated at {max_matches} matches; narrow query or directory]")
                                    return "\n".join(results)
                except Exception:
                    pass
        return "\n".join(results) if results else f"No matches found for '{query}'."
    except Exception as e:
        return f"Search error: {e}"

def tool_find_files(pattern, directory="."):
    resolved = safety.resolve_in_workspace(directory)
    if resolved.startswith("[ERROR]"):
        return resolved
    p = Path(resolved)
    if not p.exists():
        return f"Error: Directory '{directory}' does not exist."
    results = []
    pat = pattern.lower()
    ignore = {".git", ".cherie", "node_modules", "__pycache__", ".next", "dist", "build", ".venv", ".gradle", ".pytest_cache"}
    try:
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in ignore]
            for d in dirs:
                if pat in d.lower():
                    rel = os.path.relpath(os.path.join(root, d), p)
                    results.append(f"[DIR]  {rel}/")
            for f in files:
                if pat in f.lower():
                    rel = os.path.relpath(os.path.join(root, f), p)
                    results.append(f"[FILE] {rel}")
            if len(results) >= 35:
                break
        return "\n".join(results) if results else f"No files or directories matching '{pattern}' found in '{directory}'."
    except Exception as e:
        return f"Find error: {e}"

def _apply_command_budget_cap(out, err, remaining_budget_chars):
    """Cap combined command stdout/stderr against remaining context budget."""
    cap = _budget_char_limit(remaining_budget_chars, hard_cap=50000)
    if cap is not None and (len(out) + len(err)) > cap:
        if err and out:
            err_budget = min(len(err), max(cap // 3, cap - len(out)))
            out_budget = max(0, cap - err_budget)
            out = _truncate_text_to_cap(out, out_budget, label="stdout")
            err = _truncate_text_to_cap(err, err_budget, label="stderr")
        elif out:
            out = _truncate_text_to_cap(out, cap, label="stdout")
        else:
            err = _truncate_text_to_cap(err, cap, label="stderr")
    return out, err


def _decode_subprocess_output(val):
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


DANGEROUS_COMMAND_PREFIXES = (
    "rm -rf /",
    "mkfs",
    "dd if=",
    ":(){ :|:& };:",
    "chmod -R 777 /",
    "shutdown",
    "reboot",
    "init 0",
    "kill -9 1",
)

MAX_SESSION_COMMANDS = 50
_SESSION_COMMAND_COUNT = 0
_SESSION_UNLIMITED_APPROVED = False
_SESSION_COMMAND_LOCK = threading.Lock()


def reset_session_command_count():
    """Reset the per-session executed command counter."""
    global _SESSION_COMMAND_COUNT, _SESSION_UNLIMITED_APPROVED
    with _SESSION_COMMAND_LOCK:
        _SESSION_COMMAND_COUNT = 0
        _SESSION_UNLIMITED_APPROVED = False


def get_session_command_count():
    """Return the number of commands executed in the current session."""
    with _SESSION_COMMAND_LOCK:
        return _SESSION_COMMAND_COUNT


def _match_dangerous_command(command):
    cmd_stripped = (command or "").lstrip()
    for prefix in DANGEROUS_COMMAND_PREFIXES:
        if cmd_stripped.startswith(prefix):
            return prefix
    return None


def _append_command_log(command, exit_code, blocked_reason=None):
    """Append a command audit entry to <workspace>/.cherie/command_log.jsonl."""
    try:
        log_dir = Path(_config.WORKSPACE_ROOT).resolve() / ".cherie"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "command_log.jsonl"
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": command,
            "exit_code": exit_code,
        }
        if blocked_reason:
            entry["blocked_reason"] = blocked_reason
        with _SESSION_COMMAND_LOCK:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


@contextlib.contextmanager
def _paused_live_status():
    """Temporarily stop any active Rich Live/Status spinner so interactive prompts stay visible."""
    live = getattr(ui.console, "_live", None)
    was_started = bool(live and getattr(live, "is_started", False))
    if was_started:
        try:
            live.stop()
        except Exception:
            was_started = False
    try:
        yield
    finally:
        if was_started:
            try:
                live.start()
            except Exception:
                pass


def tool_run_command(command, timeout=None, config=None, remaining_budget_chars=None):
    global _SESSION_COMMAND_COUNT, _SESSION_UNLIMITED_APPROVED

    matched_prefix = _match_dangerous_command(command)
    if matched_prefix is not None:
        err_msg = (
            f"[BLOCKED] Dangerous command refused: command starts with blocklisted prefix "
            f"'{matched_prefix}'."
        )
        _append_command_log(command, -1, blocked_reason=err_msg)
        return -1, "", err_msg, 0.0

    cfg_unlimited = (
        bool(config.get("unlimited_commands", _config.DEFAULT_CONFIG.get("unlimited_commands", False)))
        if isinstance(config, dict)
        else bool(_config.DEFAULT_CONFIG.get("unlimited_commands", False))
    )

    with _SESSION_COMMAND_LOCK:
        current_count = _SESSION_COMMAND_COUNT
        unlimited = cfg_unlimited or _SESSION_UNLIMITED_APPROVED

    if not unlimited and current_count >= MAX_SESSION_COMMANDS:
        is_interactive = bool(getattr(sys.stdin, "isatty", lambda: False)()) or (
            getattr(builtins.input, "__module__", "builtins") != "builtins"
        )
        if not is_interactive:
            deny_msg = (
                f"[RATE LIMIT] Per-session command limit ({MAX_SESSION_COMMANDS}) reached "
                "(set config['unlimited_commands'] = true to bypass)."
            )
            _append_command_log(command, -1, blocked_reason=deny_msg)
            return -1, "", deny_msg, 0.0
        with _paused_live_status():
            ui.console.print(
                f"[bold yellow]⚠ Session command limit reached ({current_count} commands). "
                f"Execute '{escape(str(command))}'? (y/N/a=always): [/bold yellow]",
                end="",
            )
            try:
                (getattr(ui.console, "file", None) or sys.stdout).flush()
            except Exception:
                pass
            try:
                ans = input("").strip().lower()
            except (EOFError, KeyboardInterrupt, OSError):
                ans = "n"
        if ans in ("a", "all", "always"):
            with _SESSION_COMMAND_LOCK:
                _SESSION_UNLIMITED_APPROVED = True
        elif ans not in ("y", "yes"):
            deny_msg = (
                f"[USER_DECLINED] Command execution declined after {MAX_SESSION_COMMANDS}-command session threshold."
            )
            _append_command_log(command, -1, blocked_reason=deny_msg)
            return -1, "", deny_msg, 0.0

    with _SESSION_COMMAND_LOCK:
        _SESSION_COMMAND_COUNT += 1

    config_timeout = (
        config.get("default_command_timeout", _config.DEFAULT_CONFIG["default_command_timeout"])
        if isinstance(config, dict)
        else _config.DEFAULT_CONFIG.get("default_command_timeout", 180)
    )
    raw_timeout = timeout if timeout else config_timeout
    try:
        effective_timeout = min(max(0.05, float(raw_timeout or 180)), 600.0)
    except (TypeError, ValueError):
        effective_timeout = 180.0

    try:
        t0 = time.time()
        res = subprocess.run(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=effective_timeout
        )
        elapsed = time.time() - t0
        out = res.stdout.strip()
        err = res.stderr.strip()
        ret = res.returncode
        out, err = _apply_command_budget_cap(out, err, remaining_budget_chars)
        _append_command_log(command, ret)
        return ret, out, err, elapsed
    except subprocess.TimeoutExpired as e:
        out = _decode_subprocess_output(getattr(e, "stdout", None)).strip()
        err = _decode_subprocess_output(getattr(e, "stderr", None)).strip()
        out, err = _apply_command_budget_cap(out, err, remaining_budget_chars)
        timeout_label = int(effective_timeout) if effective_timeout.is_integer() else effective_timeout
        timeout_msg = f"⏱ Command timed out after {timeout_label}s. Partial output above."
        err = f"{err}\n{timeout_msg}" if err else timeout_msg
        _append_command_log(command, -1, blocked_reason=f"timeout ({timeout_label}s)")
        return -1, out, err, float(effective_timeout)
    except Exception as e:
        _append_command_log(command, -1, blocked_reason=str(e))
        return -1, "", f"Execution error: {e}", 0.0

def _parse_web_search_urls(tool_output):
    """Extracts verified URLs returned in tool_web_search output."""
    return re.findall(r"(?m)^\s*URL:\s*(https?://\S+)", str(tool_output or ""))


_SEARCH_STOPWORDS = {
    "i", "me", "my", "own", "we", "our", "you", "your", "a", "an", "the", "is", "are", "was",
    "were", "be", "to", "of", "in", "on", "for", "with", "and", "or", "so", "that", "this",
    "need", "want", "please", "how", "what", "which", "can", "could", "would", "should",
    "using", "about", "really", "actually", "basically", "currently", "best", "good",
    "create", "make", "plan", "guide", "options", "option", "comparison", "compare",
    "purpose", "details", "help", "2024", "2025",
}


def _trim_search_query(query, max_words=5):
    """Compresses verbose prose search queries into 4-5 focused keywords."""
    tokens = re.findall(r"[A-Za-z0-9._+-]+", query or "")
    kept = []
    seen = set()
    for tok in tokens:
        low = tok.lower()
        if low in _SEARCH_STOPWORDS or low in seen:
            continue
        seen.add(low)
        kept.append(tok)
        if len(kept) >= max_words:
            break
    if not kept:
        kept = tokens[:max_words]
    return " ".join(kept)


def tool_ask_user(questions=None, question=None, default_if_non_interactive=None, config=None):
    """Presents 1-4 concise clarifying questions to the user mid-task and returns their answers."""
    q_list = []
    if isinstance(questions, list):
        for q in questions:
            qs = str(q or "").strip()
            if qs:
                q_list.append(qs)
    elif isinstance(questions, str) and questions.strip():
        q_list.append(questions.strip())
    if not q_list and question and str(question).strip():
        q_list.append(str(question).strip())
    q_list = q_list[:4]
    if not q_list:
        return "[ask_user ERROR] Provide at least 1 clarifying question."

    if not sys.stdin.isatty():
        note = f" Suggested assumption: {default_if_non_interactive}" if default_if_non_interactive else ""
        return f"[ask_user NON-INTERACTIVE] Proceed with explicit safe defaults and state assumptions clearly.{note}"

    theme = ui.get_theme(config)
    with _paused_live_status():
        ui.console.print(f"\n[bold {theme['accent']}]? Clarifying Question{'s' if len(q_list) > 1 else ''}[/] [dim](press Enter to skip/use default)[/dim]")
        answers = []
        for idx, q_txt in enumerate(q_list, start=1):
            ui.console.print(f"  [bold {theme['primary']}]{idx}.[/] {escape(q_txt)}")
            try:
                ans = input(f"     Answer {idx}: ").strip()
            except EOFError:
                ans = ""
            answers.append((q_txt, ans or "(skipped / use safe default)"))

    out_lines = ["User Answers:"]
    for idx, (q_txt, ans) in enumerate(answers, start=1):
        out_lines.append(f"{idx}. {q_txt} -> {ans}")
    return "\n".join(out_lines)


def tool_web_search(query, max_results=6, timeout=12, remaining_budget_chars=None):
    """
    Search the live web cleanly with zero paid keys required:
      1. Optional Tavily API if TAVILY_API_KEY is configured
      2. Zero-key general web search via `ddgs` (`from ddgs import DDGS`)
      3. Fallback public APIs: GitHub Repositories, StackExchange, Wikipedia
    """
    import gzip
    import urllib.error
    import urllib.parse
    import urllib.request

    q = (query or "").strip()
    if not q:
        return "[web_search ERROR] Empty search query."
    limit = max(1, min(int(max_results or 6), 10))
    results = []

    def _fetch_json(u, method="GET", body_dict=None, extra_headers=None):
        hdrs = {"User-Agent": "Cherie-Agent/2.1", "Accept": "application/json"}
        if extra_headers:
            hdrs.update(extra_headers)
        data = json.dumps(body_dict).encode("utf-8") if body_dict is not None else None
        if data is not None:
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(u, data=data, headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=min(timeout, 8)) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8", errors="replace"))

    # 1. Optional Tavily Search API if user configured TAVILY_API_KEY
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            data = _fetch_json(
                "https://api.tavily.com/search",
                method="POST",
                body_dict={"api_key": tavily_key, "query": q, "max_results": limit},
            )
            for item in (data.get("results") or [])[:limit]:
                if item.get("url"):
                    results.append((item.get("title") or item["url"], item["url"], (item.get("content") or "")[:240]))
        except Exception:
            pass

    # 2. Zero-key general web search via ddgs (DuckDuckGo / Bing / multi-engine proxy)
    if len(results) < limit:
        try:
            from ddgs import DDGS
            try:
                ddgs_client = DDGS(timeout=min(int(timeout or 10), 12))
            except TypeError:
                ddgs_client = DDGS()

            def _run_ddgs(search_q):
                rows = []
                for backend in ("auto", "bing", "brave"):
                    try:
                        kwargs = {"max_results": limit} if backend == "auto" else {"max_results": limit, "backend": backend}
                        rows = list(ddgs_client.text(search_q, **kwargs) or [])
                        if rows:
                            break
                    except Exception:
                        continue
                return rows

            ddgs_rows = _run_ddgs(q)
            if not ddgs_rows and len(q.split()) > 6:
                trimmed_q = _trim_search_query(q, max_words=5)
                if trimmed_q and trimmed_q.lower() != q.lower():
                    ddgs_rows = _run_ddgs(trimmed_q)

            for row in ddgs_rows:
                if not isinstance(row, dict):
                    continue
                href = (row.get("href") or row.get("url") or "").strip()
                title = (row.get("title") or href).strip()
                snippet = " ".join(str(row.get("body") or row.get("snippet") or "").split())[:260]
                if href.startswith(("http://", "https://")) and len(results) < limit:
                    results.append((title, href, snippet))
        except ImportError:
            pass
        except Exception:
            pass

    # 3. GitHub Repository Search API fallback (verifies live repos, stars, updated dates, canonical URLs)
    if len(results) < limit:
        try:
            gh_q = re.sub(r"\b202[0-9]\b", "", q).strip() or q
            gh_url = f"https://api.github.com/search/repositories?q={urllib.parse.quote_plus(gh_q)}&sort=stars&per_page={min(4, limit)}"
            gh_data = _fetch_json(gh_url, extra_headers={"Accept": "application/vnd.github+json"})
            for it in (gh_data.get("items") or []):
                u = it.get("html_url")
                if not u:
                    continue
                upd = (it.get("updated_at") or "")[:10]
                stars = it.get("stargazers_count", 0)
                desc = (it.get("description") or "").strip()
                hp = (it.get("homepage") or "").strip()
                snip = f"[GitHub ★{stars:,} | updated {upd}] {desc}"
                if hp and hp.startswith(("http://", "https://")):
                    snip += f" (Homepage: {hp})"
                results.append((it.get("full_name") or u, u, snip[:260]))
                if hp and hp.startswith(("http://", "https://")) and len(results) < limit:
                    results.append((f"{it.get('name', 'Docs')} Official Homepage", hp, f"Homepage linked from GitHub repo {it.get('full_name')}"))
        except Exception:
            pass

    # 3. StackExchange (StackOverflow / SuperUser) Search API
    if len(results) < limit:
        for site in ("superuser", "stackoverflow"):
            if len(results) >= limit:
                break
            try:
                se_q = re.sub(r"\b202[0-9]\b", "", q).strip() or q
                se_url = f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&q={urllib.parse.quote_plus(se_q)}&site={site}&pagesize=3"
                se_data = _fetch_json(se_url)
                for it in (se_data.get("items") or []):
                    link = it.get("link")
                    if link and len(results) < limit:
                        import html as _html
                        title = _html.unescape(it.get("title") or link)
                        tags = ", ".join(it.get("tags") or [])
                        results.append((title, link, f"[{site}] tags: {tags} | answered={it.get('is_answered', False)}"))
            except Exception:
                pass

    # 4. Wikipedia OpenSearch API
    if len(results) < limit:
        try:
            wiki_q = re.sub(r"\b202[0-9]\b", "", q).strip() or q
            w_url = f"https://en.wikipedia.org/w/api.php?action=opensearch&search={urllib.parse.quote_plus(wiki_q)}&limit=2&format=json"
            w_data = _fetch_json(w_url)
            if isinstance(w_data, list) and len(w_data) >= 4:
                titles, descs, links = w_data[1], w_data[2], w_data[3]
                for t, d, lk in zip(titles, descs, links):
                    if lk and len(results) < limit:
                        results.append((t, lk, d or "Wikipedia reference"))
        except Exception:
            pass

    if not results:
        return f"[web_search] No results returned for '{q}'. Use fetch_url on an official documentation URL if known."

    lines = [f"Web Search Results for: {q}"]
    seen_u = set()
    idx_out = 0
    for t, u, s in results:
        nu = u.rstrip("/")
        if nu in seen_u:
            continue
        seen_u.add(nu)
        idx_out += 1
        lines.append(f"{idx_out}. {t}")
        lines.append(f"   URL: {u}")
        if s:
            lines.append(f"   Snippet: {s}")
        if idx_out >= limit:
            break
    result_text = "\n".join(lines)
    cap = _budget_char_limit(remaining_budget_chars, hard_cap=50000)
    if cap is not None and len(result_text) > cap:
        return _truncate_text_to_cap(result_text, cap, label="search results")
    return result_text


def _format_github_releases_compact(raw_json_text):
    """Formats GitHub Releases API JSON compactly so release tags and asset download URLs are never truncated."""
    try:
        parsed = json.loads(raw_json_text)
    except Exception:
        return None
    releases = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) and ("tag_name" in parsed or "assets" in parsed) else None)
    if not releases:
        return None
    out_lines = []
    for rel in releases[:5]:
        if not isinstance(rel, dict):
            continue
        tag = rel.get("tag_name") or ""
        name = rel.get("name") or tag
        html_u = rel.get("html_url") or ""
        out_lines.append(f"Release: {tag} ({name})")
        if html_u:
            out_lines.append(f"Release Page: {html_u}")
        assets = rel.get("assets") or []
        out_lines.append(f"Assets ({len(assets)}):")
        for a in assets:
            if not isinstance(a, dict):
                continue
            a_name = a.get("name") or "asset"
            a_url = a.get("browser_download_url") or ""
            sz = a.get("size") or 0
            sz_lbl = f"{sz / (1024 * 1024):.1f} MB" if sz >= 1024 * 1024 else f"{max(1, sz // 1024)} KB" if sz else ""
            out_lines.append(f"  - {a_name}" + (f" ({sz_lbl})" if sz_lbl else "") + f" -> {a_url}")
        body = (rel.get("body") or "").strip()
        if body:
            out_lines.append("Notes:")
            out_lines.append(body[:1200] + ("..." if len(body) > 1200 else ""))
        out_lines.append("")
    return "\n".join(out_lines).strip() or None


def tool_fetch_url(url, timeout=15, offset=0, max_chars=8000, remaining_budget_chars=None):
    """Fetch the text content of a URL (docs, raw GitHub, Releases APIs) with paging support."""
    import urllib.request, urllib.error
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Cherie-Agent/2.1)"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = getattr(resp, "status", 200)
            final_url = resp.geturl() or url
            raw = resp.read()
            ctype = resp.headers.get_content_type()
            charset = resp.headers.get_content_charset("utf-8") or "utf-8"
            text = raw.decode(charset, errors="replace")

            # Compact formatting for GitHub Releases API endpoints so asset names aren't truncated
            if re.match(r"^https?://api\.github\.com/repos/[^/]+/[^/]+/releases(?:/tags/[^/?#]+|/latest)?(?:\?|$)", final_url, re.IGNORECASE) or \
               re.match(r"^https?://api\.github\.com/repos/[^/]+/[^/]+/releases(?:/tags/[^/?#]+|/latest)?(?:\?|$)", url, re.IGNORECASE):
                compact = _format_github_releases_compact(text)
                if compact:
                    text = compact
            elif "html" in ctype:
                text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
                text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL)
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"[ \t]+", " ", text)
                text = re.sub(r"\n{3,}", "\n\n", text)

            off = max(0, int(offset or 0))
            lim = max(500, min(int(max_chars or 8000), 16000))
            budget_cap = _budget_char_limit(remaining_budget_chars, hard_cap=50000)
            capped_by_budget = budget_cap is not None and budget_cap < lim
            if budget_cap is not None:
                lim = min(lim, budget_cap)
            total_len = len(text)
            if off > 0 or total_len > lim:
                chunk = text[off:off + lim]
                end_pos = off + len(chunk)
                footer = ""
                if end_pos < total_len:
                    if capped_by_budget:
                        footer = (
                            f"\n\n[... truncated to {lim} chars due to remaining context budget; "
                            f"showing chars {off}-{end_pos} of {total_len}; call fetch_url(url, offset={end_pos}, max_chars={lim}) for more ...]"
                        )
                    else:
                        footer = f"\n\n[... showing chars {off}-{end_pos} of {total_len}; call fetch_url(url, offset={end_pos}, max_chars={lim}) for more ...]"
                text = chunk + footer
            return f"[Fetched HTTP {status_code} | URL: {final_url}]\n\n{text}"
    except urllib.error.HTTPError as e:
        return f"[fetch_url ERROR] HTTP {e.code}: {e.reason} — {url}"
    except Exception as e:
        return f"[fetch_url ERROR] {e} — {url}"



def tool_delete_file(path, checkpoint_mgr=None):
    """Delete a file or empty directory. Saves a checkpoint first if the path is a file."""
    resolved = safety.resolve_in_workspace(path)
    if not resolved or str(resolved).startswith("[ERROR]"):
        return f"[delete_file DENIED] Path '{path}' is outside the workspace."
    p = Path(resolved)
    if not p.exists():
        return f"[delete_file ERROR] Path not found: {path}"
    try:
        if p.is_file():
            if checkpoint_mgr:
                checkpoint_mgr.save_snapshot(str(p))
            p.unlink()
            return f"[OK] Deleted file: {path}"
        elif p.is_dir():
            # Only delete empty directories for safety
            p.rmdir()
            return f"[OK] Deleted empty directory: {path}"
        else:
            return f"[delete_file ERROR] Not a regular file or directory: {path}"
    except OSError as e:
        return f"[delete_file ERROR] {e}"


def tool_http_request(url, method="GET", headers=None, body=None, timeout=15):
    """Make an HTTP request (GET/POST/PUT/DELETE) to an API endpoint."""
    import urllib.request, urllib.error, json as _json
    try:
        req_headers = {"Content-Type": "application/json", "User-Agent": "Cherie-Agent/1.0"}
        if headers and isinstance(headers, dict):
            req_headers.update(headers)
        data = None
        if body:
            if isinstance(body, dict):
                data = _json.dumps(body).encode("utf-8")
            else:
                data = str(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            resp_body = resp.read().decode("utf-8", errors="replace")
            ctype = resp.headers.get("Content-Type", "")
            if "json" in ctype:
                try:
                    parsed = _json.loads(resp_body)
                    resp_body = _json.dumps(parsed, indent=2)
                except Exception:
                    pass
            if len(resp_body) > 6000:
                resp_body = resp_body[:6000] + "\n[... truncated ...]"
            return f"HTTP {status}\n{resp_body}"
    except urllib.error.HTTPError as e:
        body_err = e.read().decode("utf-8", errors="replace")[:2000]
        return f"[http_request ERROR] HTTP {e.code} {e.reason}\n{body_err}"
    except Exception as e:
        return f"[http_request ERROR] {e}"



def tool_move_file(source, destination, checkpoint_mgr=None):
    """Rename or move a file within the workspace."""
    src_resolved = safety.resolve_in_workspace(source)
    dst_resolved = safety.resolve_in_workspace(destination)
    if not src_resolved or str(src_resolved).startswith("[ERROR]"):
        return f"[move_file DENIED] Source '{source}' is outside the workspace."
    if not dst_resolved or str(dst_resolved).startswith("[ERROR]"):
        return f"[move_file DENIED] Destination '{destination}' is outside the workspace."
    src = Path(src_resolved)
    dst = Path(dst_resolved)
    if not src.exists():
        return f"[move_file ERROR] Source not found: {source}"
    if dst.exists():
        return f"[move_file ERROR] Destination already exists: {destination} — delete it first."
    try:
        if checkpoint_mgr and src.is_file():
            checkpoint_mgr.save_snapshot(str(src), moved_to=str(dst))
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        return f"[OK] Moved '{source}' → '{destination}'"
    except OSError as e:
        return f"[move_file ERROR] {e}"


def tool_git_log(path=".", max_entries=10, file_path=None):
    """Show recent git log, optionally filtered to a specific file."""
    import subprocess
    try:
        cmd = ["git", "-C", path, "log", f"--max-count={max_entries}",
               "--pretty=format:%h %ad %an | %s", "--date=short"]
        if file_path:
            cmd += ["--", file_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return f"[git_log ERROR] {result.stderr.strip() or 'Not a git repo or git not installed'}"
        output = result.stdout.strip()
        if not output:
            return "[git_log] No commits found."
        return output
    except FileNotFoundError:
        return "[git_log ERROR] git is not installed or not in PATH"
    except subprocess.TimeoutExpired:
        return "[git_log ERROR] git log timed out"
    except Exception as e:
        return f"[git_log ERROR] {e}"


def tool_patch_file(path, patch_text, checkpoint_mgr=None):
    """Apply a unified diff patch string to a file."""
    import subprocess, tempfile, os
    resolved = safety.resolve_in_workspace(path)
    if not resolved or str(resolved).startswith("[ERROR]"):
        return f"[patch_file DENIED] Path '{path}' is outside the workspace."
    p = Path(resolved)
    if not p.exists():
        return f"[patch_file ERROR] File not found: {path}"
    if checkpoint_mgr:
        checkpoint_mgr.save_snapshot(str(p))
    patch_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".patch", delete=False) as tf:
            tf.write(patch_text)
            patch_path = tf.name
        result = subprocess.run(
            ["patch", "--no-backup-if-mismatch", "-p0", str(p)],
            input=patch_text, capture_output=True, text=True, timeout=15
        )
        if result.returncode == 0:
            return f"[OK] Patch applied to {path}"
        else:
            return f"[patch_file ERROR] patch failed:\n{result.stderr.strip() or result.stdout.strip()}"
    except FileNotFoundError:
        return "[patch_file ERROR] 'patch' command not found — install it with: sudo apt install patch"
    except Exception as e:
        return f"[patch_file ERROR] {e}"
    finally:
        if patch_path and os.path.exists(patch_path):
            try:
                os.unlink(patch_path)
            except OSError:
                pass


def tool_list_processes(port=None, name_filter=None):
    """List running processes, optionally filtered by port or process name."""
    import subprocess
    results = []
    try:
        if port:
            # Find process on a specific port using ss or lsof
            result = subprocess.run(
                ["ss", "-tlnp", f"sport = :{port}"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                results.append(f"=== Processes on port {port} (ss) ===\n{result.stdout.strip()}")
            else:
                lsof_result = subprocess.run(
                    ["lsof", "-i", f":{port}", "-P", "-n"],
                    capture_output=True, text=True, timeout=5
                )
                if lsof_result.returncode == 0:
                    results.append(f"=== Processes on port {port} (lsof) ===\n{lsof_result.stdout.strip()}")
                else:
                    results.append(f"No process found on port {port}")
        
        if name_filter:
            result = subprocess.run(
                ["pgrep", "-la", name_filter],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                results.append(f"=== Processes matching '{name_filter}' ===\n{result.stdout.strip()}")
            else:
                results.append(f"No process found matching: {name_filter}")
        
        if not port and not name_filter:
            # Show top 20 processes by CPU
            result = subprocess.run(
                ["ps", "aux", "--sort=-%cpu"],
                capture_output=True, text=True, timeout=5
            )
            lines = result.stdout.strip().split("\n")[:21]  # header + 20
            results.append("=== Top 20 processes by CPU ===\n" + "\n".join(lines))
        
        return "\n\n".join(results) if results else "No results."
    except Exception as e:
        return f"[list_processes ERROR] {e}"


def tool_read_env_file(path=".env"):
    """Read and parse a .env file, masking secret values for safety."""
    resolved = safety.resolve_in_workspace(path)
    if not resolved or str(resolved).startswith("[ERROR]"):
        return f"[read_env_file DENIED] Path '{path}' is outside the workspace."
    p = Path(resolved)
    if not p.exists():
        # Try common fallbacks
        for candidate in [".env", ".env.local", ".env.development", ".env.example"]:
            cand_res = safety.resolve_in_workspace(candidate)
            candidate_path = Path(cand_res if cand_res and not str(cand_res).startswith("[ERROR]") else candidate)
            if candidate_path.exists():
                p = candidate_path
                break
        else:
            return f"[read_env_file] No .env file found at '{path}' or common locations."
    
    SECRET_PATTERNS = {"key", "secret", "password", "passwd", "token", "credential", "auth", "private", "api_key", "apikey"}
    lines = []
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                lines.append(line)
                continue
            if "=" in stripped:
                key, _, val = stripped.partition("=")
                key_lower = key.strip().lower()
                if any(pat in key_lower for pat in SECRET_PATTERNS):
                    masked = val[:4] + "****" if len(val) > 4 else "****"
                    lines.append(f"{key.strip()}={masked}  # [masked]")
                else:
                    lines.append(line)
            else:
                lines.append(line)
        return f"=== {p} ===\n" + "\n".join(lines)
    except Exception as e:
        return f"[read_env_file ERROR] {e}"

def tool_inspect_image(path, prompt, config):
    """Inspects a local image file and runs NVIDIA Vision AI."""
    p = Path(path).resolve()
    if not p.exists():
        return f"[ERROR] Image file not found: {path}"

    try:
        from PIL import Image
        with Image.open(p) as img:
            w, h = img.size
            fmt = img.format or "PNG"
            mime_type = "image/jpeg" if fmt.upper() in ("JPEG", "JPG") else "image/png"

            max_dim = 1920
            if w > max_dim or h > max_dim:
                ratio = min(max_dim / w, max_dim / h)
                img = img.resize((int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS)
                w, h = img.size
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                mime_type = "image/png"
            else:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                mime_type = "image/png"

        from . import api
        with ui.console.status(f"[bold cyan]Analyzing Image with Vision AI ({w}x{h})...[/bold cyan]", spinner="dots"):
            t0 = time.time()
            analysis = api.call_nvidia_vision_api(b64, prompt, config, mime_type=mime_type)
            elapsed = time.time() - t0

        return f"### Image Analysis ({p.name} | {w}x{h} | {elapsed:.2f}s)\n\n{analysis}"
    except Exception as e:
        return f"[ERROR] Failed to inspect image '{path}': {e}"

def tool_analyze_video(path, query, sample_frames, config):
    """Deeply inspects video metadata (ffprobe) and analyzes scene keyframes (ffmpeg + Vision AI)."""
    p = Path(path).resolve()
    if not p.exists():
        return f"[ERROR] Video file not found: {path}"

    # 1. Run ffprobe
    cmd_probe = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(p)
    ]
    try:
        res = subprocess.run(cmd_probe, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
        if res.returncode != 0:
            return f"[ERROR] ffprobe failed: {res.stderr}"
        probe_data = json.loads(res.stdout)
    except Exception as e:
        return f"[ERROR] Failed to run ffprobe on '{path}': {e}"

    fmt = probe_data.get("format", {})
    streams = probe_data.get("streams", [])
    duration = float(fmt.get("duration", 0))
    size_mb = float(fmt.get("size", 0)) / (1024 * 1024)
    bitrate_kbps = float(fmt.get("bit_rate", 0)) / 1000 if fmt.get("bit_rate") else 0
    container = fmt.get("format_long_name", fmt.get("format_name", "Unknown"))

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    lines = [
        f"## Video Deep Analysis: {p.name}",
        f"- **File Path**: `{p}`",
        f"- **Container Format**: {container}",
        f"- **Duration**: {int(duration // 60):02d}:{int(duration % 60):02d} ({duration:.1f}s)",
        f"- **Size**: {size_mb:.2f} MB ({bitrate_kbps:.0f} kbps overall)",
        ""
    ]

    for idx, vs in enumerate(video_streams):
        vcodec = vs.get("codec_name", "unknown")
        vw = vs.get("width", 0)
        vh = vs.get("height", 0)
        fps = vs.get("r_frame_rate", "")
        pix_fmt = vs.get("pix_fmt", "")
        color_space = vs.get("color_space", "standard")
        hdr_note = " [HDR/Wide Gamut]" if "2020" in color_space or "smpte2084" in vs.get("color_transfer", "") else " [SDR BT.709]"
        lines.append(f"- **Video Stream #{idx}**: Codec `{vcodec.upper()}`, Resolution `{vw}x{vh}`, Rate `{fps}` fps, PixFmt `{pix_fmt}`{hdr_note}")

    for idx, as_stream in enumerate(audio_streams):
        acodec = as_stream.get("codec_name", "unknown")
        sr = as_stream.get("sample_rate", "48000")
        ch = as_stream.get("channels", 2)
        lang = as_stream.get("tags", {}).get("language", "und")
        lines.append(f"- **Audio Stream #{idx}**: Codec `{acodec.upper()}`, Sample Rate `{sr} Hz`, Channels `{ch}`ch, Language `{lang}`")

    if sub_streams:
        sub_desc = ", ".join([f"{s.get('tags', {}).get('language', 'und')} ({s.get('codec_name', 'sub')})" for s in sub_streams])
        lines.append(f"- **Subtitles**: {sub_desc}")

    lines.append("")

    # 2. Keyframe Extraction & Visual Scene Analysis
    sample_frames = max(0, min(int(sample_frames or 3), 8))
    if sample_frames > 0 and duration > 1.0:
        lines.append(f"### Visual Keyframe Inspection ({sample_frames} Sample Frames)")
        with tempfile.TemporaryDirectory() as tmpdir:
            step_pct = 1.0 / (sample_frames + 1)
            for i in range(1, sample_frames + 1):
                ts = duration * (i * step_pct)
                ts_str = f"{int(ts // 60):02d}:{int(ts % 60):02d}"
                out_frame = os.path.join(tmpdir, f"frame_{i}.jpg")
                cmd_ffmpeg = [
                    "ffmpeg", "-y",
                    "-ss", f"{ts:.2f}",
                    "-i", str(p),
                    "-vframes", "1",
                    "-q:v", "2",
                    out_frame
                ]
                subprocess.run(cmd_ffmpeg, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if os.path.exists(out_frame):
                    with open(out_frame, "rb") as f:
                        frame_b64 = base64.b64encode(f.read()).decode("utf-8")
                    prompt = (
                        f"You are analyzing a keyframe extracted from a video at timestamp {ts_str} ({ts:.1f}s). "
                        f"Focus query: {query}. Describe what is happening in the scene, subjects, setting, and any visible text or UI elements concisely."
                    )
                    try:
                        from . import api
                        with ui.console.status(f"[bold cyan]Analyzing Video Keyframe #{i} ({ts_str})...[/bold cyan]", spinner="dots"):
                            frame_summary = api.call_nvidia_vision_api(frame_b64, prompt, config, mime_type="image/jpeg")
                        lines.append(f"#### Keyframe {i} at {ts_str} ({ts:.1f}s):")
                        lines.append(f"{frame_summary}\n")
                    except Exception as e:
                        lines.append(f"#### Keyframe {i} at {ts_str}: Failed to analyze ({e})\n")

    return "\n".join(lines)
