"""Checkpoint rollback, project-local memory, and workspace-scoped chat session persistence."""

import builtins
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import config, ui, utils

try:
    from rich.panel import Panel
    from rich.text import Text
except ImportError:
    Panel = ui.Panel
    Text = ui.Text

# =====================================================================
# Safety & Rollback Manager (checkpoints for 'undo')
# =====================================================================
class CheckpointManager:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.checkpoints_dir = self.workspace / ".cherie" / "checkpoints"
        self.history_file = self.checkpoints_dir / "history.json"
        try:
            self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def save_snapshot(self, file_path, moved_to=None):
        p = Path(file_path)
        if not p.is_absolute():
            p = self.workspace / p
        rel_str = str(p.relative_to(self.workspace) if p.is_relative_to(self.workspace) else p.name)
        timestamp = int(time.time() * 1000)
        snap_id = f"{timestamp}_{rel_str.replace('/', '__')}"
        snap_file = self.checkpoints_dir / snap_id

        original_content = p.read_text(encoding="utf-8", errors="replace") if p.exists() else None
        moved_to_abs = None
        if moved_to:
            mp = Path(moved_to)
            if not mp.is_absolute():
                mp = self.workspace / mp
            moved_to_abs = str(mp)

        try:
            if original_content is not None:
                snap_file.write_text(original_content, encoding="utf-8")
            else:
                (self.checkpoints_dir / f"{snap_id}.deleted").touch()

            history = self._load_history()
            entry = {
                "snap_id": snap_id,
                "file": str(p),
                "rel_file": rel_str,
                "existed": original_content is not None,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if moved_to_abs:
                entry["moved_to"] = moved_to_abs
            history.append(entry)
            self._save_history(history)
        except Exception:
            pass

    def undo(self):
        history = self._load_history()
        if not history:
            return False, "No previous file modifications available to undo."

        last_entry = history.pop()
        snap_id = last_entry["snap_id"]
        snap_file = self.checkpoints_dir / snap_id
        target_file = Path(last_entry["file"])
        moved_to = last_entry.get("moved_to")

        try:
            if moved_to:
                mp = Path(moved_to)
                if mp.exists() and mp.is_file():
                    mp.unlink()
            if last_entry["existed"]:
                if snap_file.exists():
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    target_file.write_text(snap_file.read_text(encoding="utf-8"), encoding="utf-8")
                    snap_file.unlink()
            else:
                if target_file.exists():
                    target_file.unlink()
                del_marker = self.checkpoints_dir / f"{snap_id}.deleted"
                if del_marker.exists():
                    del_marker.unlink()

            self._save_history(history)
            return True, f"Reverted changes to {last_entry['rel_file']}"
        except Exception as e:
            return False, f"Undo failed: {e}"

    def _load_history(self):
        if self.history_file.exists():
            try:
                return json.loads(self.history_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return []

    def _save_history(self, history):
        try:
            self.history_file.write_text(json.dumps(history[-50:], indent=2), encoding="utf-8")
        except Exception:
            pass

    def show_session_diff(self):
        history = self._load_history()
        if not history:
            try:
                res = subprocess.run("git diff", shell=True, capture_output=True, text=True, timeout=10)
                if res.returncode == 0 and res.stdout.strip():
                    formatted_diff = Text()
                    for line in res.stdout.splitlines():
                        if line.startswith("+++") or line.startswith("---"):
                            formatted_diff.append(line + "\n", style="bold cyan")
                        elif line.startswith("@@"):
                            formatted_diff.append(line + "\n", style="bold yellow")
                        elif line.startswith("+"):
                            formatted_diff.append(line + "\n", style="bold green")
                        elif line.startswith("-"):
                            formatted_diff.append(line + "\n", style="bold red")
                        else:
                            formatted_diff.append(line + "\n", style="dim white")
                    ui.console.print(Panel(formatted_diff, title="[bold cyan]Working Directory Git Diff[/bold cyan]", border_style="cyan", padding=(0, 1)))
                    return
            except Exception:
                pass
            ui.console.print("[dim yellow]No file modifications recorded in this session.[/dim yellow]")
            return

        seen_files = set()
        for item in reversed(history):
            rel_file = item["rel_file"]
            if rel_file in seen_files:
                continue
            seen_files.add(rel_file)

            snap_file = self.checkpoints_dir / item["snap_id"]
            old_text = snap_file.read_text(encoding="utf-8", errors="replace") if snap_file.exists() else ""
            curr_file = self.workspace / rel_file
            new_text = curr_file.read_text(encoding="utf-8", errors="replace") if curr_file.exists() else ""
            ui.render_diff(old_text, new_text, rel_file)

# =====================================================================
# Project-Local Private Memory (.cherie/memory.json)
# =====================================================================
class ProjectMemory:
    def __init__(self, workspace_path=None):
        self.workspace = Path(workspace_path or os.getcwd()).resolve()
        self.cherie_dir = self.workspace / ".cherie"
        self.memory_file = self.cherie_dir / "memory.json"
        try:
            self.cherie_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        self._ensure_gitignore()
        self.data = self._load()

    def _ensure_gitignore(self):
        try:
            gitignore_path = self.workspace / ".gitignore"
            ignore_pattern = ".cherie/"
            if gitignore_path.exists():
                content = gitignore_path.read_text(encoding="utf-8", errors="ignore")
                if ignore_pattern not in content:
                    with open(gitignore_path, "a", encoding="utf-8") as f:
                        f.write(f"\n# Cherie private project memory\n{ignore_pattern}\n")
            else:
                gitignore_path.write_text(f"# Cherie private project memory\n{ignore_pattern}\n", encoding="utf-8")
        except Exception:
            pass

    def _load(self):
        if self.memory_file.exists():
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        else:
            data = {}
        # Ensure all required fields exist (backward compatibility)
        data.setdefault("project_name", self.workspace.name)
        data.setdefault("created_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        data.setdefault("facts", [])
        data.setdefault("completed_tasks", [])
        data.setdefault("sim_lessons", [])
        data.setdefault("last_updated", time.strftime("%Y-%m-%d %H:%M:%S"))
        return data

    def save(self):
        try:
            self.cherie_dir.mkdir(parents=True, exist_ok=True)
            self.data["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(self.memory_file, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            ui.console.print(f"[dim red]Warning: Could not save project memory: {e}[/dim red]")

    def add_fact(self, fact_text):
        fact = fact_text.strip()
        if not fact:
            return False
        if "facts" not in self.data:
            self.data["facts"] = []
        existing = [
            (f.get("summary") or f.get("fact") or str(f)).lower() if isinstance(f, dict) else str(f).lower()
            for f in self.data["facts"]
        ]
        if fact.lower() not in existing:
            self.data["facts"].append(fact)
            self.save()
            return True
        return False

    def record_task(self, summary):
        if "completed_tasks" not in self.data:
            self.data["completed_tasks"] = []
        self.data["completed_tasks"].append({
            "summary": summary,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        })
        if len(self.data["completed_tasks"]) > 25:
            self.data["completed_tasks"] = self.data["completed_tasks"][-25:]
        self.save()

    def clear(self):
        self.data["facts"] = []
        self.data["completed_tasks"] = []
        self.data["sim_lessons"] = []
        self.save()

    def add_lesson(self, trigger, mistake_or_issue, correction_rule):
        """Add a self-improvement lesson to memory."""
        lesson = {
            "trigger": trigger.strip(),
            "mistake_or_issue": mistake_or_issue.strip(),
            "correction_rule": correction_rule.strip(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        if "sim_lessons" not in self.data:
            self.data["sim_lessons"] = []
        self.data["sim_lessons"].append(lesson)
        # Keep only last 50 lessons
        if len(self.data["sim_lessons"]) > 50:
            self.data["sim_lessons"] = self.data["sim_lessons"][-50:]
        self.save()
        return True

    def get_sim_prompt_block(self):
        """Format all SIM lessons into a clean prompt block for system prompt injection."""
        lessons = self.data.get("sim_lessons", [])
        if not lessons:
            return ""
        lines = ["[SELF-IMPROVEMENT MEMORY (SIM) - REFLECTIONS & LESSONS]"]
        lines.append("These are hard-learned lessons from past mistakes. NEVER repeat these errors.")
        lines.append("")
        for i, lesson in enumerate(lessons, 1):
            lines.append(f"--- Lesson {i} ({lesson.get('timestamp', 'unknown')}) ---")
            lines.append(f"TRIGGER/CONTEXT: {lesson.get('trigger', '')}")
            lines.append(f"MISTAKE/ISSUE: {lesson.get('mistake_or_issue', '')}")
            lines.append(f"CORRECTION RULE: {lesson.get('correction_rule', '')}")
            lines.append("")
        return "\n".join(lines)

# =====================================================================
# Workspace-Scoped Persistent Conversation Manager
# =====================================================================
_PINNED_TASK_MARKER = "[PINNED ORIGINAL TASK]"
_NON_TASK_INPUTS = frozenset({
    "continue", "cont", "proceed", "keep going", "c", "resume", "go on", "run",
    "[earlier context compacted]",
})


def _extract_active_goal(messages, existing_goal=""):
    """Extract or preserve the initial substantive user task for session continuity."""
    goal = (existing_goal or "").strip()
    if goal:
        return goal
    for m in messages:
        if m.get("role") == "system":
            sc = str(m.get("content") or "")
            if _PINNED_TASK_MARKER in sc:
                pinned = sc.split(_PINNED_TASK_MARKER, 1)[1].strip()
                if pinned:
                    return pinned
            continue
        if m.get("role") != "user":
            continue
        txt = str(m.get("content") or "").strip()
        if not txt or txt.lower() in _NON_TASK_INPUTS or txt.startswith("Continue executing the task immediately."):
            continue
        return txt[:1500]
    return ""


class ChatSessionManager:
    def __init__(self, workspace=None, cfg=None):
        self.workspace = Path(workspace or os.getcwd()).resolve()
        self.cfg = cfg
        
        # Primary storage: <workspace>/.cherie/conversation.json
        local_dir = self.workspace / ".cherie"
        try:
            local_dir.mkdir(parents=True, exist_ok=True)
            self.session_path = local_dir / "conversation.json"
        except Exception:
            # Fallback storage: ~/.config/cherie/sessions/<ws_slug>_<ws_hash>.json
            import hashlib
            ws_str = str(self.workspace)
            ws_hash = hashlib.md5(ws_str.encode("utf-8")).hexdigest()[:12]
            ws_slug = re.sub(r'[^a-zA-Z0-9_-]', '_', self.workspace.name)
            fallback_dir = config.CONFIG_DIR / "sessions"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            self.session_path = fallback_dir / f"{ws_slug}_{ws_hash}.json"

    def load_session(self, current_workspace, memory):
        """
        Loads the active persistent conversation strictly scoped to this workspace.
        Always updates with fresh workspace-specific system prompt and anchor.
        Returns (history, last_workspace, user_turns_count).
        """
        from .agent_loop import build_system_prompt
        system_msg = {"role": "system", "content": build_system_prompt(memory)}
        if not self.session_path.exists():
            return [system_msg], str(self.workspace), 0
        try:
            data = json.loads(self.session_path.read_text(encoding="utf-8"))
            saved_messages = data.get("messages", [])
            last_workspace = data.get("workspace") or data.get("last_workspace") or str(self.workspace)
            convo = [m for m in saved_messages if m.get("role") != "system"]
            user_turns = sum(1 for m in convo if m.get("role") == "user")
            if not convo or user_turns == 0:
                return [system_msg], last_workspace, 0
            active_goal = _extract_active_goal(convo, existing_goal=data.get("active_goal", ""))
            if active_goal and _PINNED_TASK_MARKER not in system_msg["content"]:
                system_msg["content"] += f"\n\n{_PINNED_TASK_MARKER}\n{active_goal}"
            history = [system_msg] + convo
            
            # FEATURE B: Context Window Token Guard (Step 5)
            estimate = utils.estimate_token_count(history)
            if estimate > 80000:
                # Keep system message (index 0) + last 20 messages
                if len(history) > 20:
                    history = [history[0]] + history[-20:]
                    ui.console.print(f"[dim yellow]⚠ Long session detected ({estimate:,} est. tokens). Trimmed to last 20 messages to protect context window.[/dim yellow]")
                else:
                    ui.console.print(f"[dim yellow]⚠ Long session detected ({estimate:,} est. tokens). Session is already short enough.[/dim yellow]")
            
            return history, last_workspace, user_turns
        except Exception:
            return [system_msg], str(self.workspace), 0

    def save_session(self, history, current_workspace=None, cfg=None):
        """Persists active conversation scoped strictly to this workspace."""
        try:
            convo = [m for m in history if m.get("role") != "system"]
            if not convo:
                if self.session_path.exists():
                    self.session_path.unlink()
                return
            ws_str = str(current_workspace or self.workspace)
            active_cfg = cfg if cfg is not None else self.cfg
            default_limit = config.DEFAULT_CONFIG.get("max_session_messages", 80)
            if isinstance(active_cfg, dict):
                max_msgs = max(1, int(active_cfg.get("max_session_messages", default_limit)))
            else:
                max_msgs = max(1, int(default_limit))

            total = len(convo)
            if total > max_msgs:
                ui.console.print(
                    f"[bold yellow]⚠ Session truncated to last {max_msgs} messages (was {total}). "
                    f"Earlier messages are not recoverable.[/bold yellow]"
                )
                is_interactive = bool(getattr(sys.stdin, "isatty", lambda: False)()) or (
                    getattr(builtins.input, "__module__", "builtins") != "builtins"
                )
                if is_interactive:
                    try:
                        ui.console.print("[dim]Save full conversation to .cherie/exports/ before truncating? (y/N): [/dim]", end="")
                        choice = input("").strip().lower()
                    except (EOFError, KeyboardInterrupt, OSError):
                        choice = "n"
                    if choice in ("y", "yes"):
                        export_dir = self.workspace / ".cherie" / "exports"
                        try:
                            export_dir.mkdir(parents=True, exist_ok=True)
                        except Exception:
                            export_dir = self.session_path.parent / "exports"
                            export_dir.mkdir(parents=True, exist_ok=True)
                        export_file = export_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.json"
                        export_data = {
                            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "workspace": ws_str,
                            "project_name": self.workspace.name,
                            "total_messages": total,
                            "messages": convo,
                        }
                        export_file.write_text(json.dumps(export_data, indent=2), encoding="utf-8")
                        ui.console.print(f"[bold green][OK] Exported full conversation ({total} messages) to {export_file}[/bold green]")

            prev_goal = ""
            if self.session_path.exists():
                try:
                    prev_data = json.loads(self.session_path.read_text(encoding="utf-8"))
                    prev_goal = prev_data.get("active_goal", "") or ""
                except Exception:
                    prev_goal = ""
            active_goal = _extract_active_goal(history, existing_goal=prev_goal)

            kept_convo = convo[-max_msgs:]
            data = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "workspace": ws_str,
                "project_name": self.workspace.name,
                "active_goal": active_goal,
                "messages": kept_convo
            }
            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            self.session_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

            if total > max_msgs:
                sys_msgs = [m for m in history if m.get("role") == "system"][:1]
                if sys_msgs and active_goal and _PINNED_TASK_MARKER not in str(sys_msgs[0].get("content") or ""):
                    sys_msgs[0]["content"] = f"{sys_msgs[0].get('content', '')}\n\n{_PINNED_TASK_MARKER}\n{active_goal}"
                history[:] = sys_msgs + kept_convo
        except Exception:
            pass

    def clear_session(self):
        """Clears active conversation for a fresh start (/new chat) in this workspace."""
        try:
            if self.session_path.exists():
                self.session_path.unlink()
        except Exception:
            pass
