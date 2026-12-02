"""Themes, Rich console, interactive prompt, menus, banners, and diff rendering for Cherie."""

import base64
import contextlib
import difflib
import io
import os
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import readline
except ImportError:
    try:
        import pyreadline3 as readline  # type: ignore[import-not-found]
    except ImportError:
        readline = None

try:
    import termios
    import tty
    _HAS_TERMIOS = True
except ImportError:
    termios = None
    tty = None
    _HAS_TERMIOS = False

try:
    import msvcrt
except ImportError:
    msvcrt = None

try:
    from PIL import Image, ImageGrab
except ImportError:
    Image = None

try:
    from rich import box
    from rich.console import Console, Group
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.markup import escape
    from rich.panel import Panel
    from rich.segment import Segment
    from rich.table import Table
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from . import config as _config

_RICH_STYLE_WORDS = frozenset({
    "bold", "b", "dim", "d", "italic", "i", "underline", "u",
    "blink", "blink2", "reverse", "r", "conceal", "c", "strike", "s",
    "overline", "o", "on", "not", "none", "default",
    "black", "red", "green", "yellow", "blue", "magenta", "cyan", "white",
    "bright_black", "bright_red", "bright_green", "bright_yellow",
    "bright_blue", "bright_magenta", "bright_cyan", "bright_white",
})
_RICH_TAG_RE = re.compile(r"(?<!\\)\[([^\[\]\n]+)\]")
_RICH_WARNING_PRINTED = False


def _is_rich_style_token(tok):
    low = tok.lower()
    if low in _RICH_STYLE_WORDS:
        return True
    if re.fullmatch(r"#[0-9a-fA-F]{3,8}", tok):
        return True
    if re.fullmatch(r"(?:grey|gray)\d{1,3}", low):
        return True
    if re.fullmatch(r"color\(\d+\)", low) or re.fullmatch(r"rgb\([^)]+\)", low):
        return True
    return False


def _is_rich_tag(inner):
    if inner == "/":
        return True
    if inner.startswith("/"):
        rest = inner[1:].strip()
        return not rest or _is_rich_tag(rest)
    tokens = inner.strip().split()
    return bool(tokens) and all(_is_rich_style_token(tok) for tok in tokens)


def _strip_rich_markup(text):
    if not isinstance(text, str):
        text = str(text)
    stripped = _RICH_TAG_RE.sub(lambda m: "" if _is_rich_tag(m.group(1)) else m.group(0), text)
    return stripped.replace(r"\[", "[")


def _print_missing_rich_warning():
    global _RICH_WARNING_PRINTED
    if not _RICH_WARNING_PRINTED:
        _RICH_WARNING_PRINTED = True
        print("⚠ 'rich' not installed. Install it for a better experience: pip install rich")


def _render_fallback_obj(obj):
    if isinstance(obj, str):
        return _strip_rich_markup(obj)
    return str(obj)


class _FallbackBox:
    ROUNDED = None
    SIMPLE = None
    MINIMAL = None
    SQUARE = None

    def __getattr__(self, _name):
        return None


def _fallback_escape(text):
    return str(text)


class _FallbackText:
    def __init__(self, text="", style=None, **kwargs):
        self._parts = [str(text)] if text else []

    def append(self, text, style=None):
        self._parts.append(str(text))
        return self

    def __str__(self):
        return "".join(self._parts)


class _FallbackMarkdown:
    def __init__(self, markup="", **kwargs):
        self.markup = str(markup)

    def __str__(self):
        return self.markup


class _FallbackGroup:
    def __init__(self, *renderables):
        self.renderables = renderables

    def __str__(self):
        return "\n".join(s for r in self.renderables if (s := _render_fallback_obj(r)))


class _FallbackSegment:
    @staticmethod
    def line():
        return "\n"


class _FallbackPanel:
    def __init__(self, renderable, title=None, subtitle=None, border_style=None, box=None, padding=None, expand=True, **kwargs):
        self.renderable = renderable
        self.title = title
        self.subtitle = subtitle

    def __str__(self):
        lines = []
        if self.title:
            lines.append(f"--- {_strip_rich_markup(self.title)} ---")
        body = _render_fallback_obj(self.renderable)
        if body:
            lines.append(body)
        if self.subtitle:
            lines.append(f"--- {_strip_rich_markup(self.subtitle)} ---")
        return "\n".join(lines)


class _FallbackTable:
    def __init__(self, *headers, title=None, border_style=None, box=None, expand=False, header_style=None, show_header=True, **kwargs):
        self.title = title
        self._columns = [_strip_rich_markup(h) for h in headers]
        self._rows = []
        self._show_header = show_header

    @classmethod
    def grid(cls, *headers, **kwargs):
        kwargs.setdefault("show_header", False)
        return cls(*headers, **kwargs)

    def add_column(self, header="", **kwargs):
        self._columns.append(_strip_rich_markup(header))

    def add_row(self, *renderables, style=None, **kwargs):
        self._rows.append([_render_fallback_obj(r) for r in renderables])

    def __str__(self):
        lines = []
        if self.title:
            lines.append(_strip_rich_markup(self.title))
        if self._show_header and any(self._columns):
            lines.append(" | ".join(self._columns))
            lines.append("-" * max(len(lines[-1]), 12))
        for row in self._rows:
            if not self._show_header and any("\n" in cell for cell in row):
                lines.append("\n\n".join(cell for cell in row if cell))
            else:
                lines.append(" | ".join(row))
        return "\n".join(lines)


class _FallbackLive:
    def __init__(self, renderable=None, console=None, refresh_per_second=4, transient=False, **kwargs):
        self.renderable = renderable
        self.console = console

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def update(self, renderable=None, refresh=False):
        self.renderable = renderable


class _FallbackStatus:
    """Plain-text context manager mimicking rich.status.Status."""

    def __init__(self, message=""):
        self.message = message

    def __enter__(self):
        text = _strip_rich_markup(str(self.message)).strip()
        if text:
            print(text)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def update(self, status="", **kwargs):
        self.message = status


class FallbackConsole:
    """Minimal plain-text console used when the optional 'rich' package is unavailable."""

    def __init__(self, *args, **kwargs):
        _print_missing_rich_warning()

    @property
    def width(self):
        return shutil.get_terminal_size((100, 24)).columns

    @property
    def height(self):
        return shutil.get_terminal_size((100, 24)).lines

    def print(self, *objects, sep=" ", end="\n", **kwargs):
        markup = kwargs.get("markup", True)
        rendered = []
        for obj in objects:
            if isinstance(obj, str):
                rendered.append(_strip_rich_markup(obj) if markup is not False else obj)
            else:
                rendered.append(_render_fallback_obj(obj))
        print(*rendered, sep=sep, end=end)

    def status(self, status="", *args, **kwargs):
        return _FallbackStatus(status)

    def rule(self, title="", characters="─", style=None, align="center", **kwargs):
        term_w = min(self.width or 80, 80)
        ch = (characters or "─")[0]
        clean_title = _strip_rich_markup(str(title)).strip() if title else ""
        if not clean_title:
            print(ch * term_w)
            return
        if align == "left":
            pad = max(3, term_w - len(clean_title) - 3)
            print(f"{ch * 2} {clean_title} {ch * pad}")
        else:
            side = max(3, (term_w - len(clean_title) - 2) // 2)
            print(f"{ch * side} {clean_title} {ch * side}")


if not RICH_AVAILABLE:
    box = _FallbackBox()
    escape = _fallback_escape
    Panel = _FallbackPanel
    Table = _FallbackTable
    Text = _FallbackText
    Markdown = _FallbackMarkdown
    Group = _FallbackGroup
    Live = _FallbackLive
    Segment = _FallbackSegment
    console = FallbackConsole()
else:
    console = Console()

# =====================================================================
# UI THEMES
# =====================================================================
THEMES = {
    "default": {
        "primary": "#4FC3F7", "secondary": "#82AAFF", "accent": "#C792EA",
        "success": "#A6E3A1", "warn": "#F9E2AF", "error": "#F38BA8",
        "muted": "#9399B2", "bg": "default", "surface": "default", "text": "white",
        "toolbar_bg": "#161822", "menu_bg": "#1e2030",
        "prompt_ansi": "\033[1;38;2;79;195;247m",
        "gradient": ("#4796E4", "#847ACE", "#C3677F"),
    },
    "dracula": {
        "primary": "#BD93F9", "secondary": "#8BE9FD", "accent": "#FF79C6",
        "success": "#50FA7B", "warn": "#F1FA8C", "error": "#FF5555",
        "muted": "#A6B0D6", "bg": "default", "surface": "bright_black", "text": "white",
        "toolbar_bg": "#21222c", "menu_bg": "#282a36",
        "prompt_ansi": "\033[1;38;2;189;147;249m",
        "gradient": ("#BD93F9", "#FF79C6", "#8BE9FD"),
    },
    "nord": {
        "primary": "#88C0D0", "secondary": "#81A1C1", "accent": "#B48EAD",
        "success": "#A3BE8C", "warn": "#EBCB8B", "error": "#BF616A",
        "muted": "#94A3B8", "bg": "default", "surface": "bright_black", "text": "white",
        "toolbar_bg": "#242933", "menu_bg": "#2e3440",
        "prompt_ansi": "\033[1;38;2;136;192;208m",
        "gradient": ("#88C0D0", "#81A1C1", "#B48EAD"),
    },
    "github": {
        "primary": "#58A6FF", "secondary": "#79C0FF", "accent": "#D2A8FF",
        "success": "#3FB950", "warn": "#D29922", "error": "#F85149",
        "muted": "#9CA3AF", "bg": "default", "surface": "bright_black", "text": "white",
        "toolbar_bg": "#161b22", "menu_bg": "#21262d",
        "prompt_ansi": "\033[1;38;2;88;166;255m",
        "gradient": ("#58A6FF", "#79C0FF", "#D2A8FF"),
    },
    "monokai": {
        "primary": "#FF6188", "secondary": "#78DCE8", "accent": "#AB9DF2",
        "success": "#A9DC76", "warn": "#FFD866", "error": "#FF6188",
        "muted": "#A6A3A6", "bg": "default", "surface": "bright_black", "text": "white",
        "toolbar_bg": "#221f22", "menu_bg": "#2d2a2e",
        "prompt_ansi": "\033[1;38;2;255;97;136m",
        "gradient": ("#FF6188", "#FFD866", "#78DCE8"),
    },
    "solarized": {
        "primary": "#2AA198", "secondary": "#268BD2", "accent": "#6C71C4",
        "success": "#859900", "warn": "#B58900", "error": "#DC322F",
        "muted": "#93A1A1", "bg": "default", "surface": "bright_black", "text": "white",
        "toolbar_bg": "#00212b", "menu_bg": "#073642",
        "prompt_ansi": "\033[1;38;2;42;161;152m",
        "gradient": ("#2AA198", "#268BD2", "#6C71C4"),
    },
}

THEME_DESCRIPTIONS = {
    "default":   "Classic terminal cyan & violet gradient, high visibility",
    "dracula":   "Vibrant dark mode with neon purple, pink & ice cyan accents",
    "nord":      "Cool arctic blue & cyan, calm & modern (recommended)",
    "github":    "Subtle GitHub dark electric blue & soft gray, clean & minimal",
    "monokai":   "High-contrast retro code editor coral, gold & aqua palette",
    "solarized": "Warm teal & cobalt, lowest eye strain for long sessions",
}

def _hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def _lerp_hex(c1, c2, t):
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"

def render_gradient_logo(config):
    """Renders a Gemini CLI style truecolor gradient ASCII logo."""
    theme = get_theme(config)
    c1, c2, c3 = theme.get("gradient", ("#4796E4", "#847ACE", "#C3677F"))
    art = [
        " ██████╗██╗  ██╗███████╗██████╗ ██╗███████╗",
        "██╔════╝██║  ██║██╔════╝██╔══██╗██║██╔════╝",
        "██║     ███████║█████╗  ██████╔╝██║█████╗  ",
        "██║     ██╔══██║██╔══╝  ██╔══██╗██║██╔══╝  ",
        "╚██████╗██║  ██║███████╗██║  ██║██║███████╗",
        " ╚═════╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚══════╝",
    ]
    width = max(len(line) for line in art)
    out = Text()
    for row_idx, line in enumerate(art):
        for col_idx, ch in enumerate(line):
            if ch == " ":
                out.append(" ")
            else:
                t = col_idx / max(1, width - 1)
                color = _lerp_hex(c1, c2, t * 2) if t < 0.5 else _lerp_hex(c2, c3, (t - 0.5) * 2)
                out.append(ch, style=f"bold {color}")
        if row_idx == len(art) - 1:
            out.append(f"  v{_config.VERSION}", style=f"bold {theme['accent']}")
        out.append("\n")
    return out

def get_theme(config):
    """Get current theme from config, default to 'default'."""
    return THEMES.get((config or {}).get("theme", "default"), THEMES["default"])

def build_prompt_string(config):
    """Builds themed readline fallback prompt reflecting active model, profile, and cwd."""
    theme = get_theme(config)
    c_ansi = theme.get("prompt_ansi", "\033[1;36m")
    short_model = (config.get("model") or "").split("/")[-1][:24]
    prof = config.get("profile", "default")
    prof_tag = f"\001\033[35m\002:{prof}\001\033[0m\002" if prof and prof != "default" else ""
    cwd_name = Path(os.getcwd()).name
    return f"\001{c_ansi}\002cherie\001\033[0m\002\001\033[2m\002[{short_model}{prof_tag}]\001\033[0m\002 \001\033[33m\002{cwd_name}\001\033[0m\002 \001\033[1;32m\002❯\001\033[0m\002 "

def _get_active_context_tokens(tracker, history=None):
    """Returns current context-window token usage rather than cumulative session spend."""
    if tracker and getattr(tracker, "last_context_tokens", 0) > 0:
        return tracker.last_context_tokens
    if history:
        from . import utils
        return utils.estimate_token_count(history)
    return 0

def render_status_bar(config, memory, tracker, git_status="", history=None):
    """Render a sleek single-line status bar summarizing session context."""
    theme = get_theme(config)
    model_short = config.get("model", "").split("/")[-1][:28]
    stream_status = "ON" if config.get("stream", False) else "OFF"
    profile = config.get("profile", "default")
    theme_name = config.get("theme", "default")
    from . import utils
    branch = utils.get_git_branch(memory.workspace) if memory else ""

    total_tokens = _get_active_context_tokens(tracker, history)
    max_limit = _config.get_model_context_limits(config)["max_limit"]
    limit_label = f"{max_limit // 1000}K" if max_limit >= 1000 and max_limit % 1000 == 0 else f"{max_limit:,}"
    token_pct = min(100, (total_tokens / max_limit) * 100) if total_tokens > 0 and max_limit > 0 else 0

    git_mark = "*" if git_status == "dirty" else ""
    git_label = f"{branch}{git_mark}" if branch else ("clean" if git_status == "clean" else "dirty" if git_status == "dirty" else "no-git")
    sep = f"[{theme['muted']}] │ [/{theme['muted']}]"

    bar = (
        f"[{theme['primary']}]{model_short}[/{theme['primary']}]"
        f"{sep}[{theme['muted']}]stream:[/{theme['muted']}][{theme['success'] if stream_status == 'ON' else theme['warn']}]{stream_status}[/{theme['success'] if stream_status == 'ON' else theme['warn']}]"
        f"{sep}[{theme['muted']}]ctx:[/{theme['muted']}][{theme['primary']}]{total_tokens:,}[/{theme['primary']}][{theme['muted']}]/{limit_label}({token_pct:.0f}%)[/{theme['muted']}]"
        f"{sep}[{theme['muted']}]profile:[/{theme['muted']}][{theme['accent']}]{profile}[/{theme['accent']}]"
        f"{sep}[{theme['muted']}]theme:[/{theme['muted']}][{theme['secondary']}]{theme_name}[/{theme['secondary']}]"
        f"{sep}[{theme['muted']}]git:[/{theme['muted']}][{theme['success'] if git_status == 'clean' else theme['warn']}]{git_label}[/{theme['success'] if git_status == 'clean' else theme['warn']}]"
    )
    return bar

def setup_readline():
    if readline is None:
        return

    try:
        if _config.HISTORY_FILE.exists():
            readline.read_history_file(str(_config.HISTORY_FILE))
        readline.set_history_length(1000)
    except Exception:
        pass

    try:
        readline.parse_and_bind("set enable-bracketed-paste on")
        readline.parse_and_bind("set bell-style none")
        readline.parse_and_bind("set input-meta on")
        readline.parse_and_bind("set output-meta on")
        readline.parse_and_bind("set convert-meta off")
    except Exception:
        pass

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
    VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}

    def complete(text, state):
        commands = [
            "settings", "account", "memory", "remember", "forget",
            "models", "model", "specialists", "fleet", "diff", "undo", "test", "export",
            "pr", "tokens", "subagents", "agents", "help", "menu", "options", "shortcuts",
            "clear", "reset", "exit", "quit", "usage", "quota", "history", "new", "new chat", "continue",
            "theme", "compact", "commit", "paste", "/paste",
            "/theme", "/compact", "/commit",
            "/settings", "/account", "/memory", "/remember", "/forget",
            "/models", "/model", "/specialists", "/fleet", "/diff", "/undo", "/test", "/export",
            "/pr", "/tokens", "/subagents", "/agents", "/help", "/menu", "/options", "/shortcuts",
            "/clear", "/reset", "/exit", "/history", "/new", "/new chat", "/continue"
        ]
        # FEATURE B: Tab-complete image/video paths
        line = readline.get_line_buffer()
        text_so_far = line.strip()
        if any(text_so_far.lower().startswith(p) for p in ("/image ", "image ", "/video ", "video ")):
            prefix_cmd, _, partial_path = text_so_far.partition(" ")
            path_dir = Path(partial_path).parent if partial_path else Path(".")
            try:
                relevant_exts = IMAGE_EXTS if "image" in prefix_cmd.lower() else VIDEO_EXTS
                file_completions = [
                    str(p) for p in path_dir.iterdir()
                    if str(p).startswith(partial_path) and (p.suffix.lower() in relevant_exts or p.is_dir())
                ]
                if state < len(file_completions):
                    return file_completions[state]
                return None
            except Exception:
                pass
        try:
            files = [p.name + ("/" if p.is_dir() else "") for p in Path(".").iterdir() if not p.name.startswith(".")]
            all_opts = commands + files
        except Exception:
            all_opts = commands
        matches = [c for c in all_opts if c.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(complete)
    readline.parse_and_bind("tab: complete")

def get_clipboard_text():
    """Retrieve text from system clipboard using wl-paste, xclip, or tkinter fallback."""
    # 1. Wayland
    try:
        res = subprocess.run(["wl-paste", "--no-newline"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1)
        if res.returncode == 0 and res.stdout:
            return res.stdout
    except Exception:
        pass

    # 2. X11
    try:
        res = subprocess.run(["xclip", "-selection", "clipboard", "-o"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1)
        if res.returncode == 0 and res.stdout:
            return res.stdout
    except Exception:
        pass

    # 3. Tkinter fallback
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        val = r.clipboard_get()
        r.destroy()
        if val:
            return val
    except Exception:
        pass
    return None

def get_clipboard_image(save_dir=None):
    """
    Grabs an image from the system clipboard (Wayland / X11 / PIL).
    Saves it to .cherie/clipboard/clip_<timestamp>.png.
    Returns (saved_path, base64_str, width, height) or None if no image found.
    """
    img = None
    # 1. PIL ImageGrab
    try:
        if ImageGrab:
            grabbed = ImageGrab.grabclipboard()
            if Image and isinstance(grabbed, Image.Image):
                img = grabbed
    except Exception:
        pass

    # 2. Wayland wl-paste
    if img is None and Image:
        try:
            res = subprocess.run(["wl-paste", "-t", "image/png"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
            if res.returncode == 0 and res.stdout:
                img = Image.open(io.BytesIO(res.stdout))
        except Exception:
            pass

    # 3. X11 xclip
    if img is None and Image:
        try:
            res = subprocess.run(["xclip", "-selection", "clipboard", "-t", "image/png", "-o"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
            if res.returncode == 0 and res.stdout:
                img = Image.open(io.BytesIO(res.stdout))
        except Exception:
            pass

    if img is None:
        return None

    try:
        out_dir = Path(save_dir) if save_dir else Path(".cherie/clipboard")
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        file_path = out_dir / f"clip_{ts}.png"

        # Downsample if image is excessively large to optimize speed and tokens
        w, h = img.size
        max_dim = 1920
        if w > max_dim or h > max_dim:
            ratio = min(max_dim / w, max_dim / h)
            new_size = (int(w * ratio), int(h * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            w, h = img.size

        img.save(file_path, format="PNG")

        with open(file_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        return str(file_path), b64, w, h
    except Exception as e:
        console.print(f"[dim red]Failed to process clipboard image: {e}[/dim red]")
        return None

SLASH_COMMANDS_META = [
    ("/settings", "Interactive settings & live theme switcher"),
    ("/model", "Open interactive model picker"),
    ("/models", "Show live health-ranked models"),
    ("/ping", "Probe latency across all endpoint models"),
    ("/fleet", "View specialist agent roster"),
    ("/subagents", "Split-screen multi-agent execution view"),
    ("/diff", "Show syntax-highlighted session file diffs"),
    ("/undo", "Revert last file edit checkpoint"),
    ("/commit", "Generate AI commit message and commit"),
    ("/test", "Run detected project test suite"),
    ("/memory", "View project memory & SIM lessons"),
    ("/learn", "Teach Cherie a permanent SIM rule"),
    ("/theme", "View palette gallery or switch theme"),
    ("/compact", "Toggle compact output mode"),
    ("/new chat", "Clear workspace history and start fresh"),
    ("/history", "Preview recent workspace conversation"),
    ("/paste", "Paste clipboard image or multi-line text"),
    ("/image", "Analyze an image via Vision AI"),
    ("/video", "Analyze a video via ffprobe + Vision"),
    ("/account", "Show API account, quota & rate limits"),
    ("/tokens", "Show token usage & speed metrics"),
    ("/export", "Generate Markdown PR summary"),
    ("/clear", "Clear screen and redraw hero card"),
    ("/help", "Show all commands and shortcuts"),
    ("/exit", "Exit Cherie cleanly"),
]

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import HTML, ANSI
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.styles import Style as PTStyle
    _HAS_PROMPT_TOOLKIT = True

    class _CherieSlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor.lstrip()
            if not text.startswith("/"):
                return
            lower = text.lower()
            for cmd, desc in SLASH_COMMANDS_META:
                if cmd.startswith(lower):
                    yield Completion(
                        cmd,
                        start_position=-len(text),
                        display=cmd,
                        display_meta=desc,
                    )
except Exception:
    _HAS_PROMPT_TOOLKIT = False

_PT_SESSIONS = {}

def read_interactive_prompt(config, memory, tracker, history=None):
    """
    Renders a Gemini CLI / Claude Code style framed prompt with slash-command
    autocomplete and a live persistent bottom status toolbar via prompt_toolkit.
    Falls back cleanly to readline input() in non-TTY / minimal environments.
    """
    if not _HAS_PROMPT_TOOLKIT or not sys.stdin.isatty():
        return get_user_input(build_prompt_string(config))

    theme = get_theme(config)
    primary = theme["primary"]
    accent = theme["accent"]
    muted = theme["muted"]
    warn = theme["warn"]
    success = theme["success"]

    try:
        term_w = console.width or 90
        cwd_short = str(Path(os.getcwd()))
        home_str = str(Path.home())
        if cwd_short.startswith(home_str):
            cwd_short = "~" + cwd_short[len(home_str):]
        from . import utils
        branch = utils.get_git_branch(memory.workspace)
        git_st = utils.get_git_status(memory.workspace)
        git_tag = f" ({branch}{'*' if git_st == 'dirty' else ''})" if branch else ""

        rule_label = f" [{primary}]{escape(cwd_short)}[/{primary}][{warn}]{escape(git_tag)}[/{warn}] "
        console.rule(title=rule_label, align="left", style=muted)

        _config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        if "session" not in _PT_SESSIONS:
            _PT_SESSIONS["session"] = PromptSession(
                history=FileHistory(str(_config.HISTORY_FILE)),
                completer=_CherieSlashCompleter(),
                complete_while_typing=True,
                reserve_space_for_menu=0,
            )
        session = _PT_SESSIONS["session"]

        toolbar_bg = theme.get("toolbar_bg", "#1a1b26")
        menu_bg = theme.get("menu_bg", "#1e2030")
        pt_style = PTStyle.from_dict({
            "prompt": f"bold {primary}",
            "bottom-toolbar": f"bg:{toolbar_bg} {muted}",
            "toolbar.model": f"bold {primary}",
            "toolbar.profile": f"bold {accent}",
            "toolbar.ok": f"bold {success}",
            "toolbar.warn": f"bold {warn}",
            "completion-menu": f"bg:{menu_bg} #c0caf5",
            "completion-menu.completion.current": f"bg:{primary} #11111b bold",
            "completion-menu.meta.completion": f"bg:{menu_bg} {muted}",
            "completion-menu.meta.completion.current": f"bg:{primary} #11111b",
        })

        def _bottom_toolbar():
            m_short = (config.get("model") or "").split("/")[-1][:28]
            prof = config.get("profile", "default")
            th = config.get("theme", "default")
            stream = "ON" if config.get("stream", False) else "OFF"
            tot = _get_active_context_tokens(tracker, history)
            max_limit = _config.get_model_context_limits(config)["max_limit"]
            limit_label = f"{max_limit // 1000}K" if max_limit >= 1000 and max_limit % 1000 == 0 else f"{max_limit:,}"
            pct = min(100, int((tot / max_limit) * 100)) if tot and max_limit > 0 else 0
            return [
                ("class:toolbar.model", f"  {m_short}"),
                ("class:bottom-toolbar", "  │  profile: "),
                ("class:toolbar.profile", prof),
                ("class:bottom-toolbar", f"  │  theme: {th}  │  stream: "),
                ("class:toolbar.ok" if stream == "ON" else "class:toolbar.warn", stream),
                ("class:bottom-toolbar", f"  │  ctx: {tot:,}/{limit_label} ({pct}%)  │  /help · /settings · Ctrl+C exit  "),
            ]

        raw = session.prompt(
            [("class:prompt", "❯ ")],
            style=pt_style,
            bottom_toolbar=_bottom_toolbar,
        )
        return (raw or "").strip()
    except (KeyboardInterrupt, EOFError):
        raise
    except Exception:
        return get_user_input(build_prompt_string(config))

def get_user_input(prompt_str):
    """
    Reads user input with full support for pasted text blocks.
    Slurps buffered multi-line pastes seamlessly into one cohesive turn.
    """
    first_line = input(prompt_str)
    lines = [first_line]
    while True:
        try:
            r, _, _ = select.select([sys.stdin], [], [], 0.04)
        except Exception:
            break
        if r:
            extra = sys.stdin.readline()
            if extra:
                lines.append(extra.rstrip("\r\n"))
            else:
                break
        else:
            break
    return "\n".join(lines).strip()

def save_readline():
    if readline is None:
        return
    try:
        _config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(str(_config.HISTORY_FILE))
    except Exception:
        pass

def show_models(current_model, config=None, query=None, show_all=False):
    from . import api
    cfg = config or _config.load_config()
    theme = get_theme(cfg)
    all_models = api.fetch_nvidia_models(cfg)
    total_avail = len(all_models) if all_models else 30

    if show_all or query:
        filter_str = f" matching '{query}'" if query else ""
        table = Table(
            title=f"Available Models ({total_avail} Total{filter_str})",
            border_style=theme["primary"],
            box=box.ROUNDED,
            expand=True,
        )
        table.add_column("#", style=theme["primary"], justify="right", no_wrap=True)
        table.add_column("Model ID", style="bold white", overflow="fold")
        table.add_column("Category", style=theme["accent"], no_wrap=True)
        table.add_column("Status", style=f"bold {theme['success']}", justify="center", no_wrap=True)

        displayed = 0
        for i, m_id in enumerate(all_models, 1):
            if query and query.lower() not in m_id.lower():
                continue
            displayed += 1
            info = api.classify_model_dynamically(m_id)
            is_active = (m_id == current_model)
            status = "[ACTIVE]" if is_active else "ready"
            style_row = f"bold {theme['primary']}" if is_active else None
            table.add_row(str(i), m_id, info["category"], status, style=style_row)

        console.print(table)
        console.print(f"[dim]Showing {displayed} of {total_avail} live models. Switch via 'model <ID_or_keyword>'.[/dim]\n")
        return

    # Dynamic Placed View: Placed based on their OK status!
    placed = api.get_dynamic_placed_models(cfg)
    table = Table(
        title="Dynamic Models (Ranked by Live Health / OK Status)",
        border_style=theme["primary"],
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("#", style=theme["primary"], justify="right", no_wrap=True)
    table.add_column("Model ID", style="bold white", overflow="fold")
    table.add_column("Category", style=theme["accent"], no_wrap=True)
    table.add_column("Live Status", justify="center", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)

    for i, m in enumerate(placed, 1):
        is_active = (m["id"] == current_model)
        active_mark = f" [bold {theme['success']}](Active)[/]" if is_active else ""
        name_display = f"{m['id']}{active_mark}"

        if m["status"] == "OK":
            status_badge = f"[bold {theme['success']}]ONLINE [OK][/]"
            latency_str = f"[{theme['success']}]{m['latency_ms']}ms[/{theme['success']}]"
        elif m["status"] == "SLOW":
            status_badge = f"[bold {theme['warn']}]SLOW[/]"
            latency_str = f"[{theme['warn']}]{m['latency_ms']}ms[/{theme['warn']}]"
        else:
            status_badge = f"[bold {theme['error']}]DOWN[/]"
            latency_str = f"[{theme['error']}]{m.get('error') or 'Error'}[/{theme['error']}]"

        table.add_row(str(i), name_display, m["category"], status_badge, latency_str)

    console.print(table)
    console.print(
        f"[dim]Models are categorized and ranked by live health ([OK] at top). "
        f"Type [bold {theme['primary']}]models all[/] to see all {total_avail} models, or [bold {theme['primary']}]ping[/] to re-probe.[/dim]\n"
    )

def show_models_ping(config):
    """Probes live health across fleet and places verified OK models at the top."""
    theme = get_theme(config)
    console.print()
    from . import api
    with console.status(f"[bold {theme['primary']}]Probing live health across endpoint models...[/]", spinner="dots"):
        placed = api.get_dynamic_placed_models(config, force_probe=True)

    table = Table(
        title="Fleet Dynamic Health Matrix (Ranked by OK Status)",
        border_style=theme["primary"],
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("#", style=theme["primary"], justify="right", no_wrap=True)
    table.add_column("Model ID", style="bold white", overflow="fold")
    table.add_column("Category", style=theme["accent"], no_wrap=True)
    table.add_column("Live Status", justify="center", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)

    for i, m in enumerate(placed, 1):
        is_active = (m["id"] == config.get("model"))
        active_mark = f" [bold {theme['success']}](Active)[/]" if is_active else ""
        name_display = f"{m['id']}{active_mark}"

        if m["status"] == "OK":
            status_badge = f"[bold {theme['success']}]ONLINE [OK][/]"
            latency_str = f"[{theme['success']}]{m['latency_ms']}ms[/{theme['success']}]"
        elif m["status"] == "SLOW":
            status_badge = f"[bold {theme['warn']}]DEGRADED[/]"
            latency_str = f"[{theme['warn']}]{m['latency_ms']}ms[/{theme['warn']}]"
        else:
            status_badge = f"[bold {theme['error']}]OUTAGE / DOWN[/]"
            latency_str = f"[{theme['error']}]{m.get('error') or 'Error'}[/{theme['error']}]"

        table.add_row(str(i), name_display, m["category"], status_badge, latency_str)

    console.print(table)
    console.print("[dim]Tip: Models ranked by live OK health. Automatic failover pivots to the fastest healthy model on outage.[/dim]\n")

def show_specialists(config=None):
    from . import api
    cfg = config or _config.load_config()
    theme = get_theme(cfg)
    roster = api.get_dynamic_specialist_roster(cfg)
    table = Table(
        title="Dynamic Specialist Fleet (Bound to Live OK Models)",
        border_style=theme["primary"],
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("Role Key", style=theme["primary"], no_wrap=True)
    table.add_column("Specialist Capability", style="bold white", no_wrap=True)
    table.add_column("Active Model ID & Tier", style="white", overflow="fold")

    for role, spec in roster.items():
        table.add_row(role, spec["title"], f"{spec['model']} ({spec['tier']})")

    console.print(table)
    console.print("[dim]Cherie autonomously delegates to these live specialists via 'consult_specialist'.[/dim]")

def interactive_model_picker(catalog_or_config, current_model=None):
    """Interactive arrow-key model selector using Up/Down arrows and Enter."""
    from . import api
    if isinstance(catalog_or_config, dict):
        cfg = catalog_or_config
        models_catalog = api.get_dynamic_catalog(cfg)
        curr = current_model or cfg.get("model", "")
    else:
        models_catalog = catalog_or_config
        curr = current_model
        cfg = _config.load_config()

    if not sys.stdin.isatty():
        show_models(curr, cfg)
        return curr

    selected_idx = 0
    for i, (_, m_id, _) in enumerate(models_catalog):
        if m_id == curr:
            selected_idx = i
            break

    total = len(models_catalog)
    fd = sys.stdin.fileno() if hasattr(sys.stdin, "fileno") else None

    def erase_lines(n):
        if n <= 0:
            return
        sys.stdout.write(f"\r\033[{n}A")
        for _ in range(n):
            sys.stdout.write("\r\033[K\n")
        sys.stdout.write(f"\r\033[{n}A")
        sys.stdout.flush()

    def _ansi_rgb(hex_c, bold=False):
        r, g, b = _hex_to_rgb(hex_c)
        return f"\033[{'1;' if bold else ''}38;2;{r};{g};{b}m"

    def draw(idx, first_time=False):
        theme = get_theme(cfg)
        c_pri = _ansi_rgb(theme["primary"], bold=True)
        c_ok = _ansi_rgb(theme["success"], bold=True)
        c_dim = "\033[2m"
        c_rst = "\033[0m"
        box_w = 82
        if not first_time:
            sys.stdout.write(f"\r\033[{total + 4}A")
        out = []
        hdr = f" Select Model ({total}) — ↑/↓ navigate · Enter select · Esc cancel "
        pad = max(0, box_w - len(hdr) - 2)
        out.append(f"\r\033[K{c_pri}╭─{hdr}{'─' * pad}╮{c_rst}")
        for i, (num, m_id, desc) in enumerate(models_catalog):
            is_active = (m_id == curr)
            active_marker = " ●" if is_active else ""
            short_id = m_id if len(m_id) <= 38 else m_id[:35] + "..."
            short_desc = desc[:30]
            row_txt = f"[{num:>2}] {short_id:<39} {short_desc:<30}{active_marker:<2}"
            row_txt = row_txt[:box_w - 6]
            if i == idx:
                out.append(f"\r\033[K{c_pri}│{c_rst} \033[48;5;237m{c_ok}❯ {row_txt:<{box_w-5}}{c_rst} {c_pri}│{c_rst}")
            else:
                out.append(f"\r\033[K{c_pri}│{c_rst}   {c_dim}{row_txt:<{box_w-5}}{c_rst} {c_pri}│{c_rst}")
        ftr = " Tip: Press number key or j/k to jump "
        fpad = max(0, box_w - len(ftr) - 2)
        out.append(f"\r\033[K{c_pri}╰─{ftr}{'─' * fpad}╯{c_rst}")
        sys.stdout.write("\r\n".join(out) + "\r\n")
        sys.stdout.flush()

    frame_lines = total + 2
    try:
        with _cbreak_terminal(fd):
            sys.stdout.write("\033[?25l")  # Hide cursor
            draw(selected_idx, first_time=True)

            while True:
                key = read_key(raw_fd=fd)
                if not key:
                    erase_lines(frame_lines)
                    return curr
                if key == '\x1b[A':  # Up arrow
                    selected_idx = (selected_idx - 1) % total
                    draw(selected_idx)
                elif key == '\x1b[B':  # Down arrow
                    selected_idx = (selected_idx + 1) % total
                    draw(selected_idx)
                elif key == '\x1b':
                    erase_lines(frame_lines)
                    return curr
                elif key in ('k', 'K'):
                    selected_idx = (selected_idx - 1) % total
                    draw(selected_idx)
                elif key in ('j', 'J'):
                    selected_idx = (selected_idx + 1) % total
                    draw(selected_idx)
                elif key in ('\r', '\n'):
                    erase_lines(frame_lines)
                    return models_catalog[selected_idx][1]
                elif key in ('q', 'Q', '\x03'):
                    erase_lines(frame_lines)
                    return curr
                elif key in "123456789":
                    for i, (num, m_id, _) in enumerate(models_catalog):
                        if num == key:
                            erase_lines(frame_lines)
                            return m_id
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()

def show_account(config, tracker=None):
    api_key = config.get("api_key", "")
    masked_key = api_key[:7] + "..." + api_key[-4:] if len(api_key) > 12 else "[CONFIGURED]"
    email = config.get("account_email") or "Configured via config.json"
    org = config.get("organization") or "NVIDIA Build"
    rate_limit = config.get("rate_limit") or "Up to 40 RPM"
    plan = config.get("plan") or "NVIDIA Build Serverless"
    from . import api
    rpm_used, rpm_max = api.NVIDIA_RATE_LIMITER.get_status()

    usage_lines = ""
    if tracker:
        acc_tot = tracker.account_data.get("total_tokens", 0)
        acc_reqs = tracker.account_data.get("requests", 0)
        proj_tot = tracker.project_data.get("total_tokens", 0)
        proj_reqs = tracker.project_data.get("requests", 0)
        usage_lines = f"""
[bold cyan]Account Tokens:[/bold cyan] [magenta]{acc_tot:,} total[/magenta] [dim]across {acc_reqs} lifetime calls[/dim]
[bold cyan]Project Tokens:[/bold cyan] [green]{proj_tot:,} total[/green] [dim]in this workspace ({proj_reqs} calls)[/dim]"""

    prof = config.get("profile", "default")
    cfg_file = _config.CONFIG_PATH if prof == "default" else _config.CONFIG_DIR / f"config_{prof}.json"

    content = f"""[bold cyan]Account:[/bold cyan]        [white]{email}[/white] | [cyan]{org}[/cyan]
[bold cyan]API Key:[/bold cyan]        [green]{masked_key}[/green]
[bold cyan]Plan / Quota:[/bold cyan]   [white]{plan} ({rate_limit})[/white]
[bold cyan]Rate Limiter:[/bold cyan]   [green]{rpm_used}/{rpm_max} reqs in rolling 60s[/green] [dim](Sliding Window Pacer Active)[/dim]
[bold cyan]Active Model:[/bold cyan]   [cyan]{config.get('model')}[/cyan]{usage_lines}
[bold cyan]Endpoint:[/bold cyan]       [dim]{config.get('base_url')}[/dim]
[bold cyan]Config File:[/bold cyan]    [dim]{cfg_file}[/dim]"""
    title_str = "[bold cyan]NVIDIA Build Account & Configuration[/bold cyan]" if prof == "default" else f"[bold cyan]Cherie Configuration ({prof} profile)[/bold cyan]"
    console.print(Panel(content, title=title_str, border_style="cyan", padding=(1, 2)))

def show_memory(memory):
    facts = memory.data.get("facts", [])
    tasks = memory.data.get("completed_tasks", [])
    from . import utils
    rule_name, rule_content = utils.detect_repo_rules(memory.workspace)
    test_runner = utils.detect_test_runner(memory.workspace)

    body = []
    body.append(f"[bold cyan]Workspace:[/bold cyan] {memory.workspace}")
    body.append(f"[bold cyan]Storage File:[/bold cyan] [yellow].cherie/memory.json[/yellow] [dim](100% private to this project)[/dim]")
    if rule_name:
        body.append(f"[bold cyan]Repo Rules File:[/bold cyan] [green]{rule_name}[/green] [dim](Auto-loaded as project guidelines)[/dim]")
    if test_runner:
        body.append(f"[bold cyan]Detected Test Suite:[/bold cyan] [green]{test_runner}[/green]")
    body.append("")

    if facts:
        body.append("[bold cyan]Remembered Project Facts & Rules:[/bold cyan]")
        for i, f in enumerate(facts, 1):
            fact_str = (f.get("summary") or f.get("fact") or str(f)) if isinstance(f, dict) else str(f)
            # Escape Rich markup in fact content
            fact_str = fact_str.replace("[", r"\[").replace("]", r"\]")
            body.append(f"  [cyan]{i:2d}.[/cyan] {fact_str}")
    else:
        body.append("[dim]No custom facts recorded. Add via: [bold]remember <fact>[/bold][/dim]")
        
    if tasks:
        body.append("\n[bold green]Recent Completed Tasks:[/bold green]")
        for t in tasks[-5:]:
            ts = t.get("timestamp", "") if isinstance(t, dict) else ""
            summary = (t.get("summary") or str(t)) if isinstance(t, dict) else str(t)
            # Escape Rich markup in summary
            summary = summary.replace("[", r"\[").replace("]", r"\]")
            ts_label = f"[dim]{ts}[/dim] " if ts else ""
            body.append(f"  - {ts_label}{summary}")

    # Display SIM lessons
    sim_lessons = memory.data.get("sim_lessons", [])
    if sim_lessons:
        body.append("\n[bold magenta]Self-Improvement Lessons (SIM):[/bold magenta]")
        for i, lesson in enumerate(sim_lessons[-5:], 1):
            trigger = lesson.get("trigger", "").replace("[", r"\[").replace("]", r"\]")
            mistake = lesson.get("mistake_or_issue", "").replace("[", r"\[").replace("]", r"\]")
            rule = lesson.get("correction_rule", "").replace("[", r"\[").replace("]", r"\]")
            ts = lesson.get("timestamp", "")
            ts_label = f"[dim]{ts}[/dim] " if ts else ""
            body.append(f"  [cyan]{i:2d}.[/cyan] {ts_label}[yellow]Trigger:[/yellow] {trigger}")
            body.append(f"       [red]Mistake:[/red] {mistake}")
            body.append(f"       [green]Rule:[/green] {rule}")
            
    console.print(Panel("\n".join(body), title="[bold cyan]Project-Local Private Memory[/bold cyan]", border_style="cyan", padding=(1, 2)))

# =====================================================================
# Interactive Settings Menu (Arrow Navigation)
# =====================================================================
SETTINGS_OPTIONS = [
    ("S", "stream",                  "Toggle Streaming Output",    "Real-time token-by-token display"),
    ("T", "theme",                   "Switch UI Theme",            "Cycle: default, dracula, nord, github, monokai, solarized"),
    ("M", "compact_mode",            "Toggle Compact Mode",       "Minimal output, hide banner panels"),
    ("C", "confirm_commands",        "Confirm Shell Commands",     "Ask before running shell commands"),
    ("O", "allow_outside_workspace", "Allow Outside Workspace",   "Allow file ops outside workspace"),
    ("U", "unlimited_commands",      "Unlimited Commands",        "Skip 50-command session pause"),
    ("N", "user_name",               "Set Your Name",              "Change display name in banner"),
    ("0", "exit",                    "Return to Prompt",           "Close settings menu"),
]
_BOOL_SETTING_KEYS = ("stream", "compact_mode", "confirm_commands", "allow_outside_workspace", "unlimited_commands")

@contextlib.contextmanager
def _cbreak_terminal(fd=None):
    """Put stdin in cbreak mode on Unix if termios/tty are available; no-op on Windows."""
    if not (_HAS_TERMIOS and fd is not None):
        yield
        return
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def read_key(raw_fd=None):
    """Read a single keypress cross-platform (termios on Unix, msvcrt.getch on Windows)."""
    if msvcrt is not None and not _HAS_TERMIOS:
        raw_b = msvcrt.getch()
        if raw_b in (b"\x00", b"\xe0"):
            ext = msvcrt.getch()
            arrow_map = {b"H": "\x1b[A", b"P": "\x1b[B", b"M": "\x1b[C", b"K": "\x1b[D"}
            return arrow_map.get(ext, "")
        return raw_b.decode("latin1", errors="replace")

    if not _HAS_TERMIOS:
        return sys.stdin.read(1)

    fd = raw_fd if raw_fd is not None else sys.stdin.fileno()
    with _cbreak_terminal(None if raw_fd is not None else fd):
        b1 = os.read(fd, 1)
        if not b1:
            return ''
        ch1 = b1.decode("latin1", errors="replace")
        if ch1 == '\x1b':
            r, _, _ = select.select([fd], [], [], 0.05)
            if r:
                ch2 = os.read(fd, 1).decode("latin1", errors="replace")
                if ch2 == '[':
                    ch3 = os.read(fd, 1).decode("latin1", errors="replace")
                    return '\x1b[' + ch3
            return '\x1b'
        return ch1


def interactive_settings_picker(config, memory, checkpoint_mgr, tracker, subagent_mgr):
    if not sys.stdin.isatty():
        show_help()
        return

    fd = sys.stdin.fileno() if hasattr(sys.stdin, "fileno") else None

    def erase_lines(n):
        if n <= 0:
            return
        sys.stdout.write(f"\r\033[{n}A")
        for _ in range(n):
            sys.stdout.write("\r\033[K\n")
        sys.stdout.write(f"\r\033[{n}A")
        sys.stdout.flush()

    view = "main"  # "main" or "model"
    main_selected_idx = 0
    main_total = len(SETTINGS_OPTIONS)

    from . import api, utils
    model_options = api.get_dynamic_catalog(config) + [("0", "back", "Return to Settings Menu")]
    model_total = len(model_options)
    model_selected_idx = 0
    for i, (_, m_id, _) in enumerate(model_options[:-1]):
        if m_id == config.get("model"):
            model_selected_idx = i
            break

    rendered_lines = 0
    initial_theme = config.get("theme", "default")
    initial_compact = config.get("compact_mode", False)

    def _ansi_rgb(hex_c, bold=False):
        r, g, b = _hex_to_rgb(hex_c)
        return f"\033[{'1;' if bold else ''}38;2;{r};{g};{b}m"

    def _cycle_theme_live():
        themes_list = list(THEMES.keys())
        current = config.get("theme", "default")
        try:
            next_theme = themes_list[(themes_list.index(current) + 1) % len(themes_list)]
        except ValueError:
            next_theme = themes_list[0]
        config["theme"] = next_theme
        _config.save_config(config, config.get("profile"))

    def draw_main(idx):
        nonlocal rendered_lines
        theme = get_theme(config)
        c_pri = _ansi_rgb(theme["primary"], bold=True)
        c_ok = _ansi_rgb(theme["success"], bold=True)
        c_acc = _ansi_rgb(theme["accent"], bold=True)
        c_dim = "\033[2m"
        c_rst = "\033[0m"
        box_w = 88

        if rendered_lines > 0:
            sys.stdout.write(f"\r\033[{rendered_lines}A")
        out = []
        hdr = f" Cherie Settings (Theme: {config.get('theme', 'default')}) — ↑/↓ move · Enter toggle · Esc close "
        pad = max(0, box_w - len(hdr) - 2)
        out.append(f"\r\033[K{c_pri}╭─{hdr}{'─' * pad}╮{c_rst}")

        def get_setting_val(k):
            if k == "stream":
                return f"[{ 'ON' if config.get('stream', False) else 'OFF' }]"
            elif k == "theme":
                return f"[{config.get('theme', 'default')}]"
            elif k == "compact_mode":
                return f"[{ 'ON' if config.get('compact_mode', False) else 'OFF' }]"
            elif k == "confirm_commands":
                return f"[{ 'ON' if config.get('confirm_commands', True) else 'OFF' }]"
            elif k == "allow_outside_workspace":
                return f"[{ 'ON' if config.get('allow_outside_workspace', False) else 'OFF' }]"
            elif k == "unlimited_commands":
                return f"[{ 'ON' if config.get('unlimited_commands', False) else 'OFF' }]"
            elif k == "user_name":
                return f"[{config.get('user_name') or 'Developer'}]"
            return ""

        for i, (num, key, title, desc) in enumerate(SETTINGS_OPTIONS):
            val_badge = get_setting_val(key)
            row_body = f"[{num}] {title:<25} {val_badge:<12} {desc:<40}"[:box_w - 6]
            if i == idx:
                out.append(f"\r\033[K{c_pri}│{c_rst} \033[48;5;237m{c_ok}❯ {row_body:<{box_w-5}}{c_rst} {c_pri}│{c_rst}")
            else:
                out.append(f"\r\033[K{c_pri}│{c_rst}   {c_dim}{row_body:<{box_w-5}}{c_rst} {c_pri}│{c_rst}")
        ftr = " Tip: Press T or Enter on Theme to preview palettes live "
        fpad = max(0, box_w - len(ftr) - 2)
        out.append(f"\r\033[K{c_pri}╰─{ftr}{'─' * fpad}╯{c_rst}")
        sys.stdout.write("\r\n".join(out) + "\r\n")
        sys.stdout.flush()
        rendered_lines = main_total + 2

    def draw_model(idx):
        nonlocal rendered_lines
        theme = get_theme(config)
        c_pri = _ansi_rgb(theme["primary"], bold=True)
        c_ok = _ansi_rgb(theme["success"], bold=True)
        c_dim = "\033[2m"
        c_rst = "\033[0m"
        box_w = 88
        if rendered_lines > 0:
            sys.stdout.write(f"\r\033[{rendered_lines}A")
        out = []
        hdr = " Select Model — ↑/↓ navigate · Enter select · Esc back "
        pad = max(0, box_w - len(hdr) - 2)
        out.append(f"\r\033[K{c_pri}╭─{hdr}{'─' * pad}╮{c_rst}")
        current_m = config.get("model", "")
        for i, (num, m_id, desc) in enumerate(model_options):
            if m_id == "back":
                title = "Return to Settings Menu"
                short_desc = "Go back to main settings"
                marker = ""
            else:
                title = m_id if len(m_id) <= 40 else m_id[:37] + "..."
                short_desc = desc[:28]
                marker = " ●" if m_id == current_m else ""
            row_body = f"[{num:>2}] {title:<41} {short_desc:<29}{marker:<2}"[:box_w - 6]
            if i == idx:
                out.append(f"\r\033[K{c_pri}│{c_rst} \033[48;5;237m{c_ok}❯ {row_body:<{box_w-5}}{c_rst} {c_pri}│{c_rst}")
            else:
                out.append(f"\r\033[K{c_pri}│{c_rst}   {c_dim}{row_body:<{box_w-5}}{c_rst} {c_pri}│{c_rst}")
        ftr = " Live health-ranked models "
        fpad = max(0, box_w - len(ftr) - 2)
        out.append(f"\r\033[K{c_pri}╰─{ftr}{'─' * fpad}╯{c_rst}")
        sys.stdout.write("\r\n".join(out) + "\r\n")
        sys.stdout.flush()
        rendered_lines = model_total + 2

    action_to_run = None
    switched_model_name = None

    try:
        with _cbreak_terminal(fd):
            sys.stdout.write("\033[?25l")
            draw_main(main_selected_idx)

            while True:
                ch1 = read_key(raw_fd=fd)
                if not ch1:
                    break

                if ch1 == '\x1b[A':  # Up arrow
                    if view == "main":
                        main_selected_idx = (main_selected_idx - 1) % main_total
                        draw_main(main_selected_idx)
                    else:
                        model_selected_idx = (model_selected_idx - 1) % model_total
                        draw_model(model_selected_idx)

                elif ch1 == '\x1b[B':  # Down arrow
                    if view == "main":
                        main_selected_idx = (main_selected_idx + 1) % main_total
                        draw_main(main_selected_idx)
                    else:
                        model_selected_idx = (model_selected_idx + 1) % model_total
                        draw_model(model_selected_idx)

                elif ch1 == '\x1b':
                    # Standalone ESC pressed!
                    if view == "model":
                        erase_lines(rendered_lines)
                        rendered_lines = 0
                        view = "main"
                        draw_main(main_selected_idx)
                    else:
                        erase_lines(rendered_lines)
                        rendered_lines = 0
                        break

                elif ch1 in ('k', 'K'):
                    if view == "main":
                        main_selected_idx = (main_selected_idx - 1) % main_total
                        draw_main(main_selected_idx)
                    else:
                        model_selected_idx = (model_selected_idx - 1) % model_total
                        draw_model(model_selected_idx)

                elif ch1 in ('j', 'J'):
                    if view == "main":
                        main_selected_idx = (main_selected_idx + 1) % main_total
                        draw_main(main_selected_idx)
                    else:
                        model_selected_idx = (model_selected_idx + 1) % model_total
                        draw_model(model_selected_idx)

                elif ch1 in ('q', 'Q'):
                    if view == "model":
                        erase_lines(rendered_lines)
                        rendered_lines = 0
                        view = "main"
                        draw_main(main_selected_idx)
                    else:
                        erase_lines(rendered_lines)
                        rendered_lines = 0
                        break

                elif ch1 in ('\r', '\n'):
                    if view == "main":
                        chosen_key = SETTINGS_OPTIONS[main_selected_idx][1]
                        if chosen_key == "model":
                            erase_lines(rendered_lines)
                            rendered_lines = 0
                            view = "model"
                            for mi, m_item in enumerate(model_options):
                                if m_item[1] == config.get("model"):
                                    model_selected_idx = mi
                                    break
                            draw_model(model_selected_idx)
                        elif chosen_key == "theme":
                            _cycle_theme_live()
                            main_selected_idx = 1
                            draw_main(main_selected_idx)
                        elif chosen_key in _BOOL_SETTING_KEYS:
                            if chosen_key == "confirm_commands":
                                config[chosen_key] = not config.get(chosen_key, True)
                            else:
                                config[chosen_key] = not config.get(chosen_key, False)
                            _config.save_config(config, config.get("profile"))
                            draw_main(main_selected_idx)
                        elif chosen_key == "exit":
                            erase_lines(rendered_lines)
                            rendered_lines = 0
                            break
                        else:
                            erase_lines(rendered_lines)
                            rendered_lines = 0
                            action_to_run = chosen_key
                            break
                    else:
                        selected_model = model_options[model_selected_idx][1]
                        if selected_model == "back":
                            erase_lines(rendered_lines)
                            rendered_lines = 0
                            view = "main"
                            draw_main(main_selected_idx)
                        else:
                            config["model"] = selected_model
                            _config.save_config(config)
                            switched_model_name = selected_model
                            erase_lines(rendered_lines)
                            rendered_lines = 0
                            break

                elif ch1 in "0123456789" or ch1.upper() in "TSMCOUN":
                    if view == "main":
                        # Handle both numeric and letter shortcuts
                        target_key = None
                        if ch1 in "0123456789":
                            for i, (num, key, _, _) in enumerate(SETTINGS_OPTIONS):
                                if num == ch1:
                                    target_key = key
                                    break
                        else:
                            # Letter shortcut
                            for i, (num, key, _, _) in enumerate(SETTINGS_OPTIONS):
                                if num.upper() == ch1.upper():
                                    target_key = key
                                    break
                        if target_key:
                            key = target_key
                            if key == "model":
                                erase_lines(rendered_lines)
                                rendered_lines = 0
                                view = "model"
                                for mi, m_item in enumerate(model_options):
                                    if m_item[1] == config.get("model"):
                                        model_selected_idx = mi
                                        break
                                draw_model(model_selected_idx)
                            elif key == "theme":
                                _cycle_theme_live()
                                for idx_opt, (_, ok_key, _, _) in enumerate(SETTINGS_OPTIONS):
                                    if ok_key == "theme":
                                        main_selected_idx = idx_opt
                                        break
                                draw_main(main_selected_idx)
                            elif key in _BOOL_SETTING_KEYS:
                                if key == "confirm_commands":
                                    config[key] = not config.get(key, True)
                                else:
                                    config[key] = not config.get(key, False)
                                _config.save_config(config, config.get("profile"))
                                for idx_opt, (_, ok_key, _, _) in enumerate(SETTINGS_OPTIONS):
                                    if ok_key == key:
                                        main_selected_idx = idx_opt
                                        break
                                draw_main(main_selected_idx)
                            elif key == "exit":
                                erase_lines(rendered_lines)
                                rendered_lines = 0
                                action_to_run = None
                                break
                            else:
                                erase_lines(rendered_lines)
                                rendered_lines = 0
                                action_to_run = key
                                break
                        if action_to_run or (view == "main" and ch1 == "0"):
                            break
                    else:
                        for item in model_options:
                            if item[0] == ch1:
                                if item[1] == "back":
                                    erase_lines(rendered_lines)
                                    rendered_lines = 0
                                    view = "main"
                                    draw_main(main_selected_idx)
                                else:
                                    config["model"] = item[1]
                                    _config.save_config(config)
                                    switched_model_name = item[1]
                                    erase_lines(rendered_lines)
                                    rendered_lines = 0
                                    break
                                break
                        if switched_model_name:
                            break

    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()

    if switched_model_name:
        th = get_theme(config)
        console.print(f"[bold {th['success']}]● Model switched to[/] [white]{switched_model_name}[/white]")
    elif config.get("theme", "default") != initial_theme or config.get("compact_mode", False) != initial_compact:
        th = get_theme(config)
        console.print(f"[bold {th['primary']}]● Theme:[/] [{th['accent']}]{config.get('theme', 'default')}[/] [dim]• Compact: {'ON' if config.get('compact_mode', False) else 'OFF'}[/dim]")
    elif action_to_run == "tokens":
        tracker.show_summary()
    elif action_to_run == "specialists":
        show_specialists()
    elif action_to_run == "subagents":
        subagent_mgr.render_split_view()
    elif action_to_run == "diff":
        checkpoint_mgr.show_session_diff()
    elif action_to_run == "memory":
        show_memory(memory)
    elif action_to_run == "account":
        show_account(config, tracker)
    elif action_to_run == "test":
        runner = utils.detect_test_runner(os.getcwd())
        if runner:
            utils.execute_shell_quick(runner, config=config)
        else:
            console.print("[yellow]No standard test runner detected in this directory.[/yellow]")
    elif action_to_run == "export":
        utils.export_pr_summary(memory, os.getcwd(), tracker=tracker, config=config)
    elif action_to_run == "stream":
        config["stream"] = not config.get("stream", False)
        _config.save_config(config)
        status = "ON" if config["stream"] else "OFF"
        console.print(f"[bold green][OK] Streaming: {status}[/bold green]")
    elif action_to_run == "confirm_commands":
        config["confirm_commands"] = not config.get("confirm_commands", True)
        _config.save_config(config)
        status = "ON" if config["confirm_commands"] else "OFF"
        console.print(f"[bold green][OK] Command Confirmation: {status}[/bold green]")
    elif action_to_run == "allow_outside_workspace":
        config["allow_outside_workspace"] = not config.get("allow_outside_workspace", False)
        _config.save_config(config)
        status = "ON" if config["allow_outside_workspace"] else "OFF"
        console.print(f"[bold green][OK] Outside Workspace Access: {status}[/bold green]")
    elif action_to_run == "unlimited_commands":
        config["unlimited_commands"] = not config.get("unlimited_commands", False)
        _config.save_config(config)
        status = "ON" if config["unlimited_commands"] else "OFF"
        console.print(f"[bold green][OK] Unlimited Commands: {status}[/bold green]")
    elif action_to_run == "theme":
        themes_list = list(THEMES.keys())
        current = config.get("theme", "default")
        try:
            cur_idx = themes_list.index(current)
            next_theme = themes_list[(cur_idx + 1) % len(themes_list)]
        except ValueError:
            next_theme = themes_list[0]
        config["theme"] = next_theme
        _config.save_config(config)
        console.print(f"[bold green][OK] Theme switched to: {next_theme}[/bold green]")
    elif action_to_run == "user_name":
        # Set user name
        console.print(f"[bold cyan]Current name:[/bold cyan] {config.get('user_name') or 'Developer'}")
        console.print("[dim]Enter new name (or press Enter to keep current):[/dim] ", end="")
        new_name = input().strip()
        if new_name:
            config["user_name"] = new_name
            _config.save_config(config)
            console.print(f"[bold green][OK] Name set to: {new_name}[/bold green]")
        else:
            console.print("[dim]Unchanged[/dim]")
    elif action_to_run == "compact_mode":
        config["compact_mode"] = not config.get("compact_mode", False)
        _config.save_config(config)
        status = "ON" if config["compact_mode"] else "OFF"
        console.print(f"[bold green][OK] Compact Mode: {status}[/bold green]")

def get_lexer_for_path(path):
    ext = Path(path).suffix.lower()
    mapping = {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "jsx",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".html": "html",
        ".css": "css",
        ".json": "json",
        ".md": "markdown",
        ".sh": "bash",
        ".yml": "yaml",
        ".yaml": "yaml",
        ".sql": "sql",
        ".rs": "rust",
        ".go": "go",
        ".c": "c",
        ".cpp": "cpp",
        ".kt": "kotlin",
        ".kts": "kotlin",
        ".gradle": "groovy",
        ".java": "java"
    }
    return mapping.get(ext, "text")

def render_diff(old_content, new_content, path):
    diff = list(difflib.unified_diff(
        (old_content or "").splitlines(),
        (new_content or "").splitlines(),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        lineterm=""
    ))
    if not diff:
        return
    formatted_diff = Text()
    max_display = 45
    shown = diff[:max_display]
    for line in shown:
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
    if len(diff) > max_display:
        formatted_diff.append(f"... (+{len(diff) - max_display} more diff lines)\n", style="dim cyan")

    console.print(Panel(
        formatted_diff,
        title=f"[bold cyan]File Changes: {escape(str(path))}[/bold cyan]",
        subtitle="[dim green]Safe checkpoint saved[/dim green]",
        border_style="dim cyan",
        box=box.ROUNDED,
        padding=(0, 1)
    ))

def show_chat_history(history):
    user_turns = [m for m in history if m.get("role") in ("user", "assistant")]
    if not user_turns:
        console.print("[dim cyan]No previous conversation messages in this workspace session.[/dim cyan]")
        return
    table = Table(title="Workspace Conversation History", border_style="cyan")
    table.add_column("#", style="dim", width=4)
    table.add_column("Role", style="bold cyan", width=12)
    table.add_column("Message Preview", style="white")
    idx = 1
    for m in user_turns:
        role = m.get("role", "user").capitalize()
        content = (m.get("content") or "").strip()
        if not content and m.get("tool_calls"):
            tool_names = [tc.get("function", {}).get("name") for tc in m.get("tool_calls", []) if isinstance(tc, dict)]
            content = f"[Tool calls: {', '.join(tool_names)}]" if tool_names else "[Executed tools]"
        first_line = content.splitlines()[0] if content else "(empty)"
        if len(first_line) > 75:
            first_line = first_line[:72] + "..."
        style = "bold green" if role == "User" else "cyan"
        table.add_row(str(idx), f"[{style}]{role}[/{style}]", first_line)
        idx += 1
    console.print(table)
    console.print("[dim]Type [bold cyan]/new chat[/bold cyan] to clear this workspace conversation history.[/dim]")

def show_banner(config, memory, tracker=None):
    theme = get_theme(config)
    email = config.get("account_email") or "Configured"
    org = config.get("organization") or ""
    account_str = f"{email} | {org}" if org else email
    model = config.get("model", "nvidia/nemotron-3-ultra-550b-a55b")
    model_short = model.split("/")[-1]
    facts_count = len(memory.data.get("facts", []))
    lessons_count = len(memory.data.get("sim_lessons", []))
    from . import utils
    rule_name, _ = utils.detect_repo_rules(memory.workspace)
    test_runner = utils.detect_test_runner(memory.workspace)
    user_name = config.get("user_name") or "Developer"
    prof = config.get("profile", "default")
    branch = utils.get_git_branch(memory.workspace)
    git_st = utils.get_git_status(memory.workspace)
    cwd_disp = str(os.getcwd())
    home_str = str(Path.home())
    if cwd_disp.startswith(home_str):
        cwd_disp = "~" + cwd_disp[len(home_str):]

    if config.get("compact_mode", False):
        prof_tag = f":{prof}" if prof != "default" else ""
        console.print(
            f"[bold {theme['primary']}]CHERIE[/] [dim]v{_config.VERSION}[/dim] │ "
            f"[{theme['success']}]{model_short}{prof_tag}[/{theme['success']}] │ "
            f"[{theme['warn']}]{cwd_disp}[/{theme['warn']}]"
        )
        return

    console.print()
    console.print(render_gradient_logo(config), end="")

    git_badge = f" [{theme['warn']}]({branch}{'*' if git_st == 'dirty' else ''})[/{theme['warn']}]" if branch else ""
    prof_line = f"  [{theme['accent']}]profile: {prof}[/{theme['accent']}]" if prof != "default" else ""

    mascot = (
        f"[{theme['accent']}]    ╭─◉_◉─╮[/]\n"
        f"[{theme['accent']}]    │ ▄▄▄ │[/]\n"
        f"[{theme['accent']}]    ╰─┬─┬─╯[/]"
    )
    left_col = (
        f"[bold white]Welcome back, [/][bold {theme['warn']}]{escape(user_name)}[/][bold white]![/]\n\n"
        f"{mascot}\n\n"
        f"[bold {theme['success']}]{escape(model_short)}[/] [dim]• {escape(org or 'API')}[/]{prof_line}\n"
        f"[{theme['primary']}]{escape(cwd_disp)}[/]{git_badge}\n"
        f"[dim]Memory: {facts_count} facts • {lessons_count} SIM • Checkpoints ON[/dim]"
    )

    recent_tasks = memory.data.get("completed_tasks", [])[-2:]
    if recent_tasks:
        recent_lines = []
        for t in reversed(recent_tasks):
            ts = (t.get("timestamp", "") if isinstance(t, dict) else "").split(" ")[-1]
            raw_s = (t.get("summary") if isinstance(t, dict) else str(t)) or ""
            first_line = raw_s.splitlines()[0].lstrip("#* ").strip()[:44]
            recent_lines.append(f"[{theme['muted']}]{ts}[/{theme['muted']}] [white]{escape(first_line)}[/white]")
        recent_block = "\n".join(recent_lines)
    else:
        recent_block = f"[{theme['muted']}]No recent tasks in this workspace[/{theme['muted']}]"

    extras = []
    if rule_name:
        extras.append(f"Rules: {rule_name}")
    if test_runner:
        extras.append(f"Tests: {test_runner}")
    extra_line = f"\n[{theme['success']}]" + " • ".join(extras) + f"[/{theme['success']}]" if extras else ""

    tok_line = ""
    if tracker:
        p_tot = tracker.project_data.get("total_tokens", 0)
        a_tot = tracker.account_data.get("total_tokens", 0)
        tok_line = f"\n[{theme['muted']}]Tokens:[/{theme['muted']}] [{theme['primary']}]Project {p_tot:,}[/{theme['primary']}] [dim]•[/dim] [{theme['accent']}]Account {a_tot:,}[/{theme['accent']}]"

    right_col = (
        f"[bold {theme['primary']}]Tips for getting started[/]\n"
        f"[white]• Ask questions, audit bugs, edit files, or run tests[/white]\n"
        f"[white]• Type [/white][bold {theme['primary']}]/[/][white] for commands ([bold {theme['primary']}]/settings[/], [bold {theme['primary']}]/model[/], [bold {theme['primary']}]/ping[/])[/white]\n"
        f"[white]• [bold {theme['accent']}]/theme[/] to restyle • [bold {theme['accent']}]/fleet[/] for specialists[/white]\n\n"
        f"[bold {theme['primary']}]Recent activity[/]\n"
        f"{recent_block}{extra_line}{tok_line}"
    )

    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(ratio=4)
    grid.add_column(width=1, no_wrap=True)
    grid.add_column(ratio=6)
    div_rows = max(len(left_col.splitlines()), len(right_col.splitlines())) + 1
    divider = "\n".join([f"[{theme['muted']}]│[/]"] * div_rows)
    grid.add_row(left_col, divider, right_col)

    console.print(Panel(
        grid,
        title=f"[bold {theme['primary']}]Cherie CLI[/] [dim]v{_config.VERSION}[/dim]",
        subtitle=f"[dim]{escape(email)} • Theme: {config.get('theme', 'default')}[/dim]",
        border_style=theme["primary"],
        box=box.ROUNDED,
        padding=(1, 2),
    ))

def show_exit_farewell(config):
    theme = get_theme(config)
    user_name = config.get("user_name") or "Developer"
    farewell = (
        f"[bold {theme['primary']}]Thank you for working with Cherie, [/][bold {theme['warn']}]{user_name}[/][bold {theme['primary']}]![/]\n\n"
        f"[bold {theme['success']}][OK] Session completed successfully. See you next time![/]"
    )
    console.print(Panel(farewell, border_style=theme["primary"], box=box.ROUNDED, padding=(1, 2)))

def show_help():
    table = Table(title="Cherie Commands & Shortcuts", border_style="cyan")
    table.add_column("Command", style="cyan", no_wrap=True)
    table.add_column("Description", style="white")
    table.add_row("settings / /settings", "Open interactive arrow-key settings navigation menu")
    table.add_row("tokens / usage", "Display live session token consumption, speeds, and cost breakdown")
    table.add_row("diff", "View syntax-highlighted diff of all files modified in this session")
    table.add_row("subagents / agents", "Display split-screen multi-agent execution canvas (Main + Subagents)")
    table.add_row("undo / revert", "Rollback the last file creation or modification cleanly (e.g., undo 3)")
    table.add_row("commit / /commit", "AI-generated git commit message + auto-stage & commit")
    table.add_row("test / tests", "Run the detected project test suite (npm test, pytest, gradle, etc.)")
    table.add_row("export / pr", "Generate a Markdown Pull Request summary of completed work")
    table.add_row("export json", "Export conversation history as JSON")
    table.add_row("clear clipboard", "Delete saved clipboard images from .cherie/clipboard/")
    table.add_row("profile list", "List all available config profiles")
    table.add_row("profile <name>", "Switch to a different config profile")
    table.add_row("theme / /theme <name>", "Switch UI theme (default, dracula, nord, github, monokai, solarized)")
    table.add_row("compact / /compact", "Toggle compact/minimal output mode")
    table.add_row("memory", "View private project memory, rules, and task history")
    table.add_row("remember <fact>", "Record a technical rule or architecture fact for this workspace")
    table.add_row("forget", "Clear local project memory for this workspace")
    table.add_row("models", "List recommended NVIDIA models with active status")
    table.add_row("model", "Open interactive arrow-key selector to switch active model")
    table.add_row("specialists / fleet", "View registered specialist model roster (Bug Hunter, Coder, Architect, etc.)")
    table.add_row("account / quota", "View connected NVIDIA account details and rate limits")
    table.add_row("!<command>", "Run shell command directly (e.g. !git status, !npm run build)")
    table.add_row("ls / pwd / git ...", "Auto-executes common shell inspection commands directly")
    table.add_row("clear", "Clear terminal screen")
    table.add_row("/new chat / new chat", "Clear cross-workspace conversation history and start a fresh session")
    table.add_row("history / /history", "Review recent exchanges in the active persistent conversation")
    table.add_row("paste / /paste", "Smart clipboard paste: auto-detects image vs text (runs Vision AI on images)")
    table.add_row("image / /image [path]", "Inspect screenshot/image from clipboard or path via NVIDIA Vision AI")
    table.add_row("video / /video <path>", "Analyze video streams, HDR, codecs via ffprobe and keyframes via Vision AI")
    table.add_row("ping / health", "Probe live latency & health across NVIDIA fleet (detects outages)")
    table.add_row("reset", "Clear in-session conversation context")
    table.add_row("exit / quit / q", "Exit interactive session")
    table.add_row("<task description>", "Autonomously code, debug, refactor, and verify changes")
    console.print(table)
