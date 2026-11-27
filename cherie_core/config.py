"""Configuration, paths, profile management, and CLI argument parsing for Cherie."""

import argparse
import getpass
import json
import os
from pathlib import Path
from typing import Optional

from rich.panel import Panel

# Global workspace root - defaults to current working directory
WORKSPACE_ROOT = os.getcwd()

VERSION = "2.1.0"

COST_PER_1M_TOKENS = {
    "nvidia/nemotron-3-ultra-550b-a55b": {"input": 3.50, "output": 3.50},
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": {"input": 0.40, "output": 0.80},
    "nvidia/nemotron-3.5-bolt-e4b": {"input": 0.10, "output": 0.10},
    "nvidia/nemotron-3.5-super-vl-120b-a12b": {"input": 1.00, "output": 1.00},
    "_default": {"input": 1.00, "output": 1.00}
}

CONFIG_DIR = Path.home() / ".config" / "cherie"
CONFIG_PATH = CONFIG_DIR / "config.json"
LEGACY_CONFIG_PATH = Path.home() / ".config" / "nv-coder" / "config.json"
HISTORY_FILE = CONFIG_DIR / "history"
SESSION_FILE = CONFIG_DIR / "active_conversation.json"

DEFAULT_CONFIG = {
    "api_key": "",
    "model": "nvidia/nemotron-3-ultra-550b-a55b",
    "base_url": "https://integrate.api.nvidia.com/v1",
    "user_name": "",
    "show_thinking": True,
    "stream": False,
    "confirm_commands": True,
    "allow_outside_workspace": False,
    "theme": "default",
    "compact_mode": False,
    "mcp_servers": {}
}

def list_profiles():
    """Scans CONFIG_DIR for all available config profiles."""
    profiles = {"default"}
    for f in CONFIG_DIR.glob("config_*.json"):
        profile_name = f.name.replace("config_", "").replace(".json", "")
        profiles.add(profile_name)
    return sorted(list(profiles))

def load_config(profile=None):
    """Loads configuration, optionally from a specific profile."""
    if profile is None or profile == "default":
        path = CONFIG_PATH
    else:
        path = CONFIG_DIR / f"config_{profile}.json"
    
    cfg = dict(DEFAULT_CONFIG)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    elif profile is None and LEGACY_CONFIG_PATH.exists():
        try:
            with open(LEGACY_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass

    if os.getenv("NVIDIA_API_KEY"):
        cfg["api_key"] = os.getenv("NVIDIA_API_KEY")

    return cfg

def save_config(cfg, profile=None):
    """Saves configuration, optionally to a specific profile."""
    if profile is None or profile == "default":
        path = CONFIG_PATH
    else:
        path = CONFIG_DIR / f"config_{profile}.json"
    
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception as e:
        from . import ui
        ui.console.print(f"[dim red]Warning: Could not save config: {e}[/dim red]")

def validate_config(config):
    """Validates essential configuration parameters and returns a list of warnings."""
    warnings = []
    if not config.get("base_url", "").startswith("http"):
        warnings.append("base_url does not look like a valid URL")
    if not config.get("model"):
        warnings.append("model is not set")
    return warnings

def ensure_api_key(config):
    if config.get("api_key") and config["api_key"].strip():
        return True

    from . import ui
    ui.console.print()
    ui.console.print(Panel(
        "[bold yellow]NVIDIA API Key Required[/bold yellow]\n\n"
        "No API key detected in environment (NVIDIA_API_KEY) or config file.\n"
        "Generate a free API key at: [cyan]https://build.nvidia.com[/cyan]\n\n"
        "Enter your key below to save it locally to your profile:",
        title="[bold cyan]Authentication Setup[/bold cyan]",
        border_style="cyan"
    ))

    try:
        entered_key = getpass.getpass("NVIDIA API Key: ").strip()
        if not entered_key:
            ui.console.print("[red]Error: API Key cannot be empty.[/red]")
            return False
        config["api_key"] = entered_key
        save_config(config)
        ui.console.print(f"[green]Key saved to {CONFIG_PATH}[/green]\n")
        return True
    except (KeyboardInterrupt, EOFError):
        ui.console.print("\n[dim]Setup cancelled.[/dim]")
        return False

_CLI_ARGS: Optional[argparse.Namespace] = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cherie: Autonomous Software Engineering Agent (Powered by NVIDIA Build)")
    parser.add_argument("task", nargs="*", help="Task description or query for Cherie")
    parser.add_argument("--model", "-m", help="NVIDIA or custom OpenAI-compatible model to use")
    parser.add_argument("--key", "-k", help="API Key")
    parser.add_argument("--base-url", "-u", help="Custom OpenAI-compatible base URL (e.g. proxy endpoint)")
    parser.add_argument("--image", "-i", help="Inspect an image file or analyze screenshot")
    parser.add_argument("--video", "-v", help="Analyze a video file with ffprobe and Vision keyframes")
    parser.add_argument("--ping", action="store_true", help="Probe live health and response latency across NVIDIA models")
    parser.add_argument("--account", action="store_true", help="Display account details")
    parser.add_argument("--memory", action="store_true", help="Display project-local memory")
    parser.add_argument("--diff", action="store_true", help="View visual diff of modified files")
    parser.add_argument("--undo", action="store_true", help="Revert the last file modification")
    parser.add_argument("--export", action="store_true", help="Export PR summary")
    parser.add_argument("--tokens", action="store_true", help="Show token metrics")
    parser.add_argument("--specialists", "--fleet", action="store_true", help="Display registered specialist models fleet")
    parser.add_argument("--subagents", "--agents", action="store_true", help="Display split multi-agent execution canvas")
    parser.add_argument("--settings", action="store_true", help="Open interactive arrow-key settings menu")
    parser.add_argument("--version", "-V", action="store_true", help="Show Cherie version")
    parser.add_argument("--mcp", action="store_true", help="Show connected MCP servers and their tools")
    parser.add_argument("--profile", "-p", help="Config profile name (e.g. 'work', 'personal') or 'list' to show all profiles")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def set_cli_args(args: Optional[argparse.Namespace]) -> None:
    global _CLI_ARGS
    _CLI_ARGS = args


def get_cli_args() -> Optional[argparse.Namespace]:
    return _CLI_ARGS
