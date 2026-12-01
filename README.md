# Cherie — Autonomous Software Engineering Agent (`v2.1.0`)

> **Personal CLI Coding Agent created by Akashranjan Rajathi**  
> Powered by NVIDIA Build & OpenAI-compatible APIs with modular `cherie_core/` architecture, dynamic fleet routing, live Markdown streaming, grounding & plan safety gates, and checkpoint rollback.

---

## What is Cherie?

Cherie is a Python CLI coding agent built around a **22-line entry point** ([cherie](cherie)) and the modular **[cherie_core/](cherie_core/)** package (**11 modules + `__init__.py`**, ~9,464 lines total) that runs inside any repository and autonomously:

- Reads your codebase, writes/edits/patches/moves/deletes files, and runs verified shell commands (`run_command`, `patch_file`, `move_file`, `delete_file`)
- Interacts mid-task via `ask_user` when critical user-only constraints are missing
- Searches live docs and APIs via `web_search` (`ddgs` with GitHub/StackExchange/Wikipedia fallbacks), `fetch_url`, and `http_request`
- Streams Markdown and reasoning blocks in real time via `rich.live.Live` (and falls back cleanly to plain-text `FallbackConsole` if `rich` is not installed)
- Enforces three verification gates before finishing code or setup tasks:
  - **Grounding Verification (`grounding.py`)**: verifies bug reports against real workspace files, AST/symbol definitions, and verbatim snippets
  - **Plan & Live URL Safety (`safety.py`)**: validates plans/commands (`ufw`/port bindings, `curl | bash` warnings) and performs live `HEAD` checks on unverified `https://` URLs
  - **Development Verification Gate (`agent_loop.py`)**: blocks `finish_task` or final replies after code/config edits until a syntax/test command passes (`exit 0`)
- Delegates read-only investigation or analysis sub-tasks (up to 3 tool-call rounds) to specialist models via `consult_specialist` and tracks invocations in `SubagentManager`
- Analyzes screenshots, clipboard images, and videos (`inspect_image`, `analyze_video` using `ffprobe`/`ffmpeg` + Vision AI)
- Manages long conversations with 3-tier `ContextManager` compaction, per-tool token-budget truncation, `.cherie/` checkpoints (`undo`), SIM lessons (`/learn`), session export (`.cherie/exports/`), and optional MCP servers (`mcp_client.py`)
- Styled with 6 coordinated UI palettes (`default`, `dracula`, `nord`, `github`, `monokai`, `solarized`)

---

## Quick Install

```bash
# Clone or enter the repo
cd cherie-agent

# Install (Linux / macOS — installs requirements.txt & symlinks ~/.local/bin/cherie)
./install.sh                        # prompts for NVIDIA API key if needed
./install.sh nvapi-xxxxxxxxxxxx     # or pass key directly

# Reload shell, then run anywhere
source ~/.bashrc
cherie
```

> **Windows:** Double-click `install.bat` or run it in PowerShell/CMD.

Or export an API key via environment variable:

```bash
export NVIDIA_API_KEY="nvapi-xxxxxxxxxxxxxxxxxxxx"
```

---

## Project Structure

```
cherie-agent/
├── cherie                  ← Executable 22-line CLI entry point
├── cherie_core/            ← Modular agent package (~9,442 lines)
│   ├── __init__.py         ← Lazy package exports (VERSION, main)
│   ├── config.py           ← DEFAULT_CONFIG, MODEL_CONTEXT_LIMITS, profiles, CLI parser
│   ├── ui.py               ← 6 themes, Rich/FallbackConsole UI, pickers, diff preview, cross-platform input
│   ├── tools.py            ← TOOLS_SCHEMA (23 tools) + file/search/web/shell/media tool implementations
│   ├── api.py              ← Rate limiter, TokenTracker, dynamic model fleet discovery, SSE & REST clients
│   ├── grounding.py        ← Bug-report file/symbol/snippet grounding verifier
│   ├── safety.py           ← Workspace path sandbox, syntax checks, live URL & plan command verifier
│   ├── memory.py           ← CheckpointManager (undo/diff), ProjectMemory (.cherie/), ChatSessionManager
│   ├── agent_loop.py       ← System prompt, run_agent_loop(), parallel tool execution, dev gate & REPL router
│   ├── subagent.py         ← SubagentManager tracking & split-screen multi-agent canvas
│   ├── utils.py            ← ContextManager, message compaction/sanitization, XML tool parser, commit/shell helpers
│   └── mcp_client.py       ← Optional stdio/SSE Model Context Protocol client & tool bridge
├── requirements.txt        ← Python dependencies
├── install.sh              ← Linux/macOS installer (symlinks cherie & cherie-code)
├── install.bat             ← Windows installer
└── tests/                  ← Unit & end-to-end test suite
```

**Runtime state** (created automatically):

```
~/.config/cherie/
├── config.json                  ← API key, model, theme, timeouts, session & MCP settings
├── history                      ← Persistent prompt input history
└── active_conversation.json     ← Active cross-turn state

<your-repo>/.cherie/             ← Auto-gitignored workspace state
├── memory.json                  ← Project facts, SIM lessons, tech stack & task history
├── checkpoints/                 ← Pre-edit file snapshots for `undo`
├── sessions/                    ← Saved workspace chat sessions
├── exports/                     ← Full-session JSON backups offered before truncation
├── command_log.jsonl            ← Audit log of executed shell commands and exit codes
└── clipboard/                   ← Cached clipboard images
```

---

## Architecture — Modules & Data Flow

```
  [cherie (22-line entry point)]
               │
               ▼
  [cherie_core/agent_loop.py] ◄─── CLI flags & REPL commands ───► [cherie_core/ui.py]
    │   (main / run_agent_loop)                                      (6 themes, Live/FallbackConsole,
    │                                                                 pickers, prompt_toolkit/readline)
    ├──► [config.py]    Load ~/.config/cherie/config.json, profiles, MODEL_CONTEXT_LIMITS
    ├──► [memory.py]    ProjectMemory, CheckpointManager, ChatSessionManager
    ├──► [utils.py]     ContextManager (soft/hard/max compaction), sanitize_protocol_messages
    │
    ├──► [api.py]       SlidingWindowRateLimiter (38 RPM) + TokenTracker + Dynamic Model Fleet
    │        │          call_nvidia_api_stream (SSE) / call_nvidia_api (JSON)
    │        ▼
    │    Model Output (text / <think> / tool_calls / XML <tool_call>)
    │        │
    │        ├──► [tools.py] (+ [mcp_client.py])
    │        │      23 built-in tools (parallel read-only batches or sequential writes)
    │        │      Budget-capped outputs · ddgs web_search · 50-cmd limit + blocklist + audit log
    │        │      ├──► ask_user / inspect_image / analyze_video
    │        │      └──► consult_specialist ──► mini agent loop (read-only tools, <=3 rounds)
    │        │                                      └──► [subagent.py] SubagentManager
    │        │
    │        └──► Verification Gates before write/reply/finish_task:
    │               ├── [safety.py]     resolve_in_workspace, syntax check, verify_urls_live, plan safety
    │               ├── [grounding.py]  verify_bug_report_grounding (files, symbols, verbatim snippets)
    │               └── [agent_loop.py] Dev verification gate (requires passing run_command after edits)
```

---

## Agent Tools (23 Tools in `TOOLS_SCHEMA`)

| Tool | Category | Description |
|---|---|---|
| `list_directory` | Filesystem | List files and directories in a workspace path |
| `read_file` | Filesystem | Read file contents with `start_line` / `max_lines` pagination and context-budget capping |
| `write_file` | Filesystem | Create or overwrite a file (checkpointed & syntax-checked) |
| `edit_file` | Filesystem | Exact search-and-replace edit (`replace_all=false` by default, warns on multiple matches) |
| `patch_file` | Filesystem | Apply a unified diff patch (`git diff` / `diff -u`) to a file (checkpointed) |
| `delete_file` | Filesystem | Delete a file or empty directory cleanly (checkpointed) |
| `move_file` | Filesystem | Move or rename a file or directory within the workspace |
| `search_files` | Discovery | Search workspace files by plain text (`regex=false`) or case-insensitive regex (`regex=true`) |
| `find_files` | Discovery | Locate files or directories across the project by keyword or substring |
| `read_env_file` | Inspection | Read `.env` files (`.env.local`, `.env.example`, etc.) with secret values automatically masked |
| `list_processes` | System | List running processes filtered by listening `port`, `name_filter`, or top CPU usage |
| `run_command` | Execution | Run bash commands with configurable `timeout` (up to 600s), dangerous-prefix blocklist, 50-cmd threshold, audit log, and budget cap |
| `git_log` | Git | Inspect recent commit history for the repository or a specific file |
| `web_search` | Web | Live web search powered by `ddgs` (with fallback backends) for current docs, URLs, and CLI syntax |
| `fetch_url` | Web | Fetch readable text or GitHub Releases assets from HTTP/HTTPS URLs with offset paging and budget capping |
| `http_request` | Web / APIs | Send HTTP `GET`, `POST`, `PUT`, `DELETE`, or `PATCH` requests with custom headers and JSON body |
| `inspect_image` | Multi-Modal | Visually analyze a local image or screenshot via NVIDIA Vision AI |
| `analyze_video` | Multi-Modal | Extract stream/codec/HDR metadata (`ffprobe`) and keyframes (`ffmpeg`) for Vision AI inspection |
| `remember_fact` | Memory | Save a persistent project fact or convention in `.cherie/memory.json` |
| `learn_lesson` | Memory | Store a trigger/mistake/correction rule in Self-Improving Memory (SIM) |
| `consult_specialist` | Fleet | Delegate analysis to a specialist model (`bug_hunter`, `reasoning_engine`, `coding_flagship`, `fast_executor`, `system_architect`) with read-only tools |
| `ask_user` | Interaction | Ask 1–4 clarifying questions mid-task when user-only constraints are needed |
| `finish_task` | Control | Signal verified completion and present the final summary report |

---

## REPL Commands & CLI Flags

All interactive commands support `/` prefixes (e.g. `/help`) and bare aliases (e.g. `help`) inside the REPL:

### Interactive Commands
- **Help & Screen:** `/help` (`help`, `?`, `/commands`, `/shortcuts`), `/clear` (`clear`, `cls`), `/exit` (`exit`, `quit`, `q`)
- **UI & Output:** `/settings` (`settings`), `/theme` (`theme [name]`, `themes`), `/compact` (`compact`, `/minimal`), `/stream` (`stream`), `/think` (`think`)
- **Models, Fleet & Health:** `/model` (`model [<id|alias>]`), `/models` (`models [all|<query>]`), `/ping` (`ping`, `/health`, `/status`), `/specialists` (`/fleet`, `specialist`), `/subagents` (`/agents`, `subagent`), `/account` (`account`, `/quota`, `/api`)
- **Session, History & Profiles:** `/new chat` (`/new`, `/reset`, `new chat`), `/history` (`history`, `/messages`), `/tokens` (`tokens`, `/usage`), `/export` (`export`, `pr`, `summary`), `/export json` (`export json`), `/profile list` | `/profile <name>` (`profile ...`)
- **Memory & Learning:** `/memory` (`memory`), `remember <fact>`, `/forget` (`forget`, `clear memory`), `/learn <trigger> | <mistake> | <correction_rule>` (`learn ...`)
- **Files, Git, Shell & MCP:** `/diff` (`diff`, `git diff`), `/undo [N]` (`undo [N]`, `revert [N]`), `/commit` (`commit`, `git commit`), `/test` (`test`, `tests`), `/mcp` (`mcp`, `mcp servers`), `!<command>` (or auto-detected direct shell commands such as `ls`, `git`, `docker`, `npm`, `cargo`, `pytest`, etc.), `continue` (`cont`, `c`)
- **Clipboard & Media:** `/paste` (`paste [prompt]`), `/image [path]` (`/img [path]`), `/video <path>` (`video <path>`), `/clear clipboard` (`clear clipboard`)

### CLI Flags

```bash
cherie                        # Launch interactive REPL
cherie "fix the login bug"    # Run a task directly
cherie --model bolt           # Start with a specific model/alias
cherie --base-url <url>       # Use custom OpenAI-compatible endpoint
cherie --profile work         # Launch with a named config profile (or 'list')
cherie --image shot.png       # Inspect an image via Vision AI
cherie --video clip.mp4       # Analyze a video via ffprobe + Vision AI
cherie --ping                 # Probe endpoint model latency/health
cherie --account              # Show active account, plan & token totals
cherie --memory               # View project-local memory
cherie --diff                 # Show visual diff of modified files
cherie --undo                 # Revert the last file modification
cherie --export               # Export Markdown PR summary
cherie --tokens               # Show token usage metrics
cherie --specialists          # Display registered specialist fleet (--fleet)
cherie --subagents            # Display split multi-agent canvas (--agents)
cherie --mcp                  # Show connected MCP servers and tools
cherie --settings             # Open settings menu directly
cherie --version              # Print version (-V)
```

---

## Configuration

Stored at `~/.config/cherie/config.json` (profiles stored as `~/.config/cherie/config_<profile>.json`):

| Key | Default | Description |
|---|---|---|
| `api_key` | `""` | NVIDIA `nvapi-...` or OpenAI-compatible API key (overrides/seeded from `NVIDIA_API_KEY`) |
| `model` | `"nvidia/nemotron-3-ultra-550b-a55b"` | Active default model ID |
| `base_url` | `"https://integrate.api.nvidia.com/v1"` | OpenAI-compatible API endpoint URL |
| `user_name` | `""` | Greeting name displayed in the banner and farewell |
| `show_thinking` | `true` | Display model reasoning (`💭 Thinking...`) |
| `stream` | `false` | Real-time humanized Markdown streaming via `rich.live.Live` |
| `confirm_commands` | `true` | Require confirmation before executing shell commands |
| `default_command_timeout` | `180` | Default shell timeout in seconds for `run_command` (capped at `600`) |
| `unlimited_commands` | `false` | Bypass the 50-command per-session confirmation threshold when `true` |
| `allow_outside_workspace` | `false` | Allow file tools outside the active workspace when `true` |
| `theme` | `"default"` | Active theme: `default`, `dracula`, `nord`, `github`, `monokai`, `solarized` |
| `compact_mode` | `false` | Minimal banner and collapsed thinking indicator |
| `max_session_messages` | `80` | Maximum messages persisted per session before truncation warning/export offer |
| `mcp_servers` | `{}` | Map of named MCP server configs (`command`, `args`, `env`, or `url`) |
| `context_limits` | *(per-model map)* | Model-specific `{soft_limit, hard_limit, max_limit, max_messages}` compaction thresholds |

*(Optional `organization` can also be set in `config.json` for banner and `--account` display.)*

---

## Requirements & Testing

- **Python:** `3.10+`
- **API Key:** `NVIDIA_API_KEY` environment variable (or configured in `~/.config/cherie/config.json`)
- **Python packages (`requirements.txt`):**
  - `rich>=13.0.0` — Markdown rendering, live streaming UI, tables, panels, and truecolor themes (optional at runtime via `FallbackConsole`)
  - `prompt_toolkit>=3.0.0` — Slash autocomplete, persistent history, and bottom status toolbar
  - `ddgs>=9.0.0` — Live web search backend for `web_search`
  - `pillow>=9.0.0` — Clipboard image capture and Vision AI preprocessing
  - `mcp>=1.0.0` — Optional MCP client integration
  - `pyreadline3>=3.4.0` — Automatically installed on Windows (`sys_platform == 'win32'`) for readline fallback
- **Optional system tools:** `git` (`diff`, `/commit`, branch badge), `ffmpeg` / `ffprobe` (`analyze_video`, `/video`), `xclip` / `wl-paste` (Linux clipboard `/paste`).

Verify syntax and run the test suite:

```bash
python3 -m py_compile cherie cherie_core/*.py
python3 -m unittest discover -s tests -v
```
