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
├── cherie               ← Executable 22-line CLI entry point
├── cherie_core/         ← Modular agent package (11 modules + __init__)
│   ├── __init__.py      ← Lazy exports (VERSION, main)
│   ├── config.py        ← Config, MODEL_CONTEXT_LIMITS, profiles, CLI
│   ├── ui.py            ← 6 themes, Rich/FallbackConsole, cross-platform UI
│   ├── tools.py         ← TOOLS_SCHEMA (23 tools) & tool implementations
│   ├── api.py           ← Rate limiter, TokenTracker, fleet & SSE/REST API
│   ├── grounding.py     ← Bug-report file/symbol/snippet verifier
│   ├── safety.py        ← Workspace sandbox, syntax, plan & live URL gate
│   ├── memory.py        ← Checkpoints (undo), ProjectMemory, sessions
│   ├── agent_loop.py    ← Prompt, agent loop, dev gate, REPL/CLI router
│   ├── subagent.py      ← SubagentManager tracking & split canvas
│   ├── utils.py         ← ContextManager, compaction, git/shell helpers
│   └── mcp_client.py    ← Optional stdio MCP server & tool bridge
├── requirements.txt     ← Python dependencies
├── install.sh           ← Linux/macOS installer
├── install.bat          ← Windows installer
└── tests/               ← Unit & E2E test suite
```

**Runtime state** (created automatically):

```
~/.config/cherie/
├── config.json                ← API key, model, theme, limits, MCP
├── history                    ← Persistent prompt input history
└── active_conversation.json   ← Active cross-turn conversation state

<your-repo>/.cherie/           ← Auto-gitignored workspace state
├── memory.json                ← Project facts, SIM lessons & history
├── checkpoints/               ← Pre-edit file snapshots for `undo`
├── sessions/                  ← Saved workspace chat sessions
├── exports/                   ← Full JSON exports offered on truncate
├── command_log.jsonl          ← Audit log of commands & exit codes
└── clipboard/                 ← Cached clipboard images
```

---

## Architecture — Modules & Data Flow

```mermaid
flowchart TD
    Entry["cherie (22-line CLI)"] --> Main["agent_loop.py (main / REPL & CLI router)"]
    Main <--> UI["ui.py (6 themes, Rich / FallbackConsole, pickers)"]
    Main --> Cfg["config.py (config.json, profiles, context limits)"]
    Main --> Mem["memory.py (ProjectMemory, CheckpointManager, ChatSessionManager)"]
    Main --> MCPInit["mcp_client.py (MCPManager stdio servers)"]

    Main -- "User Task" --> Loop["run_agent_loop (agent_loop.py)"]
    Loop --> Ctx["utils.py (ContextManager: 3-tier compaction + protocol guard)"]
    Ctx --> API["api.py (SlidingWindowRateLimiter 38 RPM + TokenTracker + Fleet)"]

    API -- "stream=true (SSE)" --> Stream["call_nvidia_api_stream + Live Markdown"]
    Stream -- "Error / stream=false" --> REST["call_nvidia_api (JSON + 429 failover)"]
    Stream --> Out{"Model Output"}
    REST --> Out

    Out -- "tool_calls / XML tool_call" --> Exec{"Tool Router"}
    Exec -- "Read-only batch" --> Par["Parallel Executor (tools.py)"]
    Exec -- "Write / Edit / Shell" --> Seq["Sequential Executor + Checkpoints"]
    Exec -- "mcp__server__tool" --> MCPCall["MCPManager.call_tool (mcp_client.py)"]
    Exec -- "consult_specialist" --> Spec["Specialist Mini-Loop (max 3 rounds) -> subagent.py"]

    Par --> Loop
    Seq --> Gates["Pre-Write / Pre-Finish Gates"]
    MCPCall --> Loop
    Spec --> Loop

    Out -- "Reply / finish_task" --> Gates
    Gates --> Safe["safety.py (workspace sandbox, syntax, plan + live HEAD URL checks)"]
    Gates --> Grd["grounding.py (file, AST symbol & verbatim snippet checks)"]
    Gates --> Dev["Dev Verification Gate (requires exit-0 run_command after edits)"]
    Safe --> Mem
    Grd --> Done["Final Markdown Output + Session Save"]
    Dev --> Done
```

<details>
<summary>Plain-text ASCII data-flow diagram (terminal-friendly)</summary>

```text
[cherie (22-line entry)] -> [agent_loop.py (main)] <-> [ui.py]
                                  |
     +----------------------------+----------------------------+
     v                            v                            v
[config.py]                  [memory.py]                  [utils.py]
 config / profiles            checkpoints / sessions       ContextManager
                                  |
                                  v
                             [api.py]
         38 RPM limiter · TokenTracker · Fleet · SSE / JSON
                                  |
                                  v
         Model Output (text / reasoning / tool_calls)
            |                                     |
            v                                     v
   [tools.py] + [mcp_client.py]          Verification Gates
   - parallel read-only batches          - safety.py  (sandbox, syntax, URLs)
   - budget-capped tool output           - grounding.py (bug-report evidence)
   - consult_specialist (<=3 rds)        - dev gate   (run_command exit 0)
     -> [subagent.py]
```

</details>

### Key Architectural Subsystems

1. **Interactive Terminal UI & Cross-Platform Input (`ui.py`)**
   - 6 coordinated themes (`default`, `dracula`, `nord`, `github`, `monokai`, `solarized`) across the banner, diffs, live Markdown, and `prompt_toolkit` toolbar/menus.
   - Graceful `FallbackConsole` when `rich` is missing, plus Windows fallbacks (`pyreadline3`, `msvcrt.getch()`) when `readline`/`termios`/`tty` are unavailable.
2. **Context Budget, Compaction & Session Persistence (`utils.py`, `memory.py`, `tools.py`)**
   - `ContextManager` selects per-model `soft_limit`, `hard_limit`, and `max_limit` thresholds from `MODEL_CONTEXT_LIMITS` and compacts history without splitting tool-call turns.
   - `agent_loop.py` passes `remaining_budget_chars` to `read_file`, `run_command`, `fetch_url`, and `web_search` to prevent single outputs from overflowing context.
   - `CheckpointManager` saves pre-edit/delete/move snapshots for `undo [N]` and `diff`; `ChatSessionManager` trims history at `max_session_messages` (default `80`) with a console warning and `.cherie/exports/` backup prompt.
3. **Resilient Inference, Rate Protection & Fleet Routing (`api.py`)**
   - Dynamically discovers `/models` per endpoint, probes health/latency, routes specialist tiers, enforces a 38 RPM sliding window + 429 cooldowns, tracks session/project/account tokens (`TokenTracker`), and falls back from SSE streaming to JSON REST on stream failure.
4. **Tool Execution, Specialist Mini-Loop & MCP Bridge (`tools.py`, `agent_loop.py`, `mcp_client.py`, `subagent.py`)**
   - Executes consecutive read-only tool calls in parallel and mutating/shell/interactive calls sequentially, with a 50-command confirmation threshold, dangerous-prefix blocklist, and `.cherie/command_log.jsonl` audit log.
   - `consult_specialist` runs up to 3 read-only tool rounds (`read_file`, `list_directory`, `search_files`, `find_files`, `web_search`) and records metrics in `SubagentManager`.
   - `MCPManager` connects stdio MCP servers from `config.json` (`mcp_servers`) and exposes their tools as `mcp__<server>__<tool>`.
5. **Three-Layer Verification Gates (`safety.py`, `grounding.py`, `agent_loop.py`)**
   - **Safety Gate (`safety.py`)**: Enforces workspace confinement, file syntax validation, plan safety rules (`ufw`/port bindings), and proactive live HTTP `HEAD` checks (`verify_urls_live`) on external `https://` URLs.
   - **Grounding Gate (`grounding.py`)**: Blocks bug reports unless cited files, symbols, and code snippets match workspace source verbatim.
   - **Dev Verification Gate (`agent_loop.py`)**: Requires a passing verification `run_command` after code/config edits before task completion.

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
