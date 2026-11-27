# Cherie — Autonomous Software Engineering Agent (`v2.1.0`)

> **Personal CLI Coding Agent created by Akashranjan Rajathi**  
> Powered by NVIDIA Build & OpenAI-compatible APIs with dynamic fleet routing, live Markdown streaming, grounding verification, and checkpoint rollback.

---

## What is Cherie?

Cherie is a **single-file Python CLI agent** ([cherie](cherie), ~6,200 lines) that runs inside any repository and autonomously:

- Reads your codebase, writes/edits/patches files, and runs verified terminal commands
- Streams human-readable Markdown and reasoning blocks in real time via `rich.live.Live`
- Verifies bug reports against actual files, symbols, and verbatim snippets via a **Grounding Gate**
- Dynamically discovers, classifies, and routes across your endpoint's available model fleet (with runtime health tracking and failover)
- Analyzes screenshots, clipboard images, and videos (`ffprobe` + Vision AI)
- Protects your workspace with automatic pre-edit **Undo Checkpoints** and project-local memory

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
├── cherie               ← Main executable CLI agent (~6,200 lines)
├── requirements.txt     ← Python dependencies (rich, prompt_toolkit, pillow)
├── install.sh           ← Linux/macOS installer (symlinks cherie & cherie-code)
├── install.bat          ← Windows installer
├── .gitignore           ← Ignores .cherie/, backups, secrets, caches, media
├── README.md            ← Project architecture & reference
└── tests/
    ├── test_dynamic_models.py     ← Dynamic model classification, vision & endpoint isolation tests
    ├── test_grounding_and_loop.py ← Bug-report grounding gate & anti-loop circuit breaker tests
    └── test_streaming.py          ← SSE parser, live Markdown streaming, XML tool hiding & theme tests
```

**Runtime state** (created automatically):

```
~/.config/cherie/
├── config.json                ← API key, model, theme, streaming & safety settings
├── history                    ← Persistent prompt input history
└── active_conversation.json   ← Cross-turn active conversation state

<your-repo>/.cherie/           ← Auto-gitignored workspace state
├── memory.json                ← Project facts, SIM lessons, tech stack & task history
├── checkpoints/               ← Pre-edit file snapshots for `undo`
├── sessions/                  ← Saved workspace chat sessions
└── clipboard/                 ← Clipboard image cache
```

---

## Architecture — How Cherie Works

```mermaid
flowchart TD
    A["Interactive Prompt (prompt_toolkit)\nSlash autocomplete · History · Bottom toolbar"] --> B{Slash / REPL Command\nor Agent Task?}
    B -- Command --> C["REPL Handlers\n/theme · /settings · /model · /ping · /new chat\npaste · image · video · diff · undo · commit"]
    B -- Task --> D["run_agent_loop"]

    D --> E["Context & Safety Prep\nbuild_system_prompt · compact_messages\nsanitize_protocol_messages"]
    E --> F{"stream = true?"}
    F -- Yes --> G["call_nvidia_api_stream (SSE)\nrich.live.Live Markdown rendering\nFilters <think>, <tool_call>, finish_task"]
    G -- "Stream Error" --> H["call_nvidia_api (JSON)\nRetries + 429 cooldown + failover"]
    F -- No --> H

    G --> I{Model Output}
    H --> I
    I -- "No tool calls" --> J["Grounding Gate (if bug report)\nRender Markdown + step metrics"]
    I -- "tool_calls / XML <tool_call>" --> K["Anti-Loop Circuit Breaker\n+ Workspace Path Sandbox"]

    K --> L["21 Agent Tools\nFiles · Patch · Search · Shell · Git Log\nHTTP/URL · Vision/Video · Memory · Specialist"]
    L --> M["Checkpoint Snapshot (on edits)\nAppend tool result → next iteration"]
    M --> D

    H --> N["SlidingWindowRateLimiter\n38 RPM cap · 1.5s spacing · 429 backoff"]
    G --> N
    N --> O["Dynamic Model Fleet & Health Cache\nEndpoint-scoped catalog + runtime demotion"]
```

### Key Architectural Subsystems

1. **Interactive Terminal UI (`THEMES`, `read_interactive_prompt`, `show_banner`)**
   - 6 coordinated palettes (`default`, `dracula`, `nord`, `github`, `monokai`, `solarized`) applied across the banner, diffs, live Markdown output, and `prompt_toolkit` toolbar/completion menu.
   - Zero-gap prompt above a persistent bottom toolbar displaying active model, profile, theme, streaming state, and live context-window usage (`ctx %`).
2. **Humanized Live Streaming (`call_nvidia_api_stream` + `rich.live.Live`)**
   - Parses OpenAI-compatible SSE streams (`reasoning_content`, `content`, incremental `delta.tool_calls`, and final `usage`).
   - Renders Markdown in place while isolating `<think>` / `<|thought|>` reasoning (including compact summary mode) and suppressing raw `<tool_call>` / `finish_task` markers before they flash.
   - Falls back cleanly to `call_nvidia_api` if a stream disconnects.
3. **Grounding Verification Gate (`verify_bug_report_grounding`)**
   - Intercepts bug reports written via `write_file` or `finish_task` / replies.
   - Verifies that cited files actually exist and were read during the session, checks cited symbol names against AST/file symbols, and validates quoted snippets verbatim.
4. **Dynamic Model Routing & Rate Protection (`SlidingWindowRateLimiter` + Fleet Discovery)**
   - Queries `/models` from the configured endpoint, classifies capabilities dynamically (`ultra`, `reasoning`, `bolt`, `vision`, specialist roles), isolates cache files per endpoint, and demotes failing/rate-limited models at runtime.
   - Enforces a 38 RPM sliding window, 1.5s burst spacing, and 429 cooldown backoff.

---

## Code Map — Inside `cherie`

| Lines | Section | Key Symbols |
|---|---|---|
| 1–56 | **Imports & globals** | Stdlib, `rich`, `prompt_toolkit`, `PIL`, `WORKSPACE_ROOT`, `VERSION` |
| 57–235 | **Themes, logo & status** | `THEMES`, `THEME_DESCRIPTIONS`, `render_gradient_logo()`, `render_status_bar()`, `get_git_*()` |
| 236–556 | **Prompt, clipboard & input** | `setup_readline()`, `get_clipboard_text()`, `get_clipboard_image()`, `_CherieSlashCompleter`, `read_interactive_prompt()` |
| 557–725 | **Config & message guard** | `DEFAULT_CONFIG`, `load_config()`, `save_config()`, `compact_messages()`, `sanitize_protocol_messages()` |
| 726–1231 | **Grounding & path safety** | `is_bug_report_target()`, `verify_bug_report_grounding()`, `validate_config()`, `resolve_in_workspace()`, `ensure_api_key()` |
| 1232–1352 | **Undo checkpoints** | `CheckpointManager` (automatic pre-edit snapshots, `diff`, `undo <N>`) |
| 1353–1560 | **Workspace memory & repo rules** | `ProjectMemory`, `detect_repo_rules()`, `detect_test_runner()`, `export_pr_summary()` |
| 1561–1904 | **Rate limiter & telemetry** | `SlidingWindowRateLimiter`, `TokenTracker` |
| 1905–2611 | **Dynamic model fleet & views** | `classify_model_dynamically()`, `fetch_nvidia_models()`, `get_dynamic_catalog()`, `get_dynamic_specialist_roster()`, `interactive_model_picker()`, `show_models_ping()`, `show_account()`, `show_memory()` |
| 2612–3046 | **Interactive settings menu** | `read_key()`, `interactive_settings_picker()` |
| 3047–3402 | **Tool schema** | `TOOLS_SCHEMA` (21 tool definitions) |
| 3403–3506 | **Output & XML parsing** | `get_lexer_for_path()`, `extract_model_text()`, `parse_xml_tool_calls()` |
| 3507–3952 | **Workspace, git, web & shell tools** | `tool_list_directory()`, `tool_read_file()`, `tool_write_file()`, `tool_edit_file()`, `tool_patch_file()`, `tool_delete_file()`, `tool_move_file()`, `tool_search_files()`, `tool_find_files()`, `tool_run_command()`, `tool_git_log()`, `tool_fetch_url()`, `tool_http_request()`, `tool_list_processes()`, `tool_read_env_file()` |
| 3953–4178 | **Vision & video AI** | `_select_vision_models()`, `call_nvidia_vision_api()`, `tool_inspect_image()`, `tool_analyze_video()` |
| 4179–4283 | **System prompt** | `BASE_SYSTEM_PROMPT`, `build_system_prompt()` |
| 4284–4539 | **API client & quick shell** | `call_nvidia_api()`, `call_nvidia_api_stream()`, `execute_shell_quick()` |
| 4540–4731 | **Subagents & chat sessions** | `SubagentManager`, `ChatSessionManager`, `show_chat_history()` |
| 4732–5390 | **Autonomous agent loop** | `run_agent_loop()` — live Markdown streaming, anti-loop breaker, grounding gate, tool dispatch |
| 5391–5544 | **Banner, help & shell detection** | `show_banner()`, `show_exit_farewell()`, `show_help()`, `is_direct_shell_cmd()` |
| 5545–6213 | **CLI entrypoint & REPL** | `main()` — CLI flags, REPL command router, profile & session lifecycle |

---

## Agent Tools (21 Tools)

| Tool | Category | Description |
|---|---|---|
| `list_directory` | Filesystem | Browse workspace directory trees |
| `read_file` | Filesystem | Read files with line-range pagination |
| `write_file` | Filesystem | Create/overwrite files (checkpointed) |
| `edit_file` | Filesystem | Exact search-and-replace edits (checkpointed) |
| `patch_file` | Filesystem | Apply unified diff patches (checkpointed) |
| `delete_file` | Filesystem | Delete files cleanly (checkpointed) |
| `move_file` | Filesystem | Move or rename files within workspace |
| `search_files` | Code Discovery | Regex/text search across workspace |
| `find_files` | Code Discovery | Glob pattern file discovery |
| `read_env_file` | Inspection | Inspect `.env` keys with secret values masked |
| `list_processes` | System | Inspect processes by port (e.g. `:3000`), name, or CPU |
| `run_command` | Execution | Execute shell commands with confirmation & denylist guard |
| `git_log` | Git | View recent commit history (repo-wide or per file) |
| `fetch_url` | Web / Docs | Fetch and extract readable text from URLs |
| `http_request` | Web / APIs | Send HTTP GET/POST/PUT/DELETE requests |
| `inspect_image` | Multi-Modal | Analyze local screenshot or image via Vision AI |
| `analyze_video` | Multi-Modal | Extract video metadata (`ffprobe`) & analyze keyframes (`ffmpeg`) |
| `remember_fact` | Memory | Persist workspace facts/conventions in `.cherie/memory.json` |
| `learn_lesson` | Memory | Store Self-Improving Memory (SIM) lessons from past fixes |
| `consult_specialist` | Fleet | Delegate sub-tasks to specialist models |
| `finish_task` | Control | Signal completion and present verified summary |

---

## REPL Commands & CLI Flags

### Core Slash & REPL Commands
- **UI & Settings:** `/settings`, `/theme [name]`, `/compact`, `/stream`, `/help`, `clear`
- **Models & Health:** `/model`, `model <alias>`, `models`, `/fleet` (`specialists`), `/ping` (`health`), `/account`
- **Session & Memory:** `/new chat`, `/history`, `chat [name]`, `memory`, `remember <fact>`, `forget`, `tokens`, `export`, `export json`, `/profile [name|list]`
- **Files, Git & Media:** `diff`, `undo [N]`, `test`, `/commit`, `/paste`, `/image [path]`, `/video <path>`, `!<command>`

### CLI Flags

```bash
cherie                        # Launch interactive REPL
cherie "fix the login bug"    # Run a task directly
cherie --model bolt           # Start with a specific model/alias
cherie --base-url <url>       # Use custom OpenAI-compatible endpoint
cherie --profile work         # Launch with a named config profile
cherie --ping                 # Probe endpoint model latency/health
cherie --account              # Show active account, plan & token totals
cherie --settings             # Open settings menu directly
cherie --version              # Print version
```

---

## Configuration

Stored at `~/.config/cherie/config.json`:

| Key | Default | Description |
|---|---|---|
| `api_key` | `""` | NVIDIA `nvapi-...` or endpoint API key |
| `model` | `nvidia/nemotron-3-ultra-550b-a55b` | Active default model |
| `base_url` | `https://integrate.api.nvidia.com/v1` | OpenAI-compatible API endpoint |
| `user_name` | `""` | Greeting name displayed in the banner |
| `organization` | `""` | Account/workspace label shown in `--account` & banner |
| `theme` | `"default"` | `default`, `dracula`, `nord`, `github`, `monokai`, `solarized` |
| `compact_mode` | `false` | Minimal banner & compact thinking indicator |
| `stream` | `false` | Real-time humanized Markdown streaming via `rich.live.Live` |
| `show_thinking` | `true` | Display model reasoning (`💭 Thinking...`) |
| `confirm_commands` | `true` | Confirm before executing shell commands |
| `allow_outside_workspace` | `false` | Restrict file tools to the active workspace |

---

## Dependencies & Testing

Python packages (`requirements.txt`):
- `rich>=13.0.0` — Markdown rendering, live updates, tables, diffs, and truecolor themes
- `prompt_toolkit>=3.0.0` — Slash autocomplete, persistent history, and bottom status toolbar
- `ddgs>=9.0.0` — Zero-key general web search backend for `web_search` (falls back to GitHub/StackExchange/Wikipedia if unavailable)
- `pillow>=9.0.0` — Clipboard and image preprocessing for Vision AI

Optional system tools: `git` (`diff`, `/commit`, branch badge), `ffmpeg` / `ffprobe` (`/video`), `xclip` / `xsel` / `wl-paste` (Linux `/paste` images).

Run the test suite:

```bash
python3 -m py_compile cherie
python3 -m unittest discover -s tests -v
```
