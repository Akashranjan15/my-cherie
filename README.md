# Cherie — Autonomous Software Engineering Agent

> **Powered by NVIDIA Build Serverless Fleet (80+ Models)**  
> Built for developers who want a terminal-native AI coding agent that writes, tests, and ships — autonomously.

---

## What is Cherie?

Cherie is a **single-file Python CLI agent** (`cherie`, ~4,000 lines) that runs inside any repository and autonomously:

- Reads your codebase, writes code, edits files, and runs terminal commands
- Verifies its own output (runs tests, checks exit codes, self-corrects on failure)
- Analyzes screenshots, clipboard images, and videos with Vision AI
- Manages memory and context across long sessions
- Orchestrates a fleet of specialist sub-models for deep tasks

No IDE extension. No Docker. No heavy setup. Just Python 3.8+ and two packages.

---

## Quick Install

```bash
# Clone or unzip
unzip cherie-agent.zip -d cherie-agent && cd cherie-agent

# Install (Linux / macOS)
./install.sh                        # prompts for NVIDIA API key
./install.sh nvapi-xxxxxxxxxxxx     # or pass key directly

# Reload shell, then run anywhere
source ~/.bashrc
cherie
```

> **Windows:** Double-click `install.bat` or run it in PowerShell/CMD as Administrator.

---

## Get Your NVIDIA API Key (Free)

1. Go to [build.nvidia.com](https://build.nvidia.com) → Sign up free
2. Copy your `nvapi-...` key
3. Paste it on first `cherie` launch (stored in `~/.config/cherie/config.json`)

Or export it in your shell:
```bash
export NVIDIA_API_KEY="nvapi-xxxxxxxxxxxxxxxxxxxx"
```

---

## Project Structure

```
cherie-agent/
├── cherie           ← The entire agent (single Python script, ~4,000 lines)
├── install.sh       ← Linux/macOS installer (symlinks cherie to ~/.local/bin/)
├── install.bat      ← Windows installer
└── README.md        ← This file
```

**Runtime files** (created automatically):
```
~/.config/cherie/
├── config.json      ← Your API key, model, and settings
└── history          ← Readline command history

<your-repo>/
└── .cherie/
    ├── memory.json         ← Project-specific memory (gitignored auto)
    ├── checkpoints/        ← Undo snapshots of every file Cherie edits
    ├── sessions/           ← Saved chat sessions
    └── clipboard/          ← Clipboard image cache
```

---

## Architecture — How Cherie Works

```mermaid
flowchart TD
    A["User Input (REPL)"] --> B{Command or Task?}
    B -- Command --> C[REPL Handlers\npaste/image/video/model/undo/commit...]
    B -- Task --> D[run_agent_loop]

    D --> E[build_system_prompt\nWorkspace + Memory + Rules]
    E --> F{Streaming ON?}
    F -- Yes + no tools needed --> G[call_nvidia_api_stream\ntoken-by-token output]
    F -- No / tool_calls needed --> H[call_nvidia_api\nFull JSON response]
    G -- finish_reason=tool_calls --> H

    H --> I{Model Response}
    I -- finish_reason=stop --> J[Display Answer]
    I -- finish_reason=tool_calls --> K[Execute Tool]

    K --> L[list_directory / read_file\nwrite_file / edit_file\nsearch_files / find_files\nrun_command / inspect_image\nanalyze_video / finish_task]
    L --> M[Append tool result to messages]
    M --> D

    H --> N[SlidingWindowRateLimiter\n38 RPM cap · 1.5s burst spacing]
    N --> O[NVIDIA Build API\nintegrate.api.nvidia.com]
    O --> P{HTTP 429?}
    P -- Yes --> Q[record_429 cooldown\nexponential backoff\nup to 4 retries]
    P -- No --> I
    Q --> H
```

---

## Code Map — What's Inside `cherie`

| Lines | Section | What it does |
|---|---|---|
| 1–53 | **Imports & constants** | stdlib only: `json`, `os`, `threading`, `urllib`, `readline`, etc. |
| 54–232 | **Clipboard & input** | `setup_readline()`, `get_clipboard_text()`, `get_clipboard_image()`, history save/load |
| 233–382 | **Config & safety** | `DEFAULT_CONFIG`, `load_config()`, `save_config()`, `validate_config()`, `resolve_in_workspace()` (path safety), `ensure_api_key()` |
| 383–503 | **CheckpointManager** | Auto-snapshots every file before edit → powers `undo <N>` |
| 504–588 | **ProjectMemory** | `.cherie/memory.json` — facts, tech stack, task history, workspace rules |
| 589–674 | **Repo detection** | `detect_repo_rules()` (CLAUDE.md / AGENTS.md / .cursorrules), `detect_test_runner()`, `export_pr_summary()` |
| 675–757 | **SlidingWindowRateLimiter** | 38 RPM cap, 1.5s burst spacing, `record_done()` / `record_429()` with cooldown |
| 758–1016 | **TokenTracker** | Per-session and lifetime token metrics, cost estimation, speed (t/s), live display |
| 1017–1268 | **Model fleet** | `fetch_nvidia_models()`, `probe_model_worker()`, health cache, `classify_model_dynamically()`, `get_dynamic_specialist_roster()` |
| 1269–1498 | **Model UI** | `show_models()`, `interactive_model_picker()`, `show_models_ping()`, `resolve_model_alias()`, `show_specialists()` |
| 1499–1559 | **Account & memory UI** | `show_account()`, `show_memory()` |
| 1560–1845 | **Settings UI** | `interactive_settings_picker()` — arrow-key menu for all config options |
| 1846–2037 | **TOOLS_SCHEMA** | JSON schema for all 9 agent tools sent to NVIDIA API |
| 2038–2099 | **Rendering helpers** | `get_lexer_for_path()`, `extract_model_text()` (strips `<think>` blocks) |
| 2100–2286 | **File & shell tools** | `tool_list_directory()`, `tool_read_file()`, `tool_write_file()`, `tool_edit_file()`, `tool_search_files()`, `tool_find_files()`, `tool_run_command()` |
| 2287–2521 | **Vision & video tools** | `call_nvidia_vision_api()`, `tool_inspect_image()`, `tool_analyze_video()` (ffprobe + ffmpeg keyframes) |
| 2522–2563 | **System prompt** | `build_system_prompt()` — injects workspace, memory, rules, test runner, task history |
| 2564–2712 | **API layer** | `call_nvidia_api()` (4 retries, 429 handling, model failover), `call_nvidia_api_stream()` |
| 2713–2757 | **Shell quick-exec** | `execute_shell_quick()` — fire-and-forget shell runs outside agent loop |
| 2758–2921 | **SubagentManager + ChatSessionManager** | Parallel sub-agent canvas, session save/load, context trimming |
| 2922–2946 | **Chat history display** | `show_chat_history()` with role-coloured panels |
| 2947–3421 | **Agent loop** | `run_agent_loop()` — the core: prompt → API → tools → loop, context guard, specialist dispatch |
| 3422–3509 | **UI helpers** | `show_banner()`, `show_exit_farewell()`, `show_help()`, `is_direct_shell_cmd()` |
| 3510–4083 | **main() + REPL** | Argument parsing, all REPL command handlers, session lifecycle |

---

## All REPL Commands

### Media & Vision
| Command | Description |
|---|---|
| `paste` / `/paste` | Smart clipboard paste — auto-detects screenshot vs text |
| `image [path]` / `/image` | Analyze clipboard or file image with Vision AI (nemotron-vl-120b) |
| `video <path>` / `/video` | Analyze video — HDR/codec metadata + keyframe scene descriptions |

### Model Management
| Command | Description |
|---|---|
| `model` / `/model` | Arrow-key model selector (550B, 30B reasoning, Bolt, etc.) |
| `model <alias>` | Switch directly: `model ultra`, `model bolt`, `model reasoning` |
| `models` | List all available NVIDIA models |
| `specialists` | View the specialist fleet (Bug Hunter, Coder, Architect, etc.) |
| `ping` / `health` | Live latency + uptime probe across NVIDIA fleet |

### Workspace & Git
| Command | Description |
|---|---|
| `diff` / `git diff` | Syntax-highlighted git diff of all session changes |
| `test` | Auto-detect and run repo test suite (pytest / npm test / cargo / etc.) |
| `commit` / `/commit` | AI-generate a conventional commit message → confirm → `git add -A && git commit` |
| `undo` | Revert last file modification from checkpoint |
| `undo <N>` | Revert last N file modifications |

### Session & Memory
| Command | Description |
|---|---|
| `memory` | View project memory — facts, stack, task history, rules |
| `tokens` / `usage` | Live token matrix: prompt / completion / total / cost / speed |
| `account` | NVIDIA account info, RPM rate limit status |
| `export` / `pr` | Export PR-ready session summary |
| `export json` | Export full conversation as `cherie_export.json` |
| `chat` | List saved chat sessions |
| `chat <name>` | Load a saved session |
| `clear clipboard` | Delete cached clipboard images from `.cherie/clipboard/` |
| `subagents` | View/manage parallel sub-agent execution canvas |

### UI & Settings
| Command | Description |
|---|---|
| `settings` | Arrow-key interactive settings menu |
| `stream` / `/stream` | Toggle streaming output ON/OFF |
| `help` / `?` | Show command reference panel |
| `clear` / `cls` | Clear terminal screen |
| `exit` / `quit` / `q` | Exit Cherie |

---

## Agent Tools (What Cherie Can Do Autonomously — 20 Tools)

| Tool | Category | Description |
|---|---|---|
| `list_directory` | Filesystem | Browse directory trees |
| `read_file` | Filesystem | Read any file (paginated, line-range aware) |
| `write_file` | Filesystem | Create or overwrite files |
| `edit_file` | Filesystem | Exact search-and-replace edits (workspace-safe) |
| `delete_file` | Filesystem | Delete a file safely (with automatic undo checkpoint) |
| `move_file` | Filesystem | Rename or move files within the workspace |
| `patch_file` | Filesystem | Apply unified diff patch strings to files |
| `search_files` | Code Discovery | Regex/text search across codebase |
| `find_files` | Code Discovery | Glob pattern file finder |
| `read_env_file` | Inspection | Safely read `.env` files with secrets auto-masked |
| `list_processes` | System | List processes by port (`:3000`) or name, or top CPU |
| `run_command` | Execution | Execute shell commands (with safety confirmation gate) |
| `git_log` | Git & History | View recent commit history, optionally per file |
| `fetch_url` | Web / Docs | Fetch and extract text from URLs, docs, or raw GitHub |
| `http_request` | Web / APIs | Make HTTP GET/POST/PUT/DELETE requests to REST endpoints |
| `inspect_image` | Multi-Modal | Analyze local screenshot or image file with Vision AI |
| `analyze_video` | Multi-Modal | Extract keyframes and analyze video container/scenes |
| `remember_fact` | Memory | Save persistent facts/rules into project memory |
| `consult_specialist` | Swarm | Delegate sub-task to specialist model (bug hunter, architect) |
| `finish_task` | Control | Signal task completion and display final report |

> **Safety gates:** `run_command` requires `[y/n/a]` confirmation. Dangerous commands (`rm -rf`, `sudo`, `git push --force`, etc.) always require explicit confirmation even in "always" mode. File tools are workspace-sandboxed by default.

---

## NVIDIA Model Fleet

| Alias | Full Model ID | Best For |
|---|---|---|
| `ultra` | `nvidia/nemotron-3-ultra-550b-a55b` | Complex coding, architecture, long tasks |
| `reasoning` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Deep reasoning, debugging |
| `bolt` | `nvidia/nemotron-3.5-bolt-e4b` | Fast edits, quick answers |
| `vision` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Image/screenshot analysis |

Switch mid-session: `model ultra`, `model bolt`, `model reasoning`

---

## Rate Limiting

Cherie has a built-in **3-layer rate limiter** to stay within NVIDIA's 40 RPM limit:

| Layer | Setting | Purpose |
|---|---|---|
| Sliding window cap | 38 RPM | Never exceed 38 requests in any 60-second window |
| Burst spacing | 1.5s min between calls | Measured from response **end** (not request start) |
| 429 cooldown | 20–25s exponential backoff | `record_429()` blocks all calls during server-enforced cooldown |

If you hit a 429, Cherie automatically waits and retries up to 4 times before failing over to a backup model.

---

## Configuration

Stored at `~/.config/cherie/config.json`:

| Key | Default | Description |
|---|---|---|
| `api_key` | `""` | Your NVIDIA `nvapi-...` key |
| `model` | `nvidia/nemotron-3-ultra-550b-a55b` | Active model |
| `base_url` | `https://integrate.api.nvidia.com/v1` | API endpoint |
| `user_name` | `""` | Your name (shown in banner) |
| `show_thinking` | `true` | Show model `<think>` reasoning blocks |
| `stream` | `false` | Stream tokens in real-time (auto-disables for tool calls) |
| `confirm_commands` | `true` | Prompt before executing shell commands |
| `allow_outside_workspace` | `false` | Block file access outside current repo directory |

---

## Memory System

Each project gets its own `.cherie/memory.json` — Cherie stores:
- **Facts** you tell it (`remember that we use pnpm`)
- **Tech stack** (detected from `package.json`, `Cargo.toml`, etc.)
- **Task history** (what was completed in previous sessions)
- **Custom rules** (from `CLAUDE.md`, `AGENTS.md`, or `.cursorrules`)

Auto-added to `.gitignore` so it never leaks into your repo.

---

## Safety & Sandboxing

| Feature | Behaviour |
|---|---|
| Path sandboxing | File tools reject paths outside the workspace root (configurable) |
| Command confirmation | Every `run_command` shows the command and asks `[y]es / [n]o / [a]lways` |
| Denylist commands | `rm -rf`, `sudo`, `mkfs`, `dd if=`, `curl \| bash`, `chmod -R 777`, `/etc` writes, `git push --force` — always require explicit confirmation |
| TTY check | If stdin is not a TTY (CI/pipes), all commands are denied by default |
| Undo checkpoints | Every file write/edit saves a snapshot → `undo` / `undo 3` to revert |

---

## Dependencies

| Package | Purpose |
|---|---|
| `rich` | Terminal UI — panels, tables, markdown, syntax highlighting |
| `pillow` | Image processing for clipboard and Vision AI |
| Python stdlib | Everything else — `urllib`, `json`, `threading`, `readline`, `subprocess` |

**Optional system tools** (enhanced features if installed):
- `ffprobe` / `ffmpeg` — video analysis
- `xclip` / `xsel` / `wl-paste` — Linux clipboard image paste
- `git` — diff, commit commands

---

## CLI Flags

```bash
cherie                        # Launch interactive REPL
cherie "fix the login bug"    # Run one task non-interactively
cherie --version / -V         # Show version
cherie --model bolt           # Start with a specific model
cherie --specialists          # List specialist fleet and exit
cherie --task "..."           # Same as passing task as argument
```

---

## Examples

```bash
# Start Cherie in your project
cd ~/my-project && cherie

# Ask it to build a feature
> add dark mode toggle to the settings page

# It will: read files → write code → run tests → fix errors → finish_task

# Switch to fast model mid-session
> model bolt

# Check what it changed
> diff

# AI-commit everything
> commit

# Undo the last 2 file changes
> undo 2

# Analyze a screenshot
> paste          # grabs from clipboard
> image shot.png # from file

# Check token usage & cost
> tokens
```

---

## Cherie vs Top Agents — Feature Comparison

> Honest comparison as of Nov 2025. ✅ = supported | ⚡ = partial/workaround | ❌ = not supported

### Core Autonomy

| Capability | **Cherie** | Claude Code | Gemini CLI | Cursor | GitHub Copilot |
|---|:---:|:---:|:---:|:---:|:---:|
| Terminal / CLI first | ✅ | ✅ | ✅ | ❌ IDE | ❌ IDE |
| Zero IDE dependency | ✅ | ✅ | ✅ | ❌ | ❌ |
| Read + write + edit files | ✅ | ✅ | ✅ | ✅ | ✅ |
| Run shell commands | ✅ | ✅ | ✅ | ✅ | ✅ |
| Auto-run tests + self-heal | ✅ | ✅ | ✅ | ⚡ | ⚡ |
| Multi-step agentic loop | ✅ | ✅ | ✅ | ✅ | ✅ |
| Undo / checkpoint rollback | ✅ | ❌ | ❌ | ❌ | ❌ |
| AI git commit generation | ✅ | ⚡ | ⚡ | ⚡ | ✅ |
| Project memory (persistent) | ✅ | ⚡ CLAUDE.md | ⚡ GEMINI.md | ⚡ .cursorrules | ⚡ copilot-instructions |

### Model & AI

| Capability | **Cherie** | Claude Code | Gemini CLI | Cursor | GitHub Copilot |
|---|:---:|:---:|:---:|:---:|:---:|
| Multi-model switching | ✅ 80+ models | ❌ Claude only | ❌ Gemini only | ✅ 10+ | ⚡ 4-5 |
| Specialist fleet routing | ✅ | ❌ | ❌ | ❌ | ❌ |
| Streaming token output | ✅ | ✅ | ✅ | ✅ | ✅ |
| Vision / image analysis | ✅ | ✅ | ✅ | ⚡ | ⚡ |
| Video analysis | ✅ | ❌ | ❌ | ❌ | ❌ |
| Thinking / reasoning visible | ✅ | ⚡ | ⚡ | ❌ | ❌ |
| Context window | ~128K | 200K | **1M+** | 200K | 64K |
| Free tier available | ✅ NVIDIA free | ⚡ limited | ✅ free | ❌ paid | ❌ paid |

### Developer Experience

| Capability | **Cherie** | Claude Code | Gemini CLI | Cursor | GitHub Copilot |
|---|:---:|:---:|:---:|:---:|:---:|
| Single file install | ✅ | ❌ npm pkg | ❌ npm pkg | ❌ IDE install | ❌ extension |
| No subscription required | ✅ | ❌ \$20/mo | ✅ | ❌ \$20/mo | ❌ \$10/mo |
| Clipboard image paste | ✅ | ❌ | ❌ | ✅ | ⚡ |
| Live token & cost display | ✅ | ⚡ | ⚡ | ⚡ | ❌ |
| Rate limit protection | ✅ built-in | ✅ | ✅ | N/A | N/A |
| SSH / headless server use | ✅ | ✅ | ✅ | ❌ | ❌ |
| Windows WSL support | ✅ | ✅ | ✅ | ✅ | ✅ |
| MCP server support | ❌ | ✅ | ✅ | ✅ | ✅ |
| Web search built-in | ❌ | ❌ | ✅ | ✅ | ✅ |
| Fetch URL / docs lookup | ✅ `fetch_url` | ❌ | ⚡ | ✅ | ⚡ |
| REST API requests | ✅ `http_request` | ❌ | ❌ | ⚡ | ⚡ |
| Safe `.env` inspection | ✅ `read_env_file` | ⚡ | ⚡ | ⚡ | ⚡ |

### Where Cherie Wins 🏆
- **Only agent with video analysis** (ffprobe + Vision AI keyframe extraction)
- **Only agent with built-in multi-step undo** via file checkpoints  
- **Only free CLI agent with 80+ model switching** including 550B flagship
- **Only agent with specialist fleet routing** (bug hunter, architect, reasoner — all auto-dispatched)
- **Lightest install** — single Python file, two packages, runs on any server over SSH

### Where Cherie Can Improve 🛠️
- No web search / URL fetch (Claude Code also lacks this — but Gemini CLI has it)
- No MCP server support (Claude Code and Cursor have full MCP ecosystems)
- Context window capped at ~128K vs Gemini's 1M+ for massive monorepos

---

## Missing Tools — Roadmap

### ✅ Priority 1 & 2 — Completed (Now Live in Cherie!)
- `fetch_url` — Download and extract text from URLs, documentation, or raw GitHub
- `delete_file` — Delete files safely with automatic undo checkpoints
- `move_file` — Move and rename files cleanly within the workspace
- `git_log` — View commit history, optionally filtered per file
- `http_request` — Full HTTP GET/POST/PUT/DELETE testing for REST APIs
- `patch_file` — Apply unified diff patch strings reliably
- `list_processes` — Port inspection (e.g. `:3000`) and process listing
- `read_env_file` — Masked environment variable inspection

---

### 🟢 Priority 3 — Next Up

| Tool | What it does | Why it matters |
|---|---|---|
| `web_search` | Search the web and return top results | Research documentation & solutions on the fly |
| `copy_file` | Copy a file to another path | Duplicating templates and configs |
| `append_file` | Append lines to a file without full rewrite | Logging and incremental config updates |
| `glob_files` | Multi-pattern glob with size/date filters | Advanced discovery in large monorepos |
| `copy_file` | Copy a file to another path | Currently only via `run_command cp` |
| `append_file` | Append lines to a file without full rewrite | Log files, config additions |
| `glob_files` | Multi-pattern glob with size/date filters | Better than `find_files` for complex discovery |

> **To implement any of these:** paste the relevant Batch prompt into Cherie and let it write its own tools. Each tool needs: a Python function (`tool_<name>`), a `TOOLS_SCHEMA` entry, and a handler in the `run_agent_loop` tool dispatch block.

---

## Updating Cherie

Cherie is a single file — to update, replace `~/.local/bin/cherie` with the new version:

```bash
cp cherie ~/.local/bin/cherie
chmod +x ~/.local/bin/cherie
```

---

*Built with ❤️ for Akash Ranjan Rajathi*
