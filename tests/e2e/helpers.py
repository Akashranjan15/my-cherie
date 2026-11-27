import contextlib
import http.server
import importlib
import io
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHERIE_BIN = REPO_ROOT / "cherie"
CHERIE_CORE_DIR = REPO_ROOT / "cherie_core"
BASELINE_MANIFEST_PATH = Path(__file__).resolve().parent / "baseline_manifest.json"

EXPECTED_MODULES = (
    "__init__.py",
    "config.py",
    "ui.py",
    "grounding.py",
    "safety.py",
    "subagent.py",
    "utils.py",
    "memory.py",
    "tools.py",
    "api.py",
    "agent_loop.py",
)


def ensure_repo_on_syspath():
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def lazy_import_cherie_core(submodule=None):
    """Lazily import cherie_core or cherie_core.<submodule> inside test methods."""
    ensure_repo_on_syspath()
    if submodule:
        return importlib.import_module(f"cherie_core.{submodule}")
    return importlib.import_module("cherie_core")


def load_baseline_manifest():
    with open(BASELINE_MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_rich_output(text):
    """Collapse Rich line-wrapping and Panel box borders for path/substring assertions."""
    return "".join(line.strip().strip("│").strip() for line in text.splitlines())


class IsolatedCherieEnv:
    """Isolated HOME + workspace directory + subprocess CLI runner."""

    def __init__(self, api_key="nvapi-e2e-test-key", base_url=None, config_overrides=None):
        self._home_tmp = tempfile.TemporaryDirectory(prefix="cherie_e2e_home_")
        self._ws_tmp = tempfile.TemporaryDirectory(prefix="cherie_e2e_ws_")
        self.home = Path(self._home_tmp.name)
        self.workspace = Path(self._ws_tmp.name)
        self.config_dir = self.home / ".config" / "cherie"
        self.api_key = api_key
        self.base_url = base_url
        self.config_overrides = config_overrides or {}

    def __enter__(self):
        if self.config_overrides or self.base_url:
            cfg = {}
            if self.api_key is not None:
                cfg["api_key"] = self.api_key
            if self.base_url:
                cfg["base_url"] = self.base_url
            cfg.update(self.config_overrides)
            self.write_config(cfg)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._ws_tmp.cleanup()
        self._home_tmp.cleanup()

    def write_config(self, data, profile=None):
        self.config_dir.mkdir(parents=True, exist_ok=True)
        fname = "config.json" if (profile is None or profile == "default") else f"config_{profile}.json"
        path = self.config_dir / fname
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def build_env(self, include_api_key=True, extra_env=None):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["HOME"] = str(self.home)
        env["COLUMNS"] = "120"
        env["LINES"] = "40"
        env["NO_COLOR"] = "1"
        env["TERM"] = "dumb"
        if include_api_key and self.api_key:
            env["NVIDIA_API_KEY"] = self.api_key
        else:
            env.pop("NVIDIA_API_KEY", None)
        if extra_env:
            for k, v in extra_env.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = str(v)
        return env

    def run_cli(
        self,
        args,
        cwd=None,
        input_text=None,
        timeout=30,
        include_api_key=True,
        extra_env=None,
        executable=None,
    ):
        cmd = [str(executable or CHERIE_BIN)] + list(args)
        env = self.build_env(include_api_key=include_api_key, extra_env=extra_env)
        kwargs = {
            "cwd": str(cwd or self.workspace),
            "env": env,
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "start_new_session": True,
        }
        if input_text is not None:
            kwargs["input"] = input_text
        else:
            kwargs["stdin"] = subprocess.DEVNULL
        return subprocess.run(cmd, **kwargs)


@contextlib.contextmanager
def patch_cherie_runtime(home_dir, workspace_dir, capture_console=True):
    """
    Context manager that isolates cherie_core config paths, WORKSPACE_ROOT,
    os.chdir(workspace_dir), and optionally ui.console without polluting host HOME.
    """
    from rich.console import Console

    cfg_mod = lazy_import_cherie_core("config")
    ui_mod = lazy_import_cherie_core("ui")

    home_p = Path(home_dir)
    ws_p = Path(workspace_dir)
    cfg_dir = home_p / ".config" / "cherie"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ws_p.mkdir(parents=True, exist_ok=True)

    saved = {
        "CONFIG_DIR": cfg_mod.CONFIG_DIR,
        "CONFIG_PATH": cfg_mod.CONFIG_PATH,
        "LEGACY_CONFIG_PATH": cfg_mod.LEGACY_CONFIG_PATH,
        "HISTORY_FILE": cfg_mod.HISTORY_FILE,
        "SESSION_FILE": cfg_mod.SESSION_FILE,
        "WORKSPACE_ROOT": cfg_mod.WORKSPACE_ROOT,
        "console": ui_mod.console,
        "cwd": os.getcwd(),
    }

    api_mod = sys.modules.get("cherie_core.api")
    if api_mod is not None and hasattr(api_mod, "HEALTH_CACHE_FILE"):
        saved["HEALTH_CACHE_FILE"] = api_mod.HEALTH_CACHE_FILE
        api_mod.HEALTH_CACHE_FILE = cfg_dir / "dynamic_health_cache.json"

    cfg_mod.CONFIG_DIR = cfg_dir
    cfg_mod.CONFIG_PATH = cfg_dir / "config.json"
    cfg_mod.LEGACY_CONFIG_PATH = home_p / ".config" / "nv-coder" / "config.json"
    cfg_mod.HISTORY_FILE = cfg_dir / "history"
    cfg_mod.SESSION_FILE = cfg_dir / "active_conversation.json"
    cfg_mod.WORKSPACE_ROOT = str(ws_p.resolve())

    buf = io.StringIO()
    if capture_console:
        ui_mod.console = Console(file=buf, width=120, force_terminal=False, no_color=True)

    os.chdir(ws_p)
    try:
        yield buf
    finally:
        os.chdir(saved["cwd"])
        cfg_mod.CONFIG_DIR = saved["CONFIG_DIR"]
        cfg_mod.CONFIG_PATH = saved["CONFIG_PATH"]
        cfg_mod.LEGACY_CONFIG_PATH = saved["LEGACY_CONFIG_PATH"]
        cfg_mod.HISTORY_FILE = saved["HISTORY_FILE"]
        cfg_mod.SESSION_FILE = saved["SESSION_FILE"]
        cfg_mod.WORKSPACE_ROOT = saved["WORKSPACE_ROOT"]
        ui_mod.console = saved["console"]
        if "HEALTH_CACHE_FILE" in saved and api_mod is not None:
            api_mod.HEALTH_CACHE_FILE = saved["HEALTH_CACHE_FILE"]


def make_chat_response(
    content="",
    tool_calls=None,
    reasoning_content="",
    prompt_tokens=120,
    completion_tokens=40,
    finish_reason=None,
):
    msg = {"role": "assistant", "content": content}
    if reasoning_content:
        msg["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason or ("tool_calls" if tool_calls else "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {
                "reasoning_tokens": max(1, len(reasoning_content) // 4) if reasoning_content else 0
            },
        },
    }


def make_tool_call(name, arguments, call_id="call_mock_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockHttpServer:
    """
    In-process ThreadingHTTPServer supporting:
    - GET /v1/models
    - POST /v1/chat/completions (scripted JSON, SSE, HTTP errors, or callback)
    - Utility routes for fetch_url / http_request / verify_urls_live tests
    """

    def __init__(self, chat_handler=None, models=None, extra_routes=None):
        self.chat_handler = chat_handler
        self.models = models or [
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
        ]
        self.extra_routes = extra_routes or {}
        self.requests = []
        self.chat_requests = []
        self._lock = threading.Lock()
        self._script = []
        self._httpd = None
        self._thread = None

    def set_script(self, responses):
        with self._lock:
            self._script = list(responses)

    def __enter__(self):
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _read_body(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                return self.rfile.read(length) if length > 0 else b""

            def _send_json(self, code, obj, extra_headers=None):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def _send_text(self, code, text, content_type="text/plain; charset=utf-8", extra_headers=None):
                raw = text.encode("utf-8") if isinstance(text, str) else text
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(raw)

            def _send_sse(self, chunks):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for ch in chunks:
                    if isinstance(ch, str):
                        line = ch if ch.startswith("data:") else f"data: {ch}"
                    else:
                        line = f"data: {json.dumps(ch)}"
                    self.wfile.write((line.rstrip("\n") + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _norm_path(self):
                p = self.path.split("?", 1)[0]
                if p.startswith("/integrate.api.nvidia.com/"):
                    p = p[len("/integrate.api.nvidia.com"):]
                return p

            def _record(self, raw_body):
                norm_p = self._norm_path()
                parsed = None
                if raw_body:
                    try:
                        parsed = json.loads(raw_body.decode("utf-8"))
                    except Exception:
                        parsed = raw_body.decode("utf-8", errors="replace")
                rec = {
                    "method": self.command,
                    "path": norm_p,
                    "raw_path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": parsed,
                }
                with parent._lock:
                    parent.requests.append(rec)
                    if norm_p == "/v1/chat/completions" and isinstance(parsed, dict):
                        parent.chat_requests.append(parsed)
                return rec

            def do_HEAD(self):
                self._record(b"")
                norm_p = self._norm_path()
                if norm_p in parent.extra_routes:
                    spec = parent.extra_routes[norm_p]
                    if callable(spec):
                        spec = spec("HEAD", norm_p, None)
                    head_status = spec.get("head_status", spec.get("status", 200))
                    self._send_text(head_status, "", spec.get("content_type", "text/plain"))
                    return
                if norm_p == "/head-405":
                    self._send_text(405, "")
                    return
                if norm_p == "/ok":
                    self._send_text(200, "")
                    return
                if norm_p == "/error-404":
                    self._send_text(404, "")
                    return
                self._send_text(200, "")

            def do_GET(self):
                self._record(b"")
                norm_p = self._norm_path()
                if norm_p == "/v1/models":
                    self._send_json(200, {"data": [{"id": m} for m in parent.models]})
                    return
                if norm_p in parent.extra_routes:
                    spec = parent.extra_routes[norm_p]
                    if callable(spec):
                        spec = spec("GET", norm_p, None)
                    self._send_text(
                        spec.get("status", 200),
                        spec.get("body", ""),
                        spec.get("content_type", "text/plain; charset=utf-8"),
                        spec.get("headers"),
                    )
                    return
                if norm_p == "/ok":
                    self._send_text(200, "OK")
                    return
                if norm_p == "/head-405":
                    self._send_text(200, "GET fallback OK")
                    return
                if norm_p == "/html":
                    self._send_text(
                        200,
                        "<html><head><style>p{}</style></head><body><h1>Title</h1><script>var x=1;</script><p>Hello World</p></body></html>",
                        "text/html; charset=utf-8",
                    )
                    return
                if norm_p == "/long":
                    self._send_text(200, "".join(f"L{i:04d}-" for i in range(400)))
                    return
                if norm_p == "/json":
                    self._send_json(200, {"status": "healthy", "items": [1, 2, 3]})
                    return
                if norm_p == "/error-404":
                    self._send_text(404, "Not Found")
                    return
                if norm_p == "/error-500":
                    self._send_text(500, "Internal Server Error")
                    return
                self._send_text(404, "Unknown route")

            def do_POST(self):
                raw_body = self._read_body()
                rec = self._record(raw_body)
                norm_p = rec["path"]
                if norm_p in parent.extra_routes:
                    spec = parent.extra_routes[norm_p]
                    if callable(spec):
                        spec = spec("POST", norm_p, rec["body"])
                    self._send_text(
                        spec.get("status", 200),
                        spec.get("body", ""),
                        spec.get("content_type", "application/json"),
                        spec.get("headers"),
                    )
                    return
                if norm_p == "/post-echo":
                    self._send_json(200, {"echo": rec["body"], "auth": rec["headers"].get("authorization")})
                    return
                if norm_p == "/v1/chat/completions":
                    req_json = rec["body"] if isinstance(rec["body"], dict) else {}
                    spec = None
                    if parent.chat_handler is not None:
                        spec = parent.chat_handler(req_json, len(parent.chat_requests))
                    else:
                        with parent._lock:
                            if parent._script:
                                spec = parent._script.pop(0)
                    if spec is None:
                        spec = make_chat_response("Mock default reply.")
                    if isinstance(spec, dict) and "sse" in spec:
                        self._send_sse(spec["sse"])
                    elif isinstance(spec, dict) and "status" in spec:
                        body = spec.get("json") if "json" in spec else spec.get("body", "")
                        if isinstance(body, dict):
                            self._send_json(spec["status"], body, spec.get("headers"))
                        else:
                            self._send_text(spec["status"], str(body), extra_headers=spec.get("headers"))
                    else:
                        self._send_json(200, spec)
                    return
                self._send_text(404, "Not Found")

        self._httpd = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def port(self):
        return self._httpd.server_address[1]

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}"

    @property
    def v1_url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def __exit__(self, exc_type, exc, tb):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
