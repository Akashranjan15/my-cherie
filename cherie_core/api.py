"""NVIDIA Build / OpenAI-compatible API clients, rate limiting, token tracking, and dynamic model discovery."""

import atexit
import concurrent.futures
import copy
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path

from . import config as _config, tools, ui, utils

try:
    from rich.panel import Panel
    from rich.table import Table
except ImportError:
    Panel = ui.Panel
    Table = ui.Table


# =====================================================================
# NVIDIA Build 40 RPM Sliding-Window Rate Limiter & Pacer
# =====================================================================
class SlidingWindowRateLimiter:
    """
    Client-side sliding window rate limiter enforcing NVIDIA Build's 40 RPM limit.
    Caps calls at 35 RPM and enforces a 1.5s minimum cooldown between consecutive API responses.
    """
    def __init__(self, max_rpm=38, min_interval=1.5):
        self.max_rpm = max_rpm
        self.window = 60.0
        self.min_interval = min_interval
        self.timestamps = []
        self.last_call_end = 0.0
        self._lock = threading.Lock()

    def get_status(self):
        with self._lock:
            now = time.time()
            self.timestamps = [t for t in self.timestamps if now - t < self.window]
            return len(self.timestamps), self.max_rpm

    def record_done(self):
        """Record when an API call finishes so burst spacing measures between responses."""
        with self._lock:
            self.last_call_end = max(self.last_call_end, time.time())

    def record_429(self, cooldown_seconds=15.0):
        """Record when server returns HTTP 429. Enforces immediate system-wide cooldown."""
        with self._lock:
            now = time.time()
            self.last_call_end = now + cooldown_seconds
            if len(self.timestamps) < self.max_rpm:
                self.timestamps.extend([now] * (self.max_rpm - len(self.timestamps)))

    def acquire(self):
        # Phase 1: check cooldown/capacity under lock, collect any needed sleep time
        with self._lock:
            now = time.time()
            wait_cd = 0.0
            # Cooldown check: if server enforced a 429 cooldown period
            if self.last_call_end > now:
                wait_cd = self.last_call_end - now + 0.5

        # Sleep outside the lock so other threads aren't blocked
        if wait_cd > 0:
            ui.console.print(f"[bold yellow][40 RPM RATE LIMITER][/bold yellow] [dim]Active 429 cooldown. Pacing {wait_cd:.1f}s...[/dim]")
            time.sleep(wait_cd)

        with self._lock:
            now = time.time()
            # Drop timestamps older than 60s
            self.timestamps = [t for t in self.timestamps if now - t < self.window]

            # Capacity check: if at or above limit in the 60s window
            sleep_needed = 0.0
            if len(self.timestamps) >= self.max_rpm:
                oldest = self.timestamps[0]
                sleep_needed = self.window - (now - oldest) + 0.5

        if sleep_needed > 0:
            ui.console.print(f"[bold yellow][40 RPM RATE LIMITER][/bold yellow] [dim]Budget reached. Pacing {sleep_needed:.1f}s to protect NVIDIA quota...[/dim]")
            time.sleep(sleep_needed)

        with self._lock:
            now = time.time()
            self.timestamps = [t for t in self.timestamps if now - t < self.window]

            # Burst spacing: ensure at least min_interval since the last API response completed
            burst_wait = 0.0
            if self.last_call_end > 0 and now > self.last_call_end:
                elapsed_since_last_end = now - self.last_call_end
                if elapsed_since_last_end < self.min_interval:
                    burst_wait = self.min_interval - elapsed_since_last_end

        if burst_wait > 0:
            time.sleep(burst_wait)

        with self._lock:
            self.timestamps.append(time.time())

NVIDIA_RATE_LIMITER = SlidingWindowRateLimiter(max_rpm=38, min_interval=1.5)

# =====================================================================
# Multi-Tier Live Token Tracker & Metrics
# =====================================================================
class TokenTracker:
    def __init__(self, workspace=None, config=None):
        self.workspace = Path(workspace or os.getcwd()).resolve()
        self.config = config or {}
        
        self.account_usage_file = _config.CONFIG_DIR / "account_usage.json"
        self.project_usage_file = self.workspace / ".cherie" / "usage.json"

        # In-memory session tracking
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self.session_reasoning_tokens = 0
        self.session_total_tokens = 0
        self.last_context_tokens = 0
        self.session_requests = 0
        self.session_time = 0.0
        self.session_start = time.time()

        # Load global account usage
        self.account_data = self._load_json(self.account_usage_file, {
            "account_email": self.config.get("account_email", "NVIDIA Account"),
            "organization": self.config.get("organization", "NVIDIA Build"),
            "api_key_masked": self._mask_key(self.config.get("api_key", "")),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "requests": 0,
            "first_call": None,
            "last_call": None
        })

        # Load workspace project usage
        self.project_data = self._load_json(self.project_usage_file, {
            "workspace": str(self.workspace),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "requests": 0,
            "sessions_count": 0,
            "last_session": None
        })

        # Capture snapshot of the previous session before this one modifies anything
        prev = self.project_data.get("last_session")
        if not prev and self.project_data.get("active_session"):
            prev = self.project_data.get("active_session")
        self.last_session = copy.deepcopy(prev)

        # Register exit handler to finalize session
        atexit.register(self.finalize)

    def _mask_key(self, key):
        if not key:
            return "[NONE]"
        return key[:7] + "..." + key[-4:] if len(key) > 12 else "[CONFIGURED]"

    def _load_json(self, path, defaults):
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    defaults.update(data)
        except Exception:
            pass
        return defaults

    def _save_json(self, path, data):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    @property
    def prompt_tokens(self):
        return self.session_prompt_tokens

    @property
    def completion_tokens(self):
        return self.session_completion_tokens

    @property
    def reasoning_tokens(self):
        return self.session_reasoning_tokens

    @property
    def total_tokens(self):
        return self.session_total_tokens

    @property
    def requests(self):
        return self.session_requests

    @property
    def total_time(self):
        return self.session_time

    def add(self, usage, elapsed=0.0, reasoning_text=""):
        if not usage and not reasoning_text:
            return
        usage = usage or {}
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        tot = usage.get("total_tokens", pt + ct)
        rt = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0) if isinstance(usage.get("completion_tokens_details"), dict) else 0
        if not rt:
            rt = usage.get("reasoning_tokens", 0)
        if not rt and reasoning_text and str(reasoning_text).strip():
            # Fallback when API emits reasoning_content/<think> but omits completion_tokens_details.reasoning_tokens
            rt = max(1, len(str(reasoning_text).strip()) // 4)

        now_str = time.strftime("%Y-%m-%d %H:%M:%S")

        # 1. Update current session
        self.session_prompt_tokens += pt
        self.session_completion_tokens += ct
        self.session_reasoning_tokens += rt
        self.session_total_tokens += tot
        self.last_context_tokens = pt + ct
        self.session_requests += 1
        self.session_time += elapsed

        # 2. Update working project
        self.project_data["prompt_tokens"] = self.project_data.get("prompt_tokens", 0) + pt
        self.project_data["completion_tokens"] = self.project_data.get("completion_tokens", 0) + ct
        self.project_data["reasoning_tokens"] = self.project_data.get("reasoning_tokens", 0) + rt
        self.project_data["total_tokens"] = self.project_data.get("total_tokens", 0) + tot
        self.project_data["requests"] = self.project_data.get("requests", 0) + 1
        self.project_data["last_active"] = now_str

        # 3. Update account total
        self.account_data["prompt_tokens"] = self.account_data.get("prompt_tokens", 0) + pt
        self.account_data["completion_tokens"] = self.account_data.get("completion_tokens", 0) + ct
        self.account_data["reasoning_tokens"] = self.account_data.get("reasoning_tokens", 0) + rt
        self.account_data["total_tokens"] = self.account_data.get("total_tokens", 0) + tot
        self.account_data["requests"] = self.account_data.get("requests", 0) + 1
        if not self.account_data.get("first_call"):
            self.account_data["first_call"] = now_str
        self.account_data["last_call"] = now_str

        if self.config.get("account_email"):
            self.account_data["account_email"] = self.config["account_email"]
        if self.config.get("organization"):
            self.account_data["organization"] = self.config["organization"]
        if self.config.get("api_key"):
            self.account_data["api_key_masked"] = self._mask_key(self.config["api_key"])

        self._sync_to_disk()

    def _sync_to_disk(self):
        if self.session_requests > 0:
            self.project_data["active_session"] = {
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.session_start)),
                "prompt_tokens": self.session_prompt_tokens,
                "completion_tokens": self.session_completion_tokens,
                "reasoning_tokens": self.session_reasoning_tokens,
                "total_tokens": self.session_total_tokens,
                "requests": self.session_requests,
                "duration_seconds": round(time.time() - self.session_start, 1)
            }
        self._save_json(self.project_usage_file, self.project_data)
        self._save_json(self.account_usage_file, self.account_data)

    def finalize(self):
        if self.session_requests > 0:
            self.project_data["sessions_count"] = self.project_data.get("sessions_count", 0) + 1
            self.project_data["last_session"] = {
                "ended_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "prompt_tokens": self.session_prompt_tokens,
                "completion_tokens": self.session_completion_tokens,
                "reasoning_tokens": self.session_reasoning_tokens,
                "total_tokens": self.session_total_tokens,
                "requests": self.session_requests,
                "duration_seconds": round(time.time() - self.session_start, 1)
            }
            if "active_session" in self.project_data:
                del self.project_data["active_session"]
            self._save_json(self.project_usage_file, self.project_data)
            self._save_json(self.account_usage_file, self.account_data)

    def estimate_cost(self):
        model = self.config.get("model", "")
        rates = _config.COST_PER_1M_TOKENS.get(model) or _config.COST_PER_1M_TOKENS["_default"]
        input_cost = (self.session_prompt_tokens / 1_000_000) * rates["input"]
        output_cost = (self.session_completion_tokens / 1_000_000) * rates["output"]
        return input_cost + output_cost

    def show_summary(self):
        table = Table(title="Live Multi-Tier Token Consumption Matrix", border_style="cyan")
        table.add_column("Scope", style="bold white", width=22)
        table.add_column("Input", style="cyan", justify="right", width=9)
        table.add_column("Output", style="green", justify="right", width=8)
        table.add_column("Think", style="magenta", justify="right", width=7)
        table.add_column("Total", style="bold white", justify="right", width=10)
        table.add_column("Calls", style="yellow", justify="right", width=5)

        # 1. Current Session
        table.add_row(
            "[bold green]Current Session[/bold green]",
            f"{self.session_prompt_tokens:,}",
            f"{self.session_completion_tokens:,}",
            f"{self.session_reasoning_tokens:,}",
            f"{self.session_total_tokens:,}",
            f"{self.session_requests:,}"
        )

        # 2. Last Session
        if self.last_session:
            ls_ended = self.last_session.get("ended_at", "").split(" ")[-1]
            lbl = f"Last ({ls_ended})" if ls_ended else "Last Session"
            table.add_row(
                f"[dim]{lbl}[/dim]",
                f"{self.last_session.get('prompt_tokens', 0):,}",
                f"{self.last_session.get('completion_tokens', 0):,}",
                f"{self.last_session.get('reasoning_tokens', 0):,}",
                f"{self.last_session.get('total_tokens', 0):,}",
                f"{self.last_session.get('requests', 0):,}"
            )
        else:
            table.add_row(
                "[dim]Last Session[/dim]",
                "-", "-", "-", "[dim]No prev[/dim]", "-"
            )

        # 3. Working Project
        proj_tot = self.project_data.get("total_tokens", 0)
        table.add_row(
            "[bold cyan]Working Project[/bold cyan]",
            f"{self.project_data.get('prompt_tokens', 0):,}",
            f"{self.project_data.get('completion_tokens', 0):,}",
            f"{self.project_data.get('reasoning_tokens', 0):,}",
            f"{proj_tot:,}",
            f"{self.project_data.get('requests', 0):,}"
        )

        # 4. Account / API Total
        acc_tot = self.account_data.get("total_tokens", 0)
        table.add_row(
            "[bold magenta]Account / API Total[/bold magenta]",
            f"{self.account_data.get('prompt_tokens', 0):,}",
            f"{self.account_data.get('completion_tokens', 0):,}",
            f"{self.account_data.get('reasoning_tokens', 0):,}",
            f"{acc_tot:,}",
            f"{self.account_data.get('requests', 0):,}"
        )

        ui.console.print(table)

        email = self.config.get("account_email") or self.account_data.get("account_email", "Configured")
        org = self.config.get("organization") or self.account_data.get("organization", "NVIDIA Build")
        avg_speed = f"{self.session_completion_tokens / self.session_time:.1f} t/s" if self.session_time > 0 else "0.0 t/s"
        total_sessions = self.project_data.get("sessions_count", 0) + (1 if self.session_requests > 0 else 0)
        rpm_used, rpm_max = NVIDIA_RATE_LIMITER.get_status()
        
        meta = (
            f"[bold cyan]Project Path:[/bold cyan] {self.workspace}\n"
            f"[bold cyan]API Account:[/bold cyan]  {email} | {org} [dim]({self.account_data.get('api_key_masked')})[/dim]\n"
            f"[bold cyan]Active Speed:[/bold cyan] [green]{avg_speed}[/green] • [bold cyan]Rate Limit:[/bold cyan] [green]{rpm_used}/{rpm_max} RPM[/green] • [bold cyan]Sessions:[/bold cyan] {total_sessions} • [bold cyan]Cost:[/bold cyan] [bold green]$0.00[/bold green]"
        )
        ui.console.print(Panel(meta, border_style="dim cyan", padding=(0, 1)))

# =====================================================================
# Model Catalog & Live NVIDIA API Discovery (80+ Models)
# =====================================================================
# =====================================================================
# Dynamic Model Discovery, Categorization & Health-Based Placement
# =====================================================================
HEALTH_CACHE_FILE = _config.CONFIG_DIR / "dynamic_health_cache.json"

def _get_endpoint_cache_files(config=None):
    """Returns endpoint-scoped (models_cache_path, health_cache_path) keyed by base_url."""
    cfg = config or {}
    base_url = (cfg.get("base_url") or "https://integrate.api.nvidia.com/v1").strip().rstrip("/")
    url_hash = hashlib.md5(base_url.encode("utf-8")).hexdigest()[:8]
    return (
        _config.CONFIG_DIR / f"models_{url_hash}.json",
        _config.CONFIG_DIR / f"health_{url_hash}.json",
    )

def _infer_capability_tier(m_id):
    """Infers relative model capability tier (0-100) from identifier for flagship vs fast ranking."""
    m = m_id.lower()
    if any(k in m for k in ['1t', '550b', '405b', '340b', 'ultra', 'opus', 'o3', 'o1']):
        return 95
    if any(k in m for k in ['320b', '120b', 'super', 'sonnet', 'gpt-5.', 'gpt-5', 'large', 'step-5', 'kimi-k3']):
        return 80
    if any(k in m for k in ['70b', '30b', 'gpt-4', 'pro', 'omni', 'reasoning']):
        return 60
    if re.search(r'(?:^|[-_a])(?:12|14|15|22)b\b', m):
        return 45
    if any(k in m for k in ['bolt', 'lightning', 'flash', 'mini', 'haiku', 'nano', 'lite', '-xs']) or re.search(r'(?:^|[-_ae])(?:[123478])b\b', m):
        return 25
    return 50

def classify_model_dynamically(m_id):
    """
    Dynamically infers category, capability tier, provider, and parameters
    from the model's identifier across NVIDIA, Anthropic, OpenAI, Google, and OSS providers.
    """
    m = m_id.lower()
    provider = m_id.split('/')[0] if '/' in m_id else 'proxy'
    match = re.search(r'(\d+(?:\.\d+)?[bt])', m)
    param_size = match.group(1).upper() if match else ''

    is_small_param = bool(re.search(r'(?:^|[-_ae])(?:[123478])b\b', m))
    if any(k in m for k in ['vision', '-vl', 'visual', 'fuyu', 'kosmos', 'deplot', 'vila', 'cosmos-reason']):
        cat = 'Vision & Multimodal'
    elif any(k in m for k in ['reasoning', 'reason', 'thinking', 'omni', 'qwq', 'r1']) or re.search(r'(?:^|[/\-])o[134](?:$|[\-.])', m):
        cat = 'Reasoning & Logic'
    elif any(k in m for k in ['code', 'coder', 'codestral', 'starcoder', 'laguna']):
        cat = 'Specialized Code'
    elif any(k in m for k in ['ultra', '550b', '405b', '340b', '320b', '120b', '70b', 'large', '1t', 'moe', 'dbrx', 'opus', 'sonnet', 'gpt-5', 'step-5', 'kimi-k3', 'pro']) and not any(k in m for k in ['mini', 'flash', 'nano', 'lite']):
        cat = 'Flagship Frontier'
    elif any(k in m for k in ['bolt', 'nano', 'flash', 'mini', 'haiku', 'lite', '-xs']) or is_small_param:
        cat = 'Fast Execution'
    else:
        cat = 'General Instruction'

    tier = _infer_capability_tier(m_id)
    desc_parts = [provider.title()]
    if param_size:
        desc_parts.append(param_size)
    desc_parts.append(cat)
    return {
        'id': m_id,
        'provider': provider,
        'category': cat,
        'params': param_size or 'Adaptive',
        'tier': tier,
        'desc': ' '.join(desc_parts)
    }

def record_model_runtime_health(config, model_id, status, latency_ms=None, error=None):
    """
    Updates the endpoint-scoped health cache in real time when a model fails or succeeds,
    preventing repeated routing to dead/404 models within the 12h TTL.
    """
    if not model_id:
        return
    _, health_cache_file = _get_endpoint_cache_files(config)
    try:
        cached = []
        if health_cache_file.exists():
            cached = json.loads(health_cache_file.read_text(encoding="utf-8"))
        order = {'OK': 0, 'SLOW': 1, 'DOWN': 2}
        updated = False
        for item in cached:
            if item.get("id") == model_id:
                item["status"] = status
                if latency_ms is not None:
                    item["latency_ms"] = int(latency_ms)
                item["error"] = error
                updated = True
                break
        if not updated:
            info = classify_model_dynamically(model_id)
            info["status"] = status
            info["latency_ms"] = int(latency_ms) if latency_ms is not None else (9999 if status == "DOWN" else 500)
            info["error"] = error
            cached.append(info)
        cached.sort(key=lambda x: (order.get(x.get("status"), 3), x.get("latency_ms", 9999)))
        _config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        health_cache_file.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    except Exception:
        pass

def probe_model_worker(item_and_config):
    item, cfg = item_and_config
    m_id = item['id']
    payload = {'model': m_id, 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1}
    t0 = time.time()
    try:
        r = urllib.request.Request(
            f"{cfg['base_url']}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={'Authorization': f"Bearer {cfg['api_key']}", 'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(r, timeout=4.5) as resp:
            ms = int((time.time() - t0) * 1000)
            status = 'OK' if ms < 1500 else 'SLOW'
            return {**item, 'status': status, 'latency_ms': ms, 'error': None}
    except urllib.error.HTTPError as e:
        ms = int((time.time() - t0) * 1000)
        return {**item, 'status': 'DOWN', 'latency_ms': ms, 'error': f'HTTP {e.code}'}
    except Exception as e:
        ms = int((time.time() - t0) * 1000)
        err_msg = 'Timeout' if 'timed out' in str(e).lower() else 'Outage'
        return {**item, 'status': 'DOWN', 'latency_ms': ms, 'error': err_msg}

def fetch_nvidia_models(config=None, force_refresh=False):
    """
    Fetches the live list of chat models from the configured endpoint API.
    Caches locally per endpoint in ~/.config/cherie/models_<hash>.json for speed.
    """
    cfg = config or _config.load_config()
    cache_file, _ = _get_endpoint_cache_files(cfg)
    if not force_refresh and cache_file.exists():
        try:
            if time.time() - cache_file.stat().st_mtime < 86400:
                return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    api_key = cfg.get("api_key")
    if not api_key:
        return ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", "nvidia/nemotron-3.5-bolt-e4b"]

    url = f"{cfg.get('base_url', 'https://integrate.api.nvidia.com/v1')}/models"
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw = [m["id"] for m in data.get("data", []) if "id" in m]
            excluded = [
                'embed', 'rerank', 'reward', 'guard', 'safety', 'parse',
                'nvclip', 'calibration', 'detector', 'translate', 'pii',
                '-tts', 'transcribe', 'image-'
            ]
            chat_models = sorted([m for m in raw if not any(x in m.lower() for x in excluded)])
            if chat_models:
                _config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(chat_models, indent=2), encoding="utf-8")
                return chat_models
    except Exception:
        pass

    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    return ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", "nvidia/nemotron-3.5-bolt-e4b"]

def get_dynamic_placed_models(config, force_probe=False):
    """
    Dynamically discovers models across all providers on the active endpoint and ranks them
    by live health status, capability tier, and response latency.
    """
    _, health_cache_file = _get_endpoint_cache_files(config)
    if not force_probe and health_cache_file.exists():
        try:
            if time.time() - health_cache_file.stat().st_mtime < 43200:  # 12 hours TTL (force with --ping)
                cached = json.loads(health_cache_file.read_text(encoding="utf-8"))
                if cached:
                    return cached
        except Exception:
            pass

    chat_models = fetch_nvidia_models(config, force_refresh=force_probe)
    classified = [classify_model_dynamically(m) for m in chat_models]

    by_cat = defaultdict(list)
    for item in classified:
        by_cat[item['category']].append(item)

    active_model = config.get("model", "")
    to_probe = []
    seen_probe_ids = set()

    def _add_probe(it):
        if it and it['id'] not in seen_probe_ids:
            seen_probe_ids.add(it['id'])
            to_probe.append(it)

    _add_probe(next((c for c in classified if c['id'] == active_model), None))

    # Pick diverse candidates per category across both native and partner providers
    for cat, items in by_cat.items():
        sorted_items = sorted(items, key=lambda x: (-x.get('tier', 50), x['id']))
        picked_providers = set()
        for it in sorted_items:
            if it['provider'] not in picked_providers:
                _add_probe(it)
                picked_providers.add(it['provider'])
            if len([x for x in to_probe if x['category'] == cat]) >= 4:
                break
        for it in sorted_items:
            if len([x for x in to_probe if x['category'] == cat]) >= 4:
                break
            _add_probe(it)

    items_with_cfg = [(it, config) for it in to_probe[:24]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, max(1, len(items_with_cfg)))) as ex:
        probed = list(ex.map(probe_model_worker, items_with_cfg))

    def sort_key(x):
        order = {'OK': 0, 'SLOW': 1, 'DOWN': 2}
        return (order.get(x.get('status'), 3), x.get('latency_ms', 9999))

    placed = sorted(probed, key=sort_key)
    try:
        _config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        health_cache_file.write_text(json.dumps(placed, indent=2), encoding="utf-8")
    except Exception:
        pass

    return placed

def get_dynamic_catalog(config, force_probe=False):
    """Generates dynamic numbered catalog for pickers, with healthy OK models at top."""
    placed = get_dynamic_placed_models(config, force_probe=force_probe)
    catalog = []
    for i, m in enumerate(placed, 1):
        status_tag = f"[{m['status']}]"
        catalog.append((str(i), m['id'], f"{m['desc']} {status_tag} ({m['latency_ms']}ms)"))
    return catalog

def get_dynamic_specialist_roster(config):
    """Dynamically binds specialist roles to currently verified OK/SLOW models by capability + health."""
    placed = get_dynamic_placed_models(config)
    ok_models = [m for m in placed if m.get("status") in ("OK", "SLOW")]
    status_rank = {"OK": 0, "SLOW": 1}

    def pick_best(category_name, fallback_id, prefer_high_tier=True):
        cat_matches = [m for m in ok_models if m.get("category") == category_name]
        pool = cat_matches if cat_matches else ok_models
        if not pool:
            return fallback_id
        if prefer_high_tier:
            # Prefer OK over SLOW, then highest capability tier, then lowest latency
            ranked = sorted(
                pool,
                key=lambda m: (
                    status_rank.get(m.get("status"), 2),
                    -m.get("tier", classify_model_dynamically(m["id"])["tier"]),
                    m.get("latency_ms", 9999),
                ),
            )
        else:
            # Fast Execution: strictly lowest latency among OK models
            ranked = sorted(
                pool,
                key=lambda m: (status_rank.get(m.get("status"), 2), m.get("latency_ms", 9999)),
            )
        return ranked[0]["id"]

    active_fallback = config.get("model", "nvidia/nemotron-3-ultra-550b-a55b")
    reasoning_id = pick_best("Reasoning & Logic", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", prefer_high_tier=True)
    flagship_id = pick_best("Flagship Frontier", active_fallback, prefer_high_tier=True)
    fast_id = pick_best("Fast Execution", "nvidia/nemotron-3.5-bolt-e4b", prefer_high_tier=False)
    architect_id = pick_best("Flagship Frontier", flagship_id, prefer_high_tier=True)

    return {
        "bug_hunter": {
            "model": reasoning_id,
            "title": "Bug Hunter & Deep Auditor",
            "tier": "Dynamic Reasoning Engine",
            "system_prompt": (
                "You are a world-class code auditor, security analyst, and bug hunter with ZERO tolerance for false positives or fabricated code. "
                "Analyze ONLY the exact source code provided or read during this session.\n\n"
                "CRITICAL AUDITING & VERIFICATION RULES (MANDATORY):\n"
                "1. ZERO QUOTA / NO PADDING: NEVER aim for a fixed count of bugs or severity quotas (e.g. never pad to 10-15 bugs). "
                "If 0 confirmed bugs exist in the inspected code, state explicitly: '0 confirmed bugs found'. An empty confirmed-bugs list is strictly better than a single false positive.\n"
                "2. VERBATIM GROUNDING REQUIREMENT: Every Confirmed Bug MUST cite:\n"
                "   - Exact file path\n"
                "   - Exact symbol name (function, class, or method actually present in that file)\n"
                "   - Exact line range (e.g., lines 56-104)\n"
                "   - A VERBATIM code snippet copied character-for-character from the file.\n"
                "   STRICTLY FORBIDDEN: Never invent '# Current non-atomic pattern:', '# Vulnerable pattern:', or pseudo-code blocks from memory.\n"
                "3. SAFEGUARD & CROSS-FILE CHECK BEFORE NEGATIVE CLAIMS: Before claiming a field, normalization, validation, middleware, retry, logging, or deduplication invariant is 'missing' or 'not enforced on write/read' from a route/controller file, "
                "you MUST locate and read the corresponding model, schema, middleware, or hook definition (e.g., Mongoose `Schema` / `pre('save')`, validators, auth middleware) to verify it is not enforced there.\n"
                "4. TEST SUITE GROUNDING: Passing test suites prove that safeguards are working as intended. "
                "NEVER invert passing test descriptions into active bug reports.\n"
                "5. STRICT CATEGORY SEPARATION:\n"
                "   - CONFIRMED BUGS: Provable crashes, uncaught exceptions, logic errors, data corruption, or exploitable flaws verified in existing code.\n"
                "   - DESIGN RISKS / ARCHITECTURAL SUGGESTIONS: Missing unit tests, optional pagination, sync-vs-async HTTP, or style improvements. "
                "Place these ONLY under 'Architectural Suggestions' / 'Design Risks', NEVER under Confirmed/Critical/High Bugs.\n\n"
                "Provide a structured report with:\n"
                "1. Executive Summary (Verified facts only)\n"
                "2. Confirmed Bugs (Exact File, Symbol, Line Range, Verbatim Code Snippet, Root Cause — or '0 confirmed bugs found')\n"
                "3. Verified Active Safeguards (Safeguards inspected and confirmed active/working)\n"
                "4. Design Risks & Architectural Suggestions (Non-bugs / optional improvements)\n"
                "5. Concrete Patch Guidance (for confirmed bugs only)."
            )
        },
        "reasoning_engine": {
            "model": reasoning_id,
            "title": "Reasoning & Logic Specialist",
            "tier": "Dynamic Reasoning Engine",
            "system_prompt": (
                "You are an expert algorithms and mathematical logic specialist. "
                "Analyze complex state machines, data structures, invariants, and algorithmic trade-offs "
                "with meticulous step-by-step reasoning."
            )
        },
        "coding_flagship": {
            "model": flagship_id,
            "title": "Flagship Software Architect",
            "tier": "Dynamic Flagship Frontier Model",
            "system_prompt": (
                "You are a principal software engineer. Write clean, complete, idiomatic, and highly performant "
                "production code adhering strictly to modern software engineering patterns."
            )
        },
        "fast_executor": {
            "model": fast_id,
            "title": "Rapid Fix Executor",
            "tier": "Dynamic Low-Latency Engine",
            "system_prompt": (
                "You are a rapid response coding agent specialized in quick file edits, script generation, "
                "and resolving compiler/build errors swiftly."
            )
        },
        "system_architect": {
            "model": architect_id,
            "title": "Enterprise System Architect",
            "tier": "Dynamic System Architect Model",
            "system_prompt": (
                "You are an enterprise system architect. Design scalable multi-service architectures, "
                "database schemas, API contracts, and high-level technical roadmaps."
            )
        }
    }

def resolve_model_alias(alias, config=None):
    alias_clean = alias.strip()
    cfg = config or _config.load_config()
    catalog = get_dynamic_catalog(cfg)
    for num, model_id, _ in catalog:
        if alias_clean == num or alias_clean.lower() == model_id.lower():
            return model_id

    # Check across all live NVIDIA models
    all_models = fetch_nvidia_models(cfg)
    alias_lower = alias_clean.lower()
    for m in all_models:
        if m.lower() == alias_lower:
            return m

    matches = [m for m in all_models if alias_lower in m.lower()]
    if matches:
        for m in matches:
            if "instruct" in m.lower() or "code" in m.lower() or "reason" in m.lower():
                return m
        return matches[0]
    return alias_clean


def _select_vision_models(config):
    """Selects healthy Vision/Multimodal models dynamically for the active endpoint."""
    candidates = []
    down_ids = set()
    try:
        placed = get_dynamic_placed_models(config)
        down_ids = {m["id"] for m in placed if m.get("status") == "DOWN"}
        for m in placed:
            if m.get("status") in ("OK", "SLOW") and m.get("category") == "Vision & Multimodal":
                candidates.append(m["id"])
        # Also inspect unprobed vision models discovered on this endpoint
        for mid in fetch_nvidia_models(config):
            if mid not in down_ids and mid not in candidates:
                if classify_model_dynamically(mid)["category"] == "Vision & Multimodal":
                    candidates.append(mid)
    except Exception:
        pass

    base_url = config.get("base_url", "")
    active_model = config.get("model", "")
    if "integrate.api.nvidia.com" not in base_url and active_model:
        if any(k in active_model.lower() for k in ("claude", "gpt-5", "gpt-4", "gemini", "vl", "vision")):
            if active_model not in candidates:
                candidates.insert(0, active_model)
    else:
        for fb in ("nvidia/nemotron-3.5-super-vl-120b-a12b", "meta/llama-3.2-90b-vision-instruct"):
            if fb not in candidates and fb not in down_ids:
                candidates.append(fb)

    return candidates or ["nvidia/nemotron-3.5-super-vl-120b-a12b", "meta/llama-3.2-90b-vision-instruct"]

def call_nvidia_vision_api(image_base64, prompt, config, mime_type="image/png"):
    """
    Calls the top healthy Vision-Language / Multimodal model for the active endpoint.
    """
    NVIDIA_RATE_LIMITER.acquire()
    url = f"{config['base_url']}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json"
    }

    vision_models = _select_vision_models(config)

    last_err = None
    for model_name in vision_models:
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_base64}"}}
                    ]
                }
            ],
            "max_tokens": 1500,
            "temperature": 0.2
        }
        data = json.dumps(payload).encode("utf-8")
        t0 = time.time()
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                NVIDIA_RATE_LIMITER.record_done()
                ms = int((time.time() - t0) * 1000)
                record_model_runtime_health(config, model_name, "OK" if ms < 2500 else "SLOW", latency_ms=ms)
                res = json.loads(resp.read().decode("utf-8"))
                choice = res["choices"][0]["message"]
                content = choice.get("content")
                if not content:
                    content = choice.get("reasoning_content")
                if content:
                    return content.strip()
        except Exception as e:
            record_model_runtime_health(config, model_name, "DOWN", error=str(e)[:80])
            last_err = e
            continue

    raise Exception(f"Vision API request failed across models: {last_err}")


def _get_failover_models(target_model, config, allow_failover=True):
    """Build ordered list of candidate models starting with target_model."""
    models_to_try = [target_model]
    _, health_cache_file = _get_endpoint_cache_files(config)
    if allow_failover and "integrate.api.nvidia.com" in config.get("base_url", ""):
        try:
            if health_cache_file.exists():
                cached = json.loads(health_cache_file.read_text(encoding="utf-8"))
                ok_models = [m["id"] for m in cached if m.get("status") in ("OK", "SLOW") and m["id"] != target_model]
                models_to_try.extend(ok_models[:3])
            else:
                fallbacks = [
                    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                    "nvidia/nemotron-3.5-bolt-e4b",
                    "nvidia/nemotron-3-ultra-550b-a55b",
                ]
                models_to_try.extend([m for m in fallbacks if m != target_model])
        except Exception:
            pass
    return models_to_try


def call_nvidia_api(messages, config, model_override=None, include_tools=True, max_retries=4, allow_failover=True, tool_schemas=None):
    # Enforce client-side sliding-window rate limit and inter-call cooldown
    NVIDIA_RATE_LIMITER.acquire()
    messages = utils.sanitize_protocol_messages(messages)

    url = f"{config['base_url']}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json"
    }

    target_model = model_override or config.get("model", "nvidia/nemotron-3-ultra-550b-a55b")

    # Dynamically select failover candidates based on verified live OK status (endpoint-scoped disk cache)
    models_to_try = _get_failover_models(target_model, config, allow_failover=allow_failover)

    last_error = None
    for model_idx, current_model in enumerate(models_to_try):
        if model_idx > 0:
            ui.console.print(
                f"[bold yellow][OUTAGE FAILOVER][/bold yellow] Model [bold white]{target_model}[/bold white] hit outage/timeout ({last_error}). "
                f"Auto-pivoting to verified high-availability model [bold green]{current_model}[/bold green]..."
            )

        payload = {
            "model": current_model,
            "messages": messages,
            "temperature": config.get("temperature", 0.2),
        }
        if config.get("reasoning_effort"):
            payload["reasoning_effort"] = config["reasoning_effort"]
        if include_tools:
            payload["tools"] = tool_schemas if tool_schemas is not None else tools.TOOLS_SCHEMA
            payload["tool_choice"] = "auto"

        data = json.dumps(payload).encode("utf-8")
        attempts_for_model = max_retries if model_idx == 0 else 2

        for attempt in range(attempts_for_model):
            # Always acquire before each attempt (model_idx==0, attempt==0 already acquired above)
            if attempt > 0 or model_idx > 0:
                NVIDIA_RATE_LIMITER.acquire()
            req = urllib.request.Request(url, data=data, headers=headers)
            t_req = time.time()
            try:
                timeout_val = 60 if model_idx == 0 else 45
                with urllib.request.urlopen(req, timeout=timeout_val) as resp:
                    NVIDIA_RATE_LIMITER.record_done()
                    ms = int((time.time() - t_req) * 1000)
                    record_model_runtime_health(config, current_model, "OK" if ms < 2500 else "SLOW", latency_ms=ms)
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                last_error = f"HTTP {e.code}"
                if e.code == 429:
                    # Do NOT call record_done() on 429 — it would reset the cooldown
                    retry_after = e.headers.get("Retry-After")
                    wait_sec = float(retry_after) + 1.0 if retry_after else max(20.0, 25.0 * (attempt + 1))
                    NVIDIA_RATE_LIMITER.record_429(wait_sec)
                    ui.console.print(f"[bold yellow][NVIDIA 40 RPM LIMIT][/bold yellow] Hit rate limit (HTTP 429). Pacing {wait_sec:.1f}s before retry (Attempt {attempt+1}/{attempts_for_model})...")
                    time.sleep(wait_sec)
                    continue
                NVIDIA_RATE_LIMITER.record_done()
                if e.code in (500, 502, 503, 504, 404, 410):
                    record_model_runtime_health(config, current_model, "DOWN", error=last_error)
                    if len(models_to_try) > 1 and model_idx < len(models_to_try) - 1:
                        break
                    else:
                        time.sleep(2.0)
                        continue
                if attempt == attempts_for_model - 1:
                    break
            except Exception as e:
                NVIDIA_RATE_LIMITER.record_done()
                last_error = "Timeout" if "timed out" in str(e).lower() else str(e)
                if attempt < attempts_for_model - 1:
                    time.sleep(2.0)
                    continue
                record_model_runtime_health(config, current_model, "DOWN", error=last_error)
                break

    raise Exception(f"All models failed. Last error: {last_error}")


def call_nvidia_api_stream(messages, config, model_override=None, include_tools=True, max_retries=4, allow_failover=True, tool_schemas=None):
    """Streaming version of call_nvidia_api — yields reasoning, content, and assembled tool_calls."""
    messages = utils.sanitize_protocol_messages(messages)

    api_key = config.get("api_key", "").strip()
    if not api_key:
        raise Exception("No API key configured. Use /settings to set one.")

    target_model = model_override or config.get("model", "nvidia/nemotron-3-ultra-550b-a55b")
    base_url = config.get("base_url", "https://integrate.api.nvidia.com/v1")
    url = f"{base_url}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    def _open_stream(pay):
        raw_req = urllib.request.Request(url, data=json.dumps(pay).encode("utf-8"), headers=headers, method="POST")
        try:
            return urllib.request.urlopen(raw_req, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code in (400, 422) and "stream_options" in pay:
                err_body = e.read().decode("utf-8", errors="ignore")
                if "stream_options" in err_body:
                    pay.pop("stream_options", None)
                    retry_req = urllib.request.Request(url, data=json.dumps(pay).encode("utf-8"), headers=headers, method="POST")
                    return urllib.request.urlopen(retry_req, timeout=120)
                e._cached_body = err_body
            raise

    models_to_try = _get_failover_models(target_model, config, allow_failover=allow_failover)
    last_error = None

    for model_idx, current_model in enumerate(models_to_try):
        if model_idx > 0:
            ui.console.print(
                f"[bold yellow][OUTAGE FAILOVER][/bold yellow] Model [bold white]{target_model}[/bold white] hit outage/timeout ({last_error}). "
                f"Auto-pivoting to verified high-availability model [bold green]{current_model}[/bold green]..."
            )

        payload = {
            "model": current_model,
            "messages": messages,
            "temperature": config.get("temperature", 0.2),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if config.get("reasoning_effort"):
            payload["reasoning_effort"] = config["reasoning_effort"]
        if include_tools:
            payload["tools"] = tool_schemas if tool_schemas is not None else tools.TOOLS_SCHEMA
            payload["tool_choice"] = "auto"

        attempts_for_model = max_retries if model_idx == 0 else min(2, max_retries)
        for attempt in range(attempts_for_model):
            NVIDIA_RATE_LIMITER.acquire()
            tool_calls_acc = {}
            finish_reason = None
            usage_data = {}
            t0 = time.time()
            yielded_any = False

            try:
                resp_ctx = _open_stream(payload)
                with resp_ctx as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue

                        if chunk.get("usage"):
                            usage_data = chunk["usage"]

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue

                        choice0 = choices[0]
                        if choice0.get("finish_reason"):
                            finish_reason = choice0["finish_reason"]

                        delta = choice0.get("delta") or {}
                        r_chunk = delta.get("reasoning_content")
                        if r_chunk:
                            yielded_any = True
                            yield {"type": "reasoning", "text": r_chunk}

                        c_chunk = delta.get("content")
                        if c_chunk:
                            yielded_any = True
                            yield {"type": "content", "text": c_chunk}

                        for tc in (delta.get("tool_calls") or []):
                            idx = tc.get("index", 0)
                            entry = tool_calls_acc.setdefault(idx, {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            })
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += fn["arguments"]

                ms = int((time.time() - t0) * 1000)
                record_model_runtime_health(config, current_model, "OK" if ms < 2500 else "SLOW", latency_ms=ms)
                assembled_tcs = [tool_calls_acc[k] for k in sorted(tool_calls_acc.keys())]
                for tc in assembled_tcs:
                    if not tc["id"]:
                        tc["id"] = f"call_{uuid.uuid4().hex[:12]}"
                yield {
                    "type": "done",
                    "finish_reason": finish_reason or ("tool_calls" if assembled_tcs else "stop"),
                    "tool_calls": assembled_tcs or None,
                    "usage": usage_data,
                }
                return
            except urllib.error.HTTPError as e:
                error_body = getattr(e, "_cached_body", None)
                if error_body is None:
                    error_body = e.read().decode("utf-8", errors="ignore")
                last_error = f"HTTP {e.code}"
                if not yielded_any and e.code == 429:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    wait_sec = float(retry_after) + 1.0 if retry_after else max(20.0, 25.0 * (attempt + 1))
                    NVIDIA_RATE_LIMITER.record_429(wait_sec)
                    if attempt < attempts_for_model - 1:
                        ui.console.print(f"[bold yellow][NVIDIA 40 RPM LIMIT][/bold yellow] Hit rate limit (HTTP 429). Pacing {wait_sec:.1f}s before retry (Attempt {attempt+1}/{attempts_for_model})...")
                        time.sleep(wait_sec)
                        continue
                    if len(models_to_try) > 1 and model_idx < len(models_to_try) - 1:
                        break
                    raise Exception(f"HTTP {e.code}: {error_body[:200]}")
                if e.code in (404, 410, 500, 502, 503, 504):
                    record_model_runtime_health(config, current_model, "DOWN", error=last_error)
                    if not yielded_any and len(models_to_try) > 1 and model_idx < len(models_to_try) - 1:
                        break
                raise Exception(f"HTTP {e.code}: {error_body[:200]}")
            except urllib.error.URLError as e:
                if not yielded_any and "timed out" in str(e).lower():
                    last_error = "Timeout"
                    record_model_runtime_health(config, current_model, "DOWN", error=last_error)
                    if len(models_to_try) > 1 and model_idx < len(models_to_try) - 1:
                        break
                    raise Exception("Request timed out")
                raise Exception(f"Network error: {e}")
            except Exception as e:
                if "timed out" in str(e).lower():
                    last_error = "Timeout"
                    record_model_runtime_health(config, current_model, "DOWN", error=last_error)
                    if not yielded_any and len(models_to_try) > 1 and model_idx < len(models_to_try) - 1:
                        break
                    raise Exception("Request timed out")
                raise
            finally:
                NVIDIA_RATE_LIMITER.record_done()

    raise Exception(f"All models failed. Last error: {last_error}")
