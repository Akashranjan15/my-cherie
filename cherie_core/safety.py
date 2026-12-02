"""Workspace path safety, syntax validation, URL liveness, and plan verification."""

import ast
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import config
from . import grounding

_PLAN_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "example.com", "example.org", "example.net"}


def _extract_nonlocal_external_urls(text):
    """Extracts unique non-local, non-placeholder http(s) URLs from text."""
    urls = []
    seen = set()
    for m in re.finditer(r"https?://[^\s)>\]\"'`]+", text or ""):
        raw_u = m.group(0).rstrip(".,;:!?")
        if "<" in raw_u or ">" in raw_u or raw_u in seen:
            continue
        host_m = re.match(r"^https?://([^/:]+)", raw_u, re.IGNORECASE)
        host = host_m.group(1).lower() if host_m else ""
        if not host or host in _PLAN_LOCAL_HOSTS or host.startswith("192.168.") or host.startswith("10."):
            continue
        seen.add(raw_u)
        urls.append(raw_u)
    return urls


def is_plan_document_target(path, content):
    """Returns True when a write/edit/reply is a setup plan or cites external URLs / setup commands."""
    if grounding.is_bug_report_target(path, content):
        return False
    text = content or ""
    name = Path(path or "").name.lower()
    if name.endswith(".md") and any(k in name for k in ("plan", "guide", "setup", "deploy", "vpn", "proxy", "install", "roadmap")):
        return True
    has_external_url = bool(_extract_nonlocal_external_urls(text))
    has_unsafe_signal = bool(
        re.search(r"git\.io/|\bufw\s+(?:--force\s+)?enable\b|(?:curl|wget)[^\n|]*\|\s*(?:sudo\s+)?(?:ba)?sh\b|bash\s+<\(\s*(?:curl|wget)|docker\s+run[^\n]*\s-p\s+\d+:\d+", text, re.IGNORECASE)
    )
    if name in ("summary.md", "reply.md"):
        return has_unsafe_signal or has_external_url
    return name.endswith(".md") and (has_unsafe_signal or has_external_url)


def verify_urls_live(urls, timeout=4):
    """
    Lightweight live HTTP reachability check (HEAD with GET fallback on 403/405).
    Returns dict {url: status_int_or_error_str}.
    """
    import urllib.error
    import urllib.request

    results = {}
    for raw_u in urls or []:
        u = str(raw_u or "").strip()
        if not u:
            continue
        headers = {"User-Agent": "Cherie-Agent/2.1"}
        status_out = None
        for method in ("HEAD", "GET"):
            try:
                req_hdrs = dict(headers)
                if method == "GET":
                    req_hdrs["Range"] = "bytes=0-0"
                req = urllib.request.Request(u, headers=req_hdrs, method=method)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status_out = getattr(resp, "status", 200)
                    break
            except urllib.error.HTTPError as e:
                if method == "HEAD" and e.code in (403, 405, 501):
                    continue
                status_out = e.code
                break
            except Exception as e:
                status_out = str(e)
                break
        results[u] = status_out
    return results


def verify_plan_and_commands(text, verified_urls=None, current_year=None, failed_urls=None):
    """
    Verifies setup plans and command-bearing recommendations for:
      1. Discontinued shortlinks (e.g. git.io), known 404 URLs, and unverified external URLs.
      2. Firewall SSH lockout risks (ufw enable without allowing OpenSSH / port 22).
      3. Unsafe remote script piping (curl/wget | sudo bash, bash <(curl...)).
      4. Exposed management/admin Docker port bindings (missing 127.0.0.1:).
      5. Stale year anchoring (e.g. '2024/2025' when current year >= 2026).
      6. Bloated multi-option brochure structure (3+ competing 'Option N' sections).
      7. Port collisions across primary host services and missing ufw rules for configured tunnel ports.
    """
    content = text or ""
    errors = []
    cur_year = int(current_year or time.strftime("%Y"))
    failed_map = {str(k).strip().rstrip("/").lower(): v for k, v in (failed_urls or {}).items()}

    # 1. Known discontinued shortlinks
    for m in re.finditer(r"https?://git\.io/[^\s)>\]\"'`]+", content, re.IGNORECASE):
        errors.append(
            f"Discontinued shortlink '{m.group(0)}' (GitHub shut down git.io in 2022). Use web_search/fetch_url to find the real canonical URL."
        )

    # 2. Unverified, broken, or proactively live-checked external URLs
    norm_verified = {u.strip().rstrip("/").lower() for u in (verified_urls or ()) if u}
    extracted_urls = _extract_nonlocal_external_urls(content)
    # Exclude git.io shortlinks already handled by check #1
    candidates = [
        u for u in extracted_urls
        if u.lower().startswith("https://") and not u.lower().startswith("https://git.io/")
    ]
    urls_to_probe = []
    for raw_u in candidates:
        norm_u = raw_u.rstrip("/").lower()
        if norm_u not in norm_verified and norm_u not in failed_map:
            urls_to_probe.append(raw_u)

    if urls_to_probe:
        for batch_start in range(0, len(urls_to_probe), 10):
            batch = urls_to_probe[batch_start:batch_start + 10]
            live_results = verify_urls_live(batch, timeout=5)
            for raw_u in batch:
                norm_u = raw_u.rstrip("/").lower()
                status = live_results.get(raw_u, "Connection check returned no result")
                is_failure = (
                    status is None
                    or isinstance(status, str)
                    or (isinstance(status, int) and (status in (404, 410) or status >= 500))
                )
                if is_failure:
                    reason = f"HTTP {status}" if isinstance(status, int) else str(status or "Connection error")
                    failed_map[norm_u] = reason
                    if isinstance(failed_urls, dict):
                        failed_urls[raw_u] = reason
                else:
                    norm_verified.add(norm_u)
                    if isinstance(verified_urls, set):
                        verified_urls.add(raw_u)

    seen_urls = set()
    for m in re.finditer(r"https?://[^\s)>\]\"'`]+", content):
        raw_u = m.group(0).rstrip(".,;:!?")
        if "<" in raw_u or ">" in raw_u or raw_u in seen_urls:
            continue
        seen_urls.add(raw_u)
        host_m = re.match(r"^https?://([^/:]+)", raw_u, re.IGNORECASE)
        host = (host_m.group(1) if host_m else "").strip("[]").lower()
        if not host or host in _PLAN_LOCAL_HOSTS or host.startswith("192.168.") or host.startswith("10."):
            continue
        if raw_u.lower().startswith("http://git.io/") or raw_u.lower().startswith("https://git.io/"):
            continue
        norm_u = raw_u.rstrip("/").lower()
        if norm_u in failed_map:
            errors.append(
                f"Unverified external URL '{raw_u}' failed verification ({failed_map[norm_u]}). "
                "Replace it with a verified URL or remove it."
            )
        elif verified_urls is not None and norm_u not in norm_verified:
            errors.append(
                f"Unverified external URL '{raw_u}' was not verified via web_search or fetch_url in this session."
            )

    # 3. Firewall SSH lockout check (scoped to command lines & fenced code blocks, ignoring prose/headings)
    cmd_lines = []
    in_fence = False
    for raw_ln in content.splitlines():
        st = raw_ln.strip()
        if st.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            if st and not st.startswith("#"):
                cmd_lines.append(raw_ln)
        elif st and not st.startswith("#") and re.search(r"(?:^|[;&|]\s*|run:\s*)(?:sudo\s+)?ufw\b", st, re.IGNORECASE):
            cmd_lines.append(raw_ln)
    cmd_text = "\n".join(cmd_lines)
    ufw_enable_m = re.search(r"\bufw\s+(?:--force\s+)?enable\b", cmd_text, re.IGNORECASE)
    if ufw_enable_m:
        prefix_before_enable = cmd_text[:ufw_enable_m.start()]
        if not re.search(r"\bufw\s+allow\s+(?:OpenSSH|ssh|22(?:/tcp)?)\b", prefix_before_enable, re.IGNORECASE):
            errors.append(
                "Unsafe firewall command: 'ufw enable' appears without allowing SSH first ('sudo ufw allow OpenSSH' or '22/tcp'), risking SSH lockout."
            )

    # 4. Blind remote pipe to shell
    if re.search(r"(?:curl|wget)[^\n|]*\|\s*(?:sudo\s+)?(?:ba)?sh\b|(?:ba)?sh\s+<\(\s*(?:curl|wget)\b", content, re.IGNORECASE):
        errors.append(
            "Unsafe remote script execution ('curl/wget | bash' or process substitution). Verify the script URL with fetch_url and instruct downloading + inspecting the script before executing."
        )

    # 5. Publicly exposed admin/panel Docker bindings (e.g. -p 8000:8000 without 127.0.0.1:)
    for pm in re.finditer(r"docker\s+run[^\n]*(?:^|\s)-p\s+(?:(0\.0\.0\.0):)?(\d{2,5}):(\d{2,5})\b", content, re.IGNORECASE):
        bind_ip, hp, cp = pm.group(1), pm.group(2), pm.group(3)
        if bind_ip or hp in {"8000", "8080", "3000", "54321", "2053", "9000", "9090"}:
            errors.append(
                f"Unsafe public port binding ('-p {(bind_ip + ':') if bind_ip else ''}{hp}:{cp}') exposes management/admin service on public interfaces. Bind to '127.0.0.1:{hp}:{cp}' with an SSH tunnel or authenticated TLS proxy."
            )

    # 6. Stale year anchoring
    if cur_year >= 2026:
        stale_m = re.search(r"\b(?:options\s+available\s+in|best\b[^.\n]{0,40}\bin|as\s+of)\s+(202[0-5](?:/202[0-5])?)\b|\((202[0-5]/202[0-5])\)", content, re.IGNORECASE)
        if stale_m:
            bad_yr = stale_m.group(1) or stale_m.group(2)
            errors.append(
                f"Stale year framing ('{bad_yr}') does not match current system year {cur_year}. Verify current {cur_year} information via web_search/fetch_url."
            )

    # 7. Multi-option brochure bloat check
    option_headings = re.findall(r"(?im)^##+\s*(?:Option|Approach|Alternative)\s+[1-9]\b", content)
    if len(option_headings) >= 3:
        errors.append(
            f"Bloated multi-option plan ({len(option_headings)} competing options). Format plans concisely with: 1 Recommended Primary Path, Prerequisites, Verified Step-by-Step Commands, and 1 Fallback Option."
        )

    # 8. Primary-path host port collision & ufw firewall completeness check
    primary_section = re.split(r"(?im)^##+\s*(?:\d+\.\s*)?Fallback\b", content, maxsplit=1)[0]
    service_ports = {}
    configured_tunnel_ports = set()
    cur_service = "primary"
    in_code = False
    _KNOWN_SERVICES = ("caddy", "nginx", "xray", "vless", "sing-box", "hysteria", "hysteria2", "wireguard", "tuic", "shadowsocks", "marzban", "3x-ui")
    for raw_ln in primary_section.splitlines():
        st = raw_ln.strip()
        low = st.lower()
        if st.startswith("```"):
            in_code = not in_code
            continue
        if not in_code:
            for svc in _KNOWN_SERVICES:
                if svc in low and (st.startswith("#") or ":" in st or "install" in low or "config" in low):
                    cur_service = svc
                    break
            continue
        if not st or st.startswith("#"):
            continue

        # Identify explicit service block inside code/config
        line_svc = cur_service
        for svc in _KNOWN_SERVICES:
            if svc in low and ("docker" in low or "caddyfile" in low or "systemctl" in low or "config" in low):
                line_svc = svc
                cur_service = svc
                break

        # Detect Docker/host port bindings (ignore localhost-only 127.0.0.1 bindings)
        for dm in re.finditer(r"(?:^|\s)-p\s+(?:0\.0\.0\.0:)?(\d{2,5}):\d{2,5}\b", st):
            p_num = dm.group(1)
            if f"127.0.0.1:{p_num}:" not in st:
                service_ports.setdefault(p_num, set()).add(line_svc)
                if p_num not in {"22", "80"}:
                    configured_tunnel_ports.add(p_num)

        # Detect server listen / ListenPort config declarations
        if not re.search(r"\b(?:ufw|iptables|firewall|remote|server_addr|upstream|proxy_pass)\b", low):
            for pm in re.finditer(r'(?:"listen_port"|"port"|listenport|listen)\s*[:=]\s*"?(?:\[::\]|0\.0\.0\.0)?[:]?(\d{2,5})"?\b', st, re.IGNORECASE):
                p_num = pm.group(1)
                if f"127.0.0.1:{p_num}" not in st and f"localhost:{p_num}" not in st:
                    service_ports.setdefault(p_num, set()).add(line_svc)
                    if p_num not in {"22", "80"}:
                        configured_tunnel_ports.add(p_num)
            # Caddyfile block like `example.com:443 {` or `:443 {`
            cm = re.match(r"^(?:[A-Za-z0-9._-]+)?:(\d{2,5})\s*\{", st)
            if cm:
                p_num = cm.group(1)
                svc_tag = "caddy" if cur_service == "primary" else cur_service
                service_ports.setdefault(p_num, set()).add(svc_tag)

    for p_num, svcs in sorted(service_ports.items()):
        if len(svcs) >= 2:
            svc_list = ", ".join(sorted(svcs))
            errors.append(
                f"Port collision detected in primary plan: port {p_num} is bound by multiple services ({svc_list}). Remove the conflicting proxy or assign distinct ports."
            )

    if configured_tunnel_ports and re.search(r"\bufw\s+(?:allow|enable)\b", cmd_text, re.IGNORECASE):
        ufw_allowed = set(re.findall(r"\bufw\s+allow\s+(\d{2,5})(?:/(?:tcp|udp))?\b", cmd_text, re.IGNORECASE))
        missing_fw = sorted(p for p in configured_tunnel_ports if p not in ufw_allowed)
        if missing_fw:
            errors.append(
                f"Incomplete firewall rules: primary plan configures server port(s) {', '.join(missing_fw)} omitted from 'ufw allow' commands."
            )

    return {"ok": len(errors) == 0, "errors": errors}


_DEV_CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".java",
    ".rb", ".php", ".c", ".cpp", ".cc", ".h", ".hpp", ".sh", ".bash", ".zsh",
    ".json", ".yaml", ".yml", ".toml", ".sql",
}


def _is_code_or_config_file(path):
    """Returns True for source code, script, or structured config files (excludes prose/markdown docs)."""
    p = Path(path or "")
    return p.suffix.lower() in _DEV_CODE_EXTS or p.name.lower() in {"dockerfile", "makefile"}


def _validate_file_syntax(path, content):
    """
    Validates syntax immediately for .py (ast.parse), .json (json.loads), and .sh (bash -n).
    Returns None when valid or unsupported, or an error string starting with '[SYNTAX ERROR]'.
    """
    ext = Path(path or "").suffix.lower()
    if ext == ".py":
        try:
            ast.parse(content or "", filename=str(path))
            return None
        except SyntaxError as e:
            return f"[SYNTAX ERROR] Python syntax error in '{path}' at line {e.lineno}: {e.msg}"
    if ext == ".json":
        try:
            json.loads(content or "")
            return None
        except json.JSONDecodeError as e:
            return f"[SYNTAX ERROR] Invalid JSON in '{path}' at line {e.lineno}, col {e.colno}: {e.msg}"
    if ext in (".sh", ".bash"):
        bash_bin = shutil.which("bash")
        if bash_bin:
            try:
                res = subprocess.run(
                    [bash_bin, "-n"],
                    input=content or "",
                    text=True,
                    capture_output=True,
                    timeout=5,
                )
                if res.returncode != 0:
                    return f"[SYNTAX ERROR] Shell syntax error in '{path}': {(res.stderr or res.stdout).strip()}"
            except Exception:
                pass
    return None

def resolve_in_workspace(path_str):
    """Resolves a path string to ensure it is within the workspace root (unless allow_outside_workspace is enabled)."""
    try:
        expanded = os.path.expanduser(str(path_str))
        # Use os.path.abspath and Path.is_relative_to to prevent sibling-prefix escapes
        abs_path = Path(os.path.abspath(expanded))
        abs_root = Path(os.path.abspath(config.WORKSPACE_ROOT))
        if abs_path.is_relative_to(abs_root):
            return expanded
        if getattr(config, "ALLOW_OUTSIDE_WORKSPACE", False):
            return str(abs_path)
        return f"[ERROR] Path '{path_str}' is outside the allowed workspace: {config.WORKSPACE_ROOT}"
    except Exception:
        return f"[ERROR] Could not resolve path '{path_str}' due to OS error."
