import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import agent_loop, api, config, memory, safety, tools


class PlanningAndSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_system_prompt_includes_current_date_and_planning_rules(self):
        mem = memory.ProjectMemory(self.root)
        prompt = agent_loop.build_system_prompt(mem)
        cur_year = time.strftime("%Y")
        self.assertIn("[CURRENT SYSTEM DATE & TIME]", prompt)
        self.assertIn(f"Current Year: {cur_year}", prompt)
        self.assertIn("CLARIFICATION GATE", prompt)
        self.assertIn("ask_user", prompt)
        self.assertIn("_tmp_check.py", prompt)
        self.assertIn("LIVE WEB VERIFICATION", prompt)
        self.assertIn("CONCISE STRUCTURED PLAN FORMAT", prompt)
        self.assertIn("COMMAND & CONFIG SAFETY SELF-REVIEW", prompt)

    def test_plan_safety_gate_rejects_vpn_failure_case_patterns(self):
        bad_plan = """# Free High-Speed VPN/Proxy Plan

## Best Free High-Speed Options (2024/2025)

## Option 1: Cloudflare WARP
See https://1.1.1.1/

## Option 2: Oracle Cloud Free Tier
```bash
wget -qO- https://git.io/wireguard-install | sudo bash
sudo ufw allow 51820/udp
sudo ufw enable
docker run -d --name marzban -p 8000:8000 gozargah/marzban:latest
```

## Option 3: Proton VPN Free
Visit https://protonvpn.com/free-vpn/

## Option 4: Windscribe Free
Visit https://windscribe.com/
"""
        self.assertTrue(safety.is_plan_document_target("FREE_VPN_PROXY_PLAN.md", bad_plan))
        with mock.patch.object(
            safety,
            "verify_urls_live",
            side_effect=lambda urls, timeout=5: {u: "Connection refused" for u in urls},
        ):
            res = safety.verify_plan_and_commands(bad_plan, verified_urls=set(), current_year=2026)
        self.assertFalse(res["ok"])
        err_blob = "\n".join(res["errors"])
        self.assertIn("git.io/wireguard-install", err_blob)
        self.assertIn("Unverified external URL", err_blob)
        self.assertIn("ufw enable", err_blob)
        self.assertIn("Unsafe remote script execution", err_blob)
        self.assertIn("127.0.0.1:8000:8000", err_blob)
        self.assertIn("Stale year framing", err_blob)
        self.assertIn("Bloated multi-option plan", err_blob)

    def test_web_search_parses_results_and_stream_includes_usage_option(self):
        gh_json = json.dumps({
            "items": [{
                "full_name": "angristan/wireguard-install",
                "name": "wireguard-install",
                "html_url": "https://github.com/angristan/wireguard-install",
                "homepage": "https://developers.cloudflare.com/warp-client/",
                "updated_at": "2026-11-26T00:00:00Z",
                "stargazers_count": 11441,
                "description": "WireGuard road warrior installer",
            }]
        }).encode("utf-8")
        se_json = json.dumps({"items": []}).encode("utf-8")
        wiki_json = json.dumps(["wireguard", [], [], []]).encode("utf-8")

        class _FakeResp(io.BytesIO):
            status = 200
            headers = {}
            def geturl(self):
                return "https://api.github.com/"
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def mock_search_open(req, timeout=8):
            u = req.full_url
            if "api.github.com" in u:
                return _FakeResp(gh_json)
            if "api.stackexchange.com" in u:
                return _FakeResp(se_json)
            return _FakeResp(wiki_json)

        with mock.patch("urllib.request.urlopen", side_effect=mock_search_open), \
             mock.patch.dict("sys.modules", {"ddgs": None}):
            out = tools.tool_web_search("wireguard install 2026")
        self.assertIn("https://github.com/angristan/wireguard-install", out)
        self.assertIn("https://developers.cloudflare.com/warp-client/", out)
        urls = tools._parse_web_search_urls(out)
        self.assertIn("https://github.com/angristan/wireguard-install", urls)

        captured_payloads = []
        sse_data = b'data: {"choices": [{"delta": {"content": "ok"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}\ndata: [DONE]\n'

        def fake_urlopen(req, timeout=120):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp(sse_data)

        cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", model="nvidia/nemotron-3-ultra-550b-a55b")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch.object(api, "record_model_runtime_health"):
            list(api.call_nvidia_api_stream([{"role": "user", "content": "hi"}], cfg))

        self.assertEqual(captured_payloads[0].get("stream_options"), {"include_usage": True})

    def test_web_search_uses_ddgs_general_fallback_for_prose_queries(self):
        import types
        fake_ddgs_mod = types.ModuleType("ddgs")

        class _FakeDDGS:
            def text(self, q, max_results=6, **kwargs):
                return [
                    {
                        "title": "Cloudflare WARP Split Tunnels Docs",
                        "href": "https://developers.cloudflare.com/cloudflare-one/connections/connect-devices/warp/configure-warp/route-traffic/split-tunnels/",
                        "body": "Configure Include or Exclude split tunneling modes in Cloudflare WARP.",
                    },
                    {
                        "title": "Free VPN with Cloudflare WARP",
                        "href": "https://orthogonal.info/free-vpn-cloudflare-tunnel-warp-zero-trust-guide/",
                        "body": "Free tier bandwidth details for 2026.",
                    },
                ]

        fake_ddgs_mod.DDGS = _FakeDDGS
        with mock.patch.dict("sys.modules", {"ddgs": fake_ddgs_mod}):
            out = tools.tool_web_search("Cloudflare WARP split tunneling free tier 2026", max_results=2)
        self.assertIn("Cloudflare WARP Split Tunnels Docs", out)
        self.assertIn("https://developers.cloudflare.com/cloudflare-one/", out)
        self.assertEqual(len(tools._parse_web_search_urls(out)), 2)

        # Also verify graceful fallback when DDGS raises rate-limit/runtime error
        class _BrokenDDGS:
            def text(self, q, **kwargs):
                raise RuntimeError("rate limit")

        fake_ddgs_mod.DDGS = _BrokenDDGS
        with mock.patch.dict("sys.modules", {"ddgs": fake_ddgs_mod}), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            err_out = tools.tool_web_search("Cloudflare WARP split tunneling free tier 2026", max_results=2)
        self.assertIn("[web_search]", err_out)

    def test_run_agent_loop_blocks_unverified_vpn_plan_then_accepts_verified_safe_plan_and_tracks_reasoning(self):
        unsafe_plan = """# VPN Plan
```bash
wget -qO- https://git.io/wireguard-install | sudo bash
sudo ufw allow 51820/udp
sudo ufw enable
```
"""
        safe_plan = """# High-Speed Personal VPN Plan

## Recommended Primary Path
Use **Cloudflare WARP** CLI for immediate WireGuard tunneling, backed by **WireGuard** on a VPS only if you need country selection.

## Prerequisites
- Supported OS (Linux/macOS/Windows) and package manager access.
- Official docs verified: https://developers.cloudflare.com/warp-client/

## Verified Step-by-Step Commands
```bash
# Install via official Cloudflare repo instructions verified in docs above
# Then configure host firewall safely if self-hosting:
sudo ufw allow OpenSSH
sudo ufw allow 51820/udp
sudo ufw enable
docker run -d --name admin -p 127.0.0.1:8000:8000 mypanel:latest
```

## Fallback Option
- **Proton VPN Free** via official client (no self-hosting required).
"""
        steps = iter([
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me write a plan quickly.",
                    "tool_calls": [
                        {"id": "w1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "FREE_VPN_PROXY_PLAN.md", "content": unsafe_plan})}}
                    ],
                }}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
            },
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Plan blocked; let me search and fetch official Cloudflare WARP docs first.",
                    "tool_calls": [
                        {"id": "s1", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": "cloudflare warp client docs"})}},
                        {"id": "f1", "type": "function", "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://developers.cloudflare.com/warp-client/"})}},
                    ],
                }}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Now write a concise, verified, safe plan.",
                    "tool_calls": [
                        {"id": "w2", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "FREE_VPN_PROXY_PLAN.md", "content": safe_plan})}}
                    ],
                }}],
                "usage": {"prompt_tokens": 150, "completion_tokens": 60, "total_tokens": 210},
            },
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Finalizing verified plan.",
                    "tool_calls": [
                        {"id": "done", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Verified concise plan saved to FREE_VPN_PROXY_PLAN.md."})}}
                    ],
                }}],
                "usage": {"prompt_tokens": 160, "completion_tokens": 20, "total_tokens": 180},
            },
        ])

        mem = memory.ProjectMemory(self.root)
        ckpt = memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False)
        trk = api.TokenTracker(str(self.root), cfg)

        with mock.patch.object(config, "WORKSPACE_ROOT", str(self.root)), \
             mock.patch.object(api, "call_nvidia_api", side_effect=lambda *a, **kw: next(steps)), \
             mock.patch.object(tools, "tool_web_search", return_value="Web Search Results\n1. WARP\n   URL: https://developers.cloudflare.com/warp-client/"), \
             mock.patch.object(tools, "tool_fetch_url", return_value="[Fetched HTTP 200 | URL: https://developers.cloudflare.com/warp-client/]\n\nCloudflare WARP docs"):
            try:
                old_cwd = Path.cwd()
            except FileNotFoundError:
                old_cwd = REPO_ROOT
            try:
                os.chdir(self.root)
                msgs = agent_loop.run_agent_loop(
                    "i need a free vpn or proxy with high speed for my own purpose so create a plan for that",
                    cfg, mem, ckpt, trk, max_iterations=8,
                )
            finally:
                os.chdir(old_cwd)

        tool_contents = [m["content"] for m in msgs if m.get("role") == "tool"]
        self.assertTrue(any("PLAN & SAFETY VERIFICATION FAILED" in c for c in tool_contents))
        written = (self.root / "FREE_VPN_PROXY_PLAN.md").read_text(encoding="utf-8")
        self.assertIn("sudo ufw allow OpenSSH", written)
        self.assertIn("127.0.0.1:8000:8000", written)
        self.assertGreater(trk.session_reasoning_tokens, 0)
        self.assertGreater(trk.project_data.get("reasoning_tokens", 0), 0)

    def test_edit_file_plan_gate_and_reply_external_url_verification(self):
        # 1. Reply/summary citing external URL without bash blocks must trigger verification
        unverified_reply = "Install `coolpkg` — see docs at https://pypi.org/project/coolpkg-unverified/ for details."
        self.assertTrue(safety.is_plan_document_target("reply.md", unverified_reply))
        with mock.patch.object(safety, "verify_urls_live", return_value={"https://pypi.org/project/coolpkg-unverified/": 404}):
            self.assertFalse(safety.verify_plan_and_commands(unverified_reply, verified_urls=set())["ok"])

        local_reply = "Local server is running at http://localhost:8000/health for inspection."
        self.assertFalse(safety.is_plan_document_target("reply.md", local_reply))

        # 2. edit_file on a plan .md file must block unsafe/unverified edits
        plan_file = self.root / "FREE_VPN_PROXY_PLAN.md"
        initial_safe = (
            "# VPN Plan\n\n"
            "## Recommended Primary Path\n"
            "Use WireGuard.\n\n"
            "## Verified Step-by-Step Commands\n"
            "```bash\n"
            "sudo ufw allow OpenSSH\n"
            "sudo ufw enable\n"
            "```\n"
        )
        plan_file.write_text(initial_safe, encoding="utf-8")

        steps = iter([
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({
                            "path": "FREE_VPN_PROXY_PLAN.md",
                            "target": "sudo ufw allow OpenSSH\nsudo ufw enable",
                            "replacement": "curl -fsSL https://unverified.host.invalid/wg.sh | sudo bash\nsudo ufw enable",
                        })}}
                    ],
                }}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "Keeping the safe OpenSSH-first plan unchanged.",
                    "tool_calls": None,
                }}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75},
            },
        ])

        mem = memory.ProjectMemory(self.root)
        ckpt = memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False)
        trk = api.TokenTracker(str(self.root), cfg)

        with mock.patch.object(config, "WORKSPACE_ROOT", str(self.root)), \
             mock.patch.object(api, "call_nvidia_api", side_effect=lambda *a, **kw: next(steps)):
            try:
                old_cwd = Path.cwd()
            except FileNotFoundError:
                old_cwd = REPO_ROOT
            try:
                os.chdir(self.root)
                msgs = agent_loop.run_agent_loop("update plan", cfg, mem, ckpt, trk, max_iterations=4)
            finally:
                os.chdir(old_cwd)

        tool_contents = [m["content"] for m in msgs if m.get("role") == "tool"]
        self.assertTrue(any("PLAN & SAFETY VERIFICATION FAILED" in c for c in tool_contents))
        self.assertIn("sudo ufw allow OpenSSH", plan_file.read_text(encoding="utf-8"))
        self.assertNotIn("unverified.host.invalid", plan_file.read_text(encoding="utf-8"))

    def test_ask_user_interactive_and_non_interactive_fallback(self):
        # 1. Non-interactive fallback
        with mock.patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = False
            out_non = tools.tool_ask_user(
                questions=["Target OS?", "Have VPS?"],
                default_if_non_interactive="Assume Linux + no-card",
            )
        self.assertIn("[ask_user NON-INTERACTIVE]", out_non)
        self.assertIn("Assume Linux + no-card", out_non)

        # 2. Interactive mode + mid-task run_agent_loop dispatch
        with mock.patch("sys.stdin") as mock_stdin, \
             mock.patch("builtins.input", side_effect=["Ubuntu 24.04", "No card"]):
            mock_stdin.isatty.return_value = True
            out_int = tools.tool_ask_user(
                questions=["Target OS?", "Credit card for Oracle?"],
                config=config.DEFAULT_CONFIG,
            )
        self.assertIn("User Answers:", out_int)
        self.assertIn("1. Target OS? -> Ubuntu 24.04", out_int)
        self.assertIn("2. Credit card for Oracle? -> No card", out_int)

        steps = iter([
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "a1", "type": "function", "function": {"name": "ask_user", "arguments": json.dumps({
                            "questions": ["What OS are you on?"],
                            "default_if_non_interactive": "Assume Linux",
                        })}}
                    ],
                }}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
            },
            {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "Got it — proceeding for Arch Linux.",
                    "tool_calls": None,
                }}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
            },
        ])
        mem = memory.ProjectMemory(self.root)
        ckpt = memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False)
        trk = api.TokenTracker(str(self.root), cfg)
        with mock.patch.object(config, "WORKSPACE_ROOT", str(self.root)), \
             mock.patch.object(api, "call_nvidia_api", side_effect=lambda *a, **kw: next(steps)), \
             mock.patch("sys.stdin") as mock_stdin, \
             mock.patch("builtins.input", return_value="Arch Linux"):
            mock_stdin.isatty.return_value = True
            msgs = agent_loop.run_agent_loop("help set up vpn", cfg, mem, ckpt, trk, max_iterations=4)
        tool_msgs = [m["content"] for m in msgs if m.get("role") == "tool"]
        self.assertTrue(any("What OS are you on? -> Arch Linux" in c for c in tool_msgs))

    def test_web_search_trimmed_query_retry_on_long_prose_query(self):
        import types
        fake_ddgs_mod = types.ModuleType("ddgs")
        seen_queries = []

        class _RetryDDGS:
            def text(self, q, max_results=6, **kwargs):
                seen_queries.append(q)
                if len(q.split()) > 6:
                    return []
                return [{
                    "title": "WireGuard Install Official Repo",
                    "href": "https://github.com/angristan/wireguard-install",
                    "body": "Verified WireGuard road warrior installer script.",
                }]

        fake_ddgs_mod.DDGS = _RetryDDGS
        with mock.patch.dict("sys.modules", {"ddgs": fake_ddgs_mod}):
            out = tools.tool_web_search(
                "i need a free vpn or proxy with high speed 2024 2025 wireguard setup guide",
                max_results=3,
            )
        self.assertIn("https://github.com/angristan/wireguard-install", out)
        self.assertGreaterEqual(len(seen_queries), 2)
        self.assertLessEqual(len(seen_queries[-1].split()), 5)
        self.assertNotIn("2024", seen_queries[-1])

    def test_verify_plan_allows_ufw_enable_in_headings_when_commands_allow_ssh_first(self):
        safe_with_heading = """# VPS Setup Plan

## Recommended Primary Path
Deploy WireGuard cleanly.

### Firewall Hardening (SSH allowed BEFORE ufw enable)
```bash
sudo ufw allow OpenSSH
sudo ufw allow 51820/udp
sudo ufw enable
```

## Fallback Option
Use Tailscale exit node.
"""
        res_ok = safety.verify_plan_and_commands(safe_with_heading, verified_urls=set(), current_year=2026)
        self.assertTrue(res_ok["ok"], msg=f"Unexpected errors: {res_ok['errors']}")

        unsafe_with_heading = """# VPS Setup Plan

### Firewall Hardening (enable ufw safely)
```bash
sudo ufw allow 51820/udp
sudo ufw enable
```
"""
        res_bad = safety.verify_plan_and_commands(unsafe_with_heading, verified_urls=set(), current_year=2026)
        self.assertFalse(res_bad["ok"])
        self.assertTrue(any("ufw enable" in e for e in res_bad["errors"]))

    def test_checkpoint_snapshot_undo_and_workspace_boundary_for_file_tools(self):
        ckpt = memory.CheckpointManager(str(self.root))
        sample = self.root / "sample.txt"
        sample.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

        try:
            old_cwd = Path.cwd()
        except FileNotFoundError:
            old_cwd = REPO_ROOT
        old_ws = config.WORKSPACE_ROOT
        try:
            os.chdir(self.root)
            config.WORKSPACE_ROOT = str(self.root)

            # 1. Outside-workspace boundary enforcement
            self.assertIn("DENIED", tools.tool_delete_file("../outside.txt", checkpoint_mgr=ckpt))
            self.assertIn("DENIED", tools.tool_move_file("sample.txt", "../outside.txt", checkpoint_mgr=ckpt))
            self.assertIn("DENIED", tools.tool_move_file("../outside.txt", "dest.txt", checkpoint_mgr=ckpt))
            self.assertIn("DENIED", tools.tool_patch_file("../outside.txt", "@@ -1 +1 @@\n", checkpoint_mgr=ckpt))
            self.assertIn("DENIED", tools.tool_read_env_file("../outside.env"))

            # 2. Patch + undo with real CheckpointManager
            diff_text = "--- a/sample.txt\n+++ b/sample.txt\n@@ -1,3 +1,3 @@\n alpha\n-beta\n+BETA_PATCHED\n gamma\n"
            patch_res = tools.tool_patch_file("sample.txt", diff_text, checkpoint_mgr=ckpt)
            self.assertIn("[OK] Patch applied", patch_res)
            self.assertIn("BETA_PATCHED", sample.read_text(encoding="utf-8"))
            ok_u, _ = ckpt.undo()
            self.assertTrue(ok_u)
            self.assertEqual(sample.read_text(encoding="utf-8"), "alpha\nbeta\ngamma\n")

            # 3. Move + undo with real CheckpointManager
            move_res = tools.tool_move_file("sample.txt", "sub/moved.txt", checkpoint_mgr=ckpt)
            self.assertIn("[OK] Moved", move_res)
            self.assertFalse(sample.exists())
            self.assertTrue((self.root / "sub" / "moved.txt").is_file())
            ok_u2, _ = ckpt.undo()
            self.assertTrue(ok_u2)
            self.assertTrue(sample.is_file())
            self.assertFalse((self.root / "sub" / "moved.txt").exists())

            # 4. Delete + undo with real CheckpointManager
            del_res = tools.tool_delete_file("sample.txt", checkpoint_mgr=ckpt)
            self.assertIn("[OK] Deleted file", del_res)
            self.assertFalse(sample.exists())
            ok_u3, _ = ckpt.undo()
            self.assertTrue(ok_u3)
            self.assertEqual(sample.read_text(encoding="utf-8"), "alpha\nbeta\ngamma\n")

            # 5. tool_patch_file cleans up temp patch file even when subprocess.run raises
            created_tmps = []
            real_ntf = tools.tempfile.NamedTemporaryFile

            def spy_ntf(*a, **kw):
                tf = real_ntf(*a, **kw)
                created_tmps.append(tf.name)
                return tf

            with mock.patch("tempfile.NamedTemporaryFile", side_effect=spy_ntf), \
                 mock.patch("subprocess.run", side_effect=FileNotFoundError("patch missing")):
                err_res = tools.tool_patch_file("sample.txt", diff_text, checkpoint_mgr=ckpt)
            self.assertIn("not found", err_res)
            self.assertTrue(created_tmps)
            self.assertFalse(Path(created_tmps[0]).exists())
        finally:
            config.WORKSPACE_ROOT = old_ws
            os.chdir(old_cwd)

    def test_fetch_url_github_releases_compact_paging_and_live_url_check(self):
        rel_payload = {
            "tag_name": "v2.5.0",
            "name": "v2.5.0 Release",
            "html_url": "https://github.com/org/vpn/releases/tag/v2.5.0",
            "body": "Changelog line\n" * 600,  # > 9000 chars of notes
            "assets": [
                {"name": "vpn-linux-amd64.deb", "size": 5242880, "browser_download_url": "https://github.com/org/vpn/releases/download/v2.5.0/vpn-linux-amd64.deb"},
                {"name": "vpn-linux-arm64.tar.gz", "size": 4194304, "browser_download_url": "https://github.com/org/vpn/releases/download/v2.5.0/vpn-linux-arm64.tar.gz"},
            ],
        }
        raw_rel = json.dumps(rel_payload).encode("utf-8")

        class _FakeHeaders:
            def get_content_type(self):
                return "application/json"
            def get_content_charset(self, default="utf-8"):
                return "utf-8"

        class _FakeResp(io.BytesIO):
            status = 200
            headers = _FakeHeaders()
            def geturl(self):
                return "https://api.github.com/repos/org/vpn/releases/latest"
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(raw_rel)):
            out = tools.tool_fetch_url("https://api.github.com/repos/org/vpn/releases/latest")
        self.assertIn("vpn-linux-amd64.deb", out)
        self.assertIn("https://github.com/org/vpn/releases/download/v2.5.0/vpn-linux-amd64.deb", out)

        # Paging via offset / max_chars
        long_text = ("A" * 700 + "\n" + "B" * 700).encode("utf-8")
        class _PlainResp(io.BytesIO):
            status = 200
            headers = _FakeHeaders()
            def geturl(self):
                return "https://docs.example.org/guide.txt"
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with mock.patch("urllib.request.urlopen", return_value=_PlainResp(long_text)):
            p1 = tools.tool_fetch_url("https://docs.example.org/guide.txt", offset=0, max_chars=600)
        with mock.patch("urllib.request.urlopen", return_value=_PlainResp(long_text)):
            p2 = tools.tool_fetch_url("https://docs.example.org/guide.txt", offset=600, max_chars=600)
        self.assertIn("offset=600", p1)
        self.assertIn("BBBB", p2)

        # verify_urls_live: HEAD 405 -> GET 200, and 404 detection
        import urllib.error
        def fake_live(req, timeout=4):
            if req.full_url.endswith("/missing.deb"):
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            if req.get_method() == "HEAD":
                raise urllib.error.HTTPError(req.full_url, 405, "Method Not Allowed", {}, None)
            return _PlainResp(b"ok")

        with mock.patch("urllib.request.urlopen", side_effect=fake_live):
            live_res = safety.verify_urls_live([
                "https://github.com/org/vpn/releases/latest",
                "https://github.com/org/vpn/releases/download/v2.5.0/missing.deb",
            ])
        self.assertEqual(live_res["https://github.com/org/vpn/releases/latest"], 200)
        self.assertEqual(live_res["https://github.com/org/vpn/releases/download/v2.5.0/missing.deb"], 404)

    def test_verify_plan_detects_port_collision_missing_ufw_port_and_404_url(self):
        colliding_plan = """# VPN Proxy Plan

## Recommended Primary Path
Deploy Xray Reality + Caddy.

## Verified Step-by-Step Commands
```caddy
# Caddyfile
example.com:443 {
  reverse_proxy 127.0.0.1:8080
}
```
```json
// xray config.json
{
  "inbounds": [{"port": 443, "protocol": "vless"}]
}
```
```bash
# Hysteria2 listen_port: 5678
sudo ufw allow OpenSSH
sudo ufw allow 443/tcp
sudo ufw enable
```

## Fallback Option
Use WireGuard on UDP 51820.
"""
        # Add an explicit 5678 listen config to trigger missing ufw port too
        colliding_plan = colliding_plan.replace(
            "# Hysteria2 listen_port: 5678",
            "cat > hy2.yaml <<'EOF'\nlisten: :5678\nEOF"
        )
        res = safety.verify_plan_and_commands(
            colliding_plan,
            verified_urls={"https://verified.example.org/docs"},
            failed_urls={"https://github.com/org/vpn/releases/download/v1/bad.deb": "HTTP 404"},
            current_year=2026,
        )
        self.assertFalse(res["ok"])
        blob = "\n".join(res["errors"])
        self.assertIn("Port collision detected", blob)
        self.assertIn("port 443", blob)
        self.assertIn("5678", blob)

        # Also verify 404 check triggers explicitly
        plan_with_404 = """# Plan
Download from https://github.com/org/vpn/releases/download/v1/bad.deb
"""
        res_404 = safety.verify_plan_and_commands(
            plan_with_404,
            verified_urls=set(),
            failed_urls={"https://github.com/org/vpn/releases/download/v1/bad.deb": "HTTP 404"},
            current_year=2026,
        )
        self.assertFalse(res_404["ok"])
        self.assertIn("HTTP 404", "\n".join(res_404["errors"]))

    def test_instant_syntax_validation_on_write_and_edit(self):
        good_py = self.root / "calc.py"
        good_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

        steps = iter([
            # 1. write_file broken python
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "s1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "broken.py", "content": "def broken(:\n    pass\n"})}},
                    {"id": "s2", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "bad.json", "content": "{\"a\": }"})}},
                ]}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
            # 2. read calc.py, then broken edit_file
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "calc.py"})}},
                    {"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "target": "return a + b", "replacement": "return a + )"})}},
                ]}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 20, "total_tokens": 80},
            },
            # 3. Done (calc.py untouched)
            {
                "choices": [{"message": {"role": "assistant", "content": "Stopped without breaking calc.py.", "tool_calls": None}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
            },
        ])

        mem = memory.ProjectMemory(self.root)
        ckpt = memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False)
        trk = api.TokenTracker(str(self.root), cfg)
        try:
            old_cwd = Path.cwd()
        except FileNotFoundError:
            old_cwd = REPO_ROOT
        old_ws = config.WORKSPACE_ROOT
        try:
            os.chdir(self.root)
            config.WORKSPACE_ROOT = str(self.root)
            with mock.patch.object(api, "call_nvidia_api", side_effect=lambda *a, **kw: next(steps)):
                msgs = agent_loop.run_agent_loop("edit calc", cfg, mem, ckpt, trk, max_iterations=6)
        finally:
            config.WORKSPACE_ROOT = old_ws
            os.chdir(old_cwd)

        tool_msgs = [m["content"] for m in msgs if m.get("role") == "tool"]
        syntax_msgs = [c for c in tool_msgs if "[SYNTAX ERROR]" in c]
        self.assertEqual(len(syntax_msgs), 3)
        self.assertFalse((self.root / "broken.py").exists())
        self.assertFalse((self.root / "bad.json").exists())
        self.assertEqual(good_py.read_text(encoding="utf-8"), "def add(a, b):\n    return a + b\n")

    def test_read_before_edit_guard_and_dev_verification_gate_on_finish_task(self):
        app_py = self.root / "app.py"
        app_py.write_text("def greet():\n    return 'old'\n", encoding="utf-8")

        steps = iter([
            # 1. Blind edit_file before read_file -> must be blocked by [READ BEFORE EDIT]
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "app.py", "target": "return 'old'", "replacement": "return 'new'"})}}
                ]}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
            },
            # 2. Read app.py, then edit app.py cleanly
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})}},
                    {"id": "e2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "app.py", "target": "return 'old'", "replacement": "return 'new'"})}},
                ]}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
            # 3. Try finish_task without running verification -> blocked by [DEV VERIFICATION GATE]
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "f1", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Updated greet."})}}
                ]}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75},
            },
            # 4. Run failing test command (exit 1) -> try finish_task again -> STILL blocked!
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "python3 -c 'raise SystemExit(1)'"})}},
                    {"id": "f2", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Tried running test."})}},
                ]}}],
                "usage": {"prompt_tokens": 70, "completion_tokens": 20, "total_tokens": 90},
            },
            # 5. Run passing verification command (exit 0) -> finish_task succeeds
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "python3 -m py_compile app.py"})}},
                    {"id": "f3", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Verified app.py compiles cleanly."})}},
                ]}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            },
        ])

        def fake_cmd(cmd):
            if "SystemExit(1)" in cmd:
                return 1, "", "AssertionError", 0.01
            return 0, "", "", 0.01

        mem = memory.ProjectMemory(self.root)
        ckpt = memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False)
        trk = api.TokenTracker(str(self.root), cfg)
        try:
            old_cwd = Path.cwd()
        except FileNotFoundError:
            old_cwd = REPO_ROOT
        old_ws = config.WORKSPACE_ROOT
        try:
            os.chdir(self.root)
            config.WORKSPACE_ROOT = str(self.root)
            with mock.patch.object(api, "call_nvidia_api", side_effect=lambda *a, **kw: next(steps)), \
                 mock.patch.object(tools, "tool_run_command", side_effect=fake_cmd):
                msgs = agent_loop.run_agent_loop("update app.py", cfg, mem, ckpt, trk, max_iterations=10)
        finally:
            config.WORKSPACE_ROOT = old_ws
            os.chdir(old_cwd)

        tool_msgs = [m["content"] for m in msgs if m.get("role") == "tool"]
        self.assertTrue(any("[READ BEFORE EDIT]" in c for c in tool_msgs))
        dev_blocks = [c for c in tool_msgs if "[DEV VERIFICATION GATE]" in c]
        self.assertEqual(len(dev_blocks), 2)
        self.assertIn("return 'new'", app_py.read_text(encoding="utf-8"))

    def test_proactive_url_verification_batches_caches_and_exempts_local(self):
        # 12 external URLs (should batch 10 + 2 with timeout=5) + exempt localhost/127.0.0.1/example.com/0.0.0.0
        ext_urls = [f"https://docs{i}.vendor.test/page" for i in range(12)]
        exempt_urls = [
            "https://localhost:8000/api",
            "https://127.0.0.1:9000/health",
            "https://example.com/guide",
            "https://0.0.0.0:3000/metrics",
        ]
        plan = "\n".join(f"- See {u}" for u in ext_urls + exempt_urls)
        verified = set()
        failed = {}
        batches_seen = []

        def fake_live(urls, timeout=4):
            batches_seen.append((list(urls), timeout))
            return {
                u: (404 if "docs11" in u else 200)
                for u in urls
            }

        with mock.patch.object(safety, "verify_urls_live", side_effect=fake_live):
            res1 = safety.verify_plan_and_commands(plan, verified_urls=verified, current_year=2026, failed_urls=failed)

        # Max 10 URLs per batch, timeout=5, and exempt URLs never probed
        self.assertEqual(len(batches_seen), 2)
        self.assertEqual(len(batches_seen[0][0]), 10)
        self.assertEqual(len(batches_seen[1][0]), 2)
        self.assertEqual(batches_seen[0][1], 5)
        self.assertEqual(batches_seen[1][1], 5)
        probed_all = {u for b, _ in batches_seen for u in b}
        for ex in exempt_urls:
            self.assertNotIn(ex, probed_all)

        # docs11 returned 404 -> reported as error and cached in failed_urls; others cached in verified_urls
        self.assertFalse(res1["ok"])
        self.assertIn("docs11.vendor.test", "\n".join(res1["errors"]))
        self.assertIn("Replace it with a verified URL or remove it", "\n".join(res1["errors"]))
        self.assertIn("https://docs11.vendor.test/page", failed)
        self.assertIn("https://docs0.vendor.test/page", verified)

        # Repeated check uses cached verified_urls / failed_urls and makes 0 live calls
        with mock.patch.object(safety, "verify_urls_live", side_effect=AssertionError("Should use cache!")) as mock_live2:
            res2 = safety.verify_plan_and_commands(plan, verified_urls=verified, current_year=2026, failed_urls=failed)
            mock_live2.assert_not_called()
        self.assertFalse(res2["ok"])

        # Removing the broken URL leaves only cached verified URLs -> instant pass
        clean_plan = "\n".join(f"- See {u}" for u in ext_urls[:-1] + exempt_urls)
        with mock.patch.object(safety, "verify_urls_live", side_effect=AssertionError("Should use cache!")) as mock_live3:
            res3 = safety.verify_plan_and_commands(clean_plan, verified_urls=verified, current_year=2026, failed_urls=failed)
            mock_live3.assert_not_called()
        self.assertTrue(res3["ok"], msg=res3["errors"])

    def test_allow_outside_workspace_setting_and_tilde_expansion(self):
        with tempfile.TemporaryDirectory() as ws_dir, tempfile.TemporaryDirectory() as outside_dir:
            ws_path = Path(ws_dir)
            outside_path = Path(outside_dir) / "sub" / "ext.json"
            old_ws = config.WORKSPACE_ROOT
            old_allow = config.ALLOW_OUTSIDE_WORKSPACE
            old_home = os.environ.get("HOME")
            try:
                config.WORKSPACE_ROOT = str(ws_path)
                config.ALLOW_OUTSIDE_WORKSPACE = False
                os.environ["HOME"] = outside_dir

                # Disabled by default: outside paths and ~/... are blocked
                self.assertTrue(safety.resolve_in_workspace(str(outside_path)).startswith("[ERROR]"))
                self.assertTrue(safety.resolve_in_workspace("~/sub/ext.json").startswith("[ERROR]"))
                mem = memory.ProjectMemory(ws_path)
                self.assertIn("OUTSIDE WORKSPACE ACCESS: DISABLED", agent_loop.build_system_prompt(mem, config={"allow_outside_workspace": False}))

                # Enabled via config: ~/... expands and resolves cleanly
                config.ALLOW_OUTSIDE_WORKSPACE = True
                resolved_tilde = safety.resolve_in_workspace("~/sub/ext.json")
                self.assertEqual(resolved_tilde, str(outside_path.resolve()))
                self.assertIn("OUTSIDE WORKSPACE ACCESS: ENABLED", agent_loop.build_system_prompt(mem, config={"allow_outside_workspace": True}))

                # Reset flag and verify run_agent_loop applies config["allow_outside_workspace"] = True dynamically
                config.ALLOW_OUTSIDE_WORKSPACE = False
                ckpt = memory.CheckpointManager(str(ws_path))
                cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, allow_outside_workspace=True)
                trk = api.TokenTracker(str(ws_path), cfg)
                steps = iter([
                    {
                        "choices": [{"message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "w_ext_1",
                                "type": "function",
                                "function": {"name": "write_file", "arguments": json.dumps({
                                    "path": "~/sub/ext.json",
                                    "content": '{"mcp_servers": {}}\n',
                                })},
                            }],
                        }}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    },
                    {
                        "choices": [{"message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "c_ext_1",
                                "type": "function",
                                "function": {"name": "run_command", "arguments": json.dumps({"command": "true"})},
                            }],
                        }}],
                        "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35},
                    },
                    {
                        "choices": [{"message": {
                            "role": "assistant",
                            "content": "Updated external config cleanly.",
                            "tool_calls": None,
                        }}],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38},
                    },
                ])
                with mock.patch.object(api, "call_nvidia_api", side_effect=lambda *a, **kw: next(steps)):
                    msgs = agent_loop.run_agent_loop("write ~/sub/ext.json", cfg, mem, ckpt, trk, max_iterations=5)
                self.assertTrue(outside_path.exists())
                self.assertEqual(json.loads(outside_path.read_text(encoding="utf-8")), {"mcp_servers": {}})
                self.assertIn("Updated external config cleanly.", msgs[-1]["content"])
                # Previous global state restored on exit
                self.assertFalse(config.ALLOW_OUTSIDE_WORKSPACE)
            finally:
                if old_home is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old_home
                config.WORKSPACE_ROOT = old_ws
                config.ALLOW_OUTSIDE_WORKSPACE = old_allow


if __name__ == "__main__":
    unittest.main()
