import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core.tools import tool_web_search, _trim_search_query, _SEARCH_STOPWORDS


class _FakeHTTPResp(io.BytesIO):
    def __init__(self, payload_obj):
        super().__init__(json.dumps(payload_obj).encode("utf-8"))
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class WebSearchTests(unittest.TestCase):
    def test_ddgs_mocked_returns_deduplicated_results(self):
        fake_rows = [
            {
                "title": "Python Docs",
                "href": "https://docs.python.org/3/",
                "body": "Official Python documentation reference.",
            },
            {
                "title": "Python Docs Duplicate",
                "href": "https://docs.python.org/3",
                "body": "Duplicate trailing-slash URL should be skipped.",
            },
            {
                "title": "PyPI Packaging",
                "href": "https://packaging.python.org/",
                "body": "Packaging Python Projects guide.",
            },
        ]
        fake_client = mock.MagicMock()
        fake_client.text.return_value = fake_rows
        fake_ddgs_mod = types.SimpleNamespace(DDGS=mock.MagicMock(return_value=fake_client))

        with mock.patch.dict(sys.modules, {"ddgs": fake_ddgs_mod}), \
             mock.patch.dict("os.environ", {"TAVILY_API_KEY": ""}, clear=False), \
             mock.patch("urllib.request.urlopen", side_effect=AssertionError("Fallback HTTP should not be needed")):
            out = tool_web_search("python packaging", max_results=3)

        self.assertIn("Web Search Results for: python packaging", out)
        self.assertIn("1. Python Docs", out)
        self.assertIn("URL: https://docs.python.org/3/", out)
        self.assertIn("2. PyPI Packaging", out)
        self.assertNotIn("Python Docs Duplicate", out)

    def test_trim_search_query_and_long_query_auto_trim_retry(self):
        trimmed = _trim_search_query(
            "please help me find how to configure the cloudflare warp split tunnel on linux 2025",
            max_words=5,
        )
        self.assertEqual(trimmed, "find configure cloudflare warp split")
        self.assertEqual(_trim_search_query("how to for the", max_words=5), "how to for the")

        calls = []

        def _text_side_effect(q, **kwargs):
            calls.append((q, kwargs))
            if q == trimmed:
                return [
                    {
                        "title": "Cloudflare WARP Split Tunnels",
                        "href": "https://developers.cloudflare.com/warp-client/",
                        "body": "Configure WARP split tunnels on Linux.",
                    }
                ]
            return []

        fake_client = mock.MagicMock()
        fake_client.text.side_effect = _text_side_effect
        fake_ddgs_mod = types.SimpleNamespace(DDGS=mock.MagicMock(return_value=fake_client))

        long_query = "please help me find how to configure the cloudflare warp split tunnel on linux 2025"
        with mock.patch.dict(sys.modules, {"ddgs": fake_ddgs_mod}), \
             mock.patch.dict("os.environ", {"TAVILY_API_KEY": ""}, clear=False), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("no fallback needed")):
            out = tool_web_search(long_query, max_results=4)

        self.assertTrue(any(q == long_query for q, _ in calls))
        self.assertTrue(any(q == trimmed for q, _ in calls))
        self.assertIn("https://developers.cloudflare.com/warp-client/", out)

    def test_fallback_chain_github_stackexchange_wikipedia_and_empty(self):
        def _fake_urlopen(req, timeout=8):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "api.github.com/search/repositories" in url:
                return _FakeHTTPResp({
                    "items": [
                        {
                            "full_name": "org/awesome-tool",
                            "name": "awesome-tool",
                            "html_url": "https://github.com/org/awesome-tool",
                            "updated_at": "2026-01-10T00:00:00Z",
                            "stargazers_count": 1200,
                            "description": "Fast CLI tool",
                            "homepage": "https://awesome-tool.dev",
                        }
                    ]
                })
            if "site=superuser" in url:
                return _FakeHTTPResp({
                    "items": [
                        {
                            "title": "How to configure awesome-tool &amp; flags",
                            "link": "https://superuser.com/questions/123/awesome-tool",
                            "tags": ["linux", "cli"],
                            "is_answered": True,
                        }
                    ]
                })
            if "site=stackoverflow" in url:
                return _FakeHTTPResp({"items": []})
            if "en.wikipedia.org" in url:
                return _FakeHTTPResp([
                    "awesome-tool",
                    ["Awesome Tool"],
                    ["Command-line utility summary"],
                    ["https://en.wikipedia.org/wiki/Awesome_Tool"],
                ])
            raise AssertionError(f"Unexpected URL: {url}")

        # Block ddgs so fallback chain (GitHub -> StackExchange -> Wikipedia) executes
        with mock.patch.dict(sys.modules, {"ddgs": None}), \
             mock.patch.dict("os.environ", {"TAVILY_API_KEY": ""}, clear=False), \
             mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            out = tool_web_search("awesome-tool", max_results=6)

        self.assertIn("https://github.com/org/awesome-tool", out)
        self.assertIn("https://awesome-tool.dev", out)
        self.assertIn("https://superuser.com/questions/123/awesome-tool", out)
        self.assertIn("How to configure awesome-tool & flags", out)
        self.assertIn("https://en.wikipedia.org/wiki/Awesome_Tool", out)

        # When every provider returns nothing / fails, verify clear empty message
        with mock.patch.dict(sys.modules, {"ddgs": None}), \
             mock.patch.dict("os.environ", {"TAVILY_API_KEY": ""}, clear=False), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            empty_out = tool_web_search("awesome-tool", max_results=6)
        self.assertIn("No results returned for 'awesome-tool'", empty_out)

    def test_stopwords_preserve_technical_terms_and_trim_filler_prose(self):
        protected_terms = {
            "linux", "windows", "macos", "docker", "kubernetes", "python", "node", "rust",
            "api", "sdk", "cli", "server", "client", "database", "config", "deploy", "build", "test",
        }
        self.assertTrue(protected_terms.isdisjoint(_SEARCH_STOPWORDS))

        required_fillers = {
            "please", "help", "need", "want", "how", "what", "can", "could",
            "would", "should", "using", "about", "really", "actually", "basically", "currently",
        }
        self.assertTrue(required_fillers.issubset(_SEARCH_STOPWORDS))

        trimmed = _trim_search_query(
            "how can I please deploy a docker container on linux using kubernetes"
        )
        self.assertEqual(trimmed, "deploy docker container linux kubernetes")

        trimmed_fillers = _trim_search_query(
            "actually could you really basically tell me what python sdk or rust api server to test currently"
        )
        self.assertEqual(trimmed_fillers, "tell python sdk rust api")


if __name__ == "__main__":
    unittest.main()
