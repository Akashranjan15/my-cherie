import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import api, config


class DynamicModelRoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_endpoint_scoped_cache_isolation(self):
        with mock.patch.object(config, "CONFIG_DIR", self.cfg_dir):
            m1, h1 = api._get_endpoint_cache_files({"base_url": "https://integrate.api.nvidia.com/v1"})
            m2, h2 = api._get_endpoint_cache_files({"base_url": "https://ai-free.apps.mistral.run/v1"})
            self.assertNotEqual(m1, m2)
            self.assertNotEqual(h1, h2)

    def test_cross_provider_model_classification_and_tier(self):
        opus = api.classify_model_dynamically("claude-opus-4-6")
        self.assertEqual(opus["category"], "Flagship Frontier")
        self.assertGreaterEqual(opus["tier"], 90)

        haiku = api.classify_model_dynamically("claude-haiku-4-5")
        self.assertEqual(haiku["category"], "Fast Execution")

        minimax = api.classify_model_dynamically("minimaxai/minimax-m3.1-flash")
        self.assertEqual(minimax["category"], "Fast Execution")

        mistral_1t = api.classify_model_dynamically("mistralai/mistral-large-4-1t-a52b")
        self.assertEqual(mistral_1t["category"], "Flagship Frontier")
        self.assertGreaterEqual(mistral_1t["tier"], 90)

        o3 = api.classify_model_dynamically("openai/o3")
        self.assertEqual(o3["category"], "Reasoning & Logic")

    def test_runtime_demotion_and_capability_ranked_roster(self):
        cfg = {
            "base_url": "https://integrate.api.nvidia.com/v1",
            "api_key": "nvapi-test",
            "model": "nvidia/nemotron-3-ultra-550b-a55b",
        }
        with mock.patch.object(config, "CONFIG_DIR", self.cfg_dir):
            _, health_path = api._get_endpoint_cache_files(cfg)
            seed = [
                {**api.classify_model_dynamically("nvidia/nemotron-3.5-bolt-e4b"), "status": "OK", "latency_ms": 200, "error": None},
                {**api.classify_model_dynamically("nvidia/nemotron-3-ultra-550b-a55b"), "status": "OK", "latency_ms": 900, "error": None},
                {**api.classify_model_dynamically("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"), "status": "OK", "latency_ms": 400, "error": None},
                {**api.classify_model_dynamically("minimaxai/minimax-m3.1-flash"), "status": "OK", "latency_ms": 150, "error": None},
            ]
            health_path.write_text(json.dumps(seed), encoding="utf-8")

            roster = api.get_dynamic_specialist_roster(cfg)
            self.assertEqual(roster["coding_flagship"]["model"], "nvidia/nemotron-3-ultra-550b-a55b")
            self.assertEqual(roster["fast_executor"]["model"], "minimaxai/minimax-m3.1-flash")
            self.assertEqual(roster["bug_hunter"]["model"], "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")

            # Demote ultra after simulated outage -> flagship pivots smoothly
            api.record_model_runtime_health(cfg, "nvidia/nemotron-3-ultra-550b-a55b", "DOWN", error="Timeout")
            roster_after = api.get_dynamic_specialist_roster(cfg)
            self.assertNotEqual(roster_after["coding_flagship"]["model"], "nvidia/nemotron-3-ultra-550b-a55b")

    def test_dynamic_vision_selection_respects_down_and_custom_endpoints(self):
        with mock.patch.object(config, "CONFIG_DIR", self.cfg_dir):
            nv_cfg = {"base_url": "https://integrate.api.nvidia.com/v1", "api_key": "nvapi-test", "model": "nvidia/nemotron-3-ultra-550b-a55b"}
            m_path, h_path = api._get_endpoint_cache_files(nv_cfg)
            m_path.write_text(json.dumps(["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/cosmos-reason2-8b"]), encoding="utf-8")
            h_path.write_text(json.dumps([
                {**api.classify_model_dynamically("nvidia/nemotron-3.5-super-vl-120b-a12b"), "status": "DOWN", "latency_ms": 9999, "error": "HTTP 404"},
                {**api.classify_model_dynamically("nvidia/cosmos-reason2-8b"), "status": "OK", "latency_ms": 500, "error": None},
            ]), encoding="utf-8")

            nv_vision = api._select_vision_models(nv_cfg)
            self.assertEqual(nv_vision[0], "nvidia/cosmos-reason2-8b")
            self.assertNotIn("nvidia/nemotron-3.5-super-vl-120b-a12b", nv_vision)

            proxy_cfg = {"base_url": "https://example-proxy.run/v1", "api_key": "sk-test", "model": "claude-sonnet-4-6"}
            pm_path, ph_path = api._get_endpoint_cache_files(proxy_cfg)
            pm_path.write_text(json.dumps(["claude-sonnet-4-6", "gpt-5.4"]), encoding="utf-8")
            ph_path.write_text(json.dumps([
                {**api.classify_model_dynamically("claude-sonnet-4-6"), "status": "OK", "latency_ms": 400, "error": None}
            ]), encoding="utf-8")
            proxy_vision = api._select_vision_models(proxy_cfg)
            self.assertEqual(proxy_vision[0], "claude-sonnet-4-6")


if __name__ == "__main__":
    unittest.main()
