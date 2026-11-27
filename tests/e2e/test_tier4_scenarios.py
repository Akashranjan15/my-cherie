import json
import subprocess
import sys
import unittest

from helpers import (
    IsolatedCherieEnv,
    MockHttpServer,
    make_chat_response,
    make_tool_call,
)


class TestTier4EndToEndScenarios(unittest.TestCase):
    """Tier 4: 5 full CLI subprocess + local ThreadingHTTPServer real-world E2E scenarios."""

    def test_f8_t4_scenario1_cli_subprocess_bugfix_workflow(self):
        with MockHttpServer() as srv, IsolatedCherieEnv(base_url=srv.v1_url) as env:
            (env.workspace / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (env.workspace / "test_calc.py").write_text(
                "import unittest\nfrom calc import add\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n",
                encoding="utf-8",
            )

            srv.set_script([
                make_chat_response(tool_calls=[make_tool_call("read_file", {"path": "calc.py"}, "tc1")]),
                make_chat_response(tool_calls=[make_tool_call("edit_file", {"path": "calc.py", "target": "return a - b", "replacement": "return a + b"}, "tc2")]),
                # Premature finish_task -> blocked by [DEV VERIFICATION GATE]
                make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Fixed calc.py"}, "tc3")]),
                make_chat_response(tool_calls=[make_tool_call("run_command", {"command": f"{sys.executable} -m unittest test_calc.py"}, "tc4")]),
                make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Fixed add() in calc.py and verified tests pass."}, "tc5")]),
            ])

            res = env.run_cli(["--base-url", srv.v1_url, "--key", "nvapi-e2e-mock", "fix add bug in calc.py"])
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertIn("DEV VERIFICATION GATE", res.stdout)
            self.assertIn("return a + b", (env.workspace / "calc.py").read_text(encoding="utf-8"))
            self.assertTrue((env.workspace / ".cherie" / "checkpoints" / "history.json").is_file())
            self.assertTrue((env.workspace / ".cherie" / "conversation.json").is_file())
            self.assertTrue((env.workspace / ".cherie" / "memory.json").is_file())
            self.assertTrue((env.workspace / ".cherie" / "usage.json").is_file())

            ut = subprocess.run(
                [sys.executable, "-m", "unittest", "test_calc.py"],
                cwd=str(env.workspace),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(ut.returncode, 0, msg=ut.stderr)

            undo_res = env.run_cli(["--undo"])
            self.assertEqual(undo_res.returncode, 0, msg=undo_res.stderr)
            self.assertIn("return a - b", (env.workspace / "calc.py").read_text(encoding="utf-8"))

    def test_f8_t4_scenario2_cli_subprocess_streaming_sse_and_xml_tools(self):
        with MockHttpServer() as srv:
            with IsolatedCherieEnv(
                base_url=srv.v1_url,
                config_overrides={"stream": True, "theme": "nord", "compact_mode": True},
            ) as env:
                (env.workspace / "README.md").write_text("# Sample Project\n", encoding="utf-8")

                xml_tc = "<tool_call><function=list_directory><parameter=path>.</parameter></function></tool_call>"
                srv.set_script([
                    {
                        "sse": [
                            {"choices": [{"index": 0, "delta": {"reasoning_content": "Inspecting root directory\nLine 2"}}]},
                            {"choices": [{"index": 0, "delta": {"content": xml_tc}, "finish_reason": "stop"}]},
                            {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}},
                        ]
                    },
                    {
                        "sse": [
                            {"choices": [{"index": 0, "delta": {"reasoning_content": "Summarizing files"}}]},
                            {"choices": [{"index": 0, "delta": {"content": "Found `README.md` in workspace."}, "finish_reason": "stop"}]},
                            {"choices": [], "usage": {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95}},
                        ]
                    },
                ])

                res = env.run_cli(["--base-url", srv.v1_url, "--key", "nvapi-e2e-mock", "inspect project"])
                self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
                self.assertIn("Thought (", res.stdout)
                self.assertNotIn("<tool_call>", res.stdout)
                self.assertIn("README.md", res.stdout)
                usage = json.loads((env.workspace / ".cherie" / "usage.json").read_text(encoding="utf-8"))
                self.assertEqual(usage["total_tokens"], 165)

    def test_f8_t4_scenario3_cli_subprocess_bug_audit_grounding_gate(self):
        with MockHttpServer() as srv, IsolatedCherieEnv(base_url=srv.v1_url) as env:
            (env.workspace / "app.py").write_text(
                "def process_order(order):\n"
                "    return order['amount'] * 2\n",
                encoding="utf-8",
            )

            mixed_report = (
                "# Audit Report\n\n"
                "## Executive Summary\n"
                "Total confirmed bugs: 2\n"
                "- High: 2\n\n"
                "## Confirmed Bugs\n\n"
                "### [H1] Unchecked dict lookup in `process_order`\n"
                "- **File:** `app.py` (lines 1-2)\n"
                "- **Symbol:** `process_order`\n"
                "- **Severity:** High\n"
                "```python\n"
                "def process_order(order):\n"
                "    return order['amount'] * 2\n"
                "```\n\n"
                "### [H2] Fabricated issue in `ghost_fn`\n"
                "- **File:** `app.py` (lines 1-2)\n"
                "- **Symbol:** `ghost_fn`\n"
                "- **Severity:** High\n"
                "```python\n"
                "def ghost_fn():\n"
                "    return None\n"
                "```\n"
            )

            srv.set_script([
                make_chat_response(tool_calls=[make_tool_call("read_file", {"path": "app.py"}, "r1")]),
                # Blocked attempt 1
                make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "audit.md", "content": mixed_report}, "w1")]),
                # Blocked attempt 2
                make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "audit.md", "content": mixed_report}, "w2")]),
                # 3rd attempt auto-drops ghost_fn & reconciles Executive Summary count -> 1
                make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "audit.md", "content": mixed_report}, "w3")]),
                make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Audit written to audit.md."}, "fin")]),
            ])

            res = env.run_cli(["--base-url", srv.v1_url, "--key", "nvapi-e2e-mock", "audit app.py and write audit.md"])
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            audit_text = (env.workspace / "audit.md").read_text(encoding="utf-8")
            self.assertIn("process_order", audit_text)
            self.assertNotIn("ghost_fn", audit_text)
            self.assertIn("Total confirmed bugs: 1", audit_text)

    def test_f8_t4_scenario4_cli_subprocess_specialist_fleet_and_failover(self):
        with MockHttpServer() as srv:
            base_url_tagged = f"{srv.base_url}/integrate.api.nvidia.com/v1"

            def handler(req_json, idx):
                model = req_json.get("model", "")
                if model == "broken/primary-model":
                    return {"status": 404, "body": "Model deprecated"}
                if req_json.get("max_tokens") == 1:
                    return make_chat_response("ok", prompt_tokens=1, completion_tokens=1)
                msgs = req_json.get("messages", [])
                if any(m.get("role") == "tool" and "REPORT FROM SPECIALIST" in str(m.get("content", "")) for m in msgs):
                    return make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Specialist review complete."}, "fin")])
                if any("bug hunter" in str(m.get("content", "")).lower() for m in msgs if m.get("role") == "system"):
                    return make_chat_response(content="- Verified `app.py` cleanly.", prompt_tokens=40, completion_tokens=20)
                return make_chat_response(
                    tool_calls=[make_tool_call("consult_specialist", {"specialist_role": "bug_hunter", "task": "Inspect app.py", "context_code": "x = 1"}, "sp1")]
                )

            srv.chat_handler = handler

            with IsolatedCherieEnv(
                base_url=base_url_tagged,
                config_overrides={"model": "broken/primary-model", "stream": False},
            ) as env:
                (env.workspace / "app.py").write_text("x = 1\n", encoding="utf-8")

                r_ping = env.run_cli(["--ping", "--base-url", base_url_tagged, "--key", "nvapi-e2e-mock"])
                self.assertEqual(r_ping.returncode, 0, msg=r_ping.stderr or r_ping.stdout)
                health_files = list(env.config_dir.glob("health_*.json"))
                self.assertTrue(health_files, "Expected health_<hash>.json cache file after --ping")

                r_run = env.run_cli(["--base-url", base_url_tagged, "--key", "nvapi-e2e-mock", "consult bug_hunter on app.py"])
                self.assertEqual(r_run.returncode, 0, msg=r_run.stderr or r_run.stdout)
                self.assertIn("OUTAGE FAILOVER", r_run.stdout)
                self.assertIn("Multi-Agent Split Execution View", r_run.stdout)

    def test_f8_t4_scenario5_cli_subprocess_multi_turn_session_and_pr_export(self):
        with MockHttpServer() as srv, IsolatedCherieEnv(base_url=srv.v1_url) as env:
            srv.set_script([
                make_chat_response(tool_calls=[make_tool_call("remember_fact", {"fact": "Entry module is hello.py"}, "m1")]),
                make_chat_response(tool_calls=[make_tool_call("write_file", {"path": "hello.py", "content": "print('hello e2e')\n"}, "w1")]),
                make_chat_response(tool_calls=[make_tool_call("run_command", {"command": f"{sys.executable} hello.py"}, "r1")]),
                make_chat_response(tool_calls=[make_tool_call("finish_task", {"summary": "Created and verified hello.py."}, "f1")]),
                # Turn 2 response
                make_chat_response(content="We created hello.py and remembered the entry module."),
            ])

            t1 = env.run_cli(["--base-url", srv.v1_url, "--key", "nvapi-e2e-mock", "save a project fact and create hello.py"])
            self.assertEqual(t1.returncode, 0, msg=t1.stderr or t1.stdout)
            self.assertTrue((env.workspace / "hello.py").is_file())
            self.assertTrue((env.workspace / ".cherie" / "conversation.json").is_file())

            req_count_before_t2 = len(srv.chat_requests)
            t2 = env.run_cli(["--base-url", srv.v1_url, "--key", "nvapi-e2e-mock", "what did we create?"])
            self.assertEqual(t2.returncode, 0, msg=t2.stderr or t2.stdout)
            t2_messages = srv.chat_requests[req_count_before_t2]["messages"]
            self.assertTrue(
                any("save a project fact and create hello.py" in str(m.get("content", "")) for m in t2_messages),
                "Turn 2 did not load Turn 1 history from .cherie/conversation.json!",
            )

            t_export = env.run_cli(["--export", "--base-url", srv.v1_url, "--key", "nvapi-e2e-mock"])
            self.assertEqual(t_export.returncode, 0, msg=t_export.stderr or t_export.stdout)
            pr_text = (env.workspace / "PR_SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("Created and verified hello.py.", pr_text)
            self.assertIn("Entry module is hello.py", pr_text)
            self.assertIn("Token Consumption", pr_text)


if __name__ == "__main__":
    unittest.main()
