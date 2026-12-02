"""Tests for MCP client module (cherie_core.mcp_client)."""

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock


class TestMCPToolNamePrefixing(unittest.TestCase):
    """Test tool name prefixing and parsing utilities."""

    def test_make_prefixed_name(self):
        from cherie_core.mcp_client import _make_prefixed_name
        self.assertEqual(_make_prefixed_name("rea", "inspect_binary"), "mcp__rea__inspect_binary")
        self.assertEqual(_make_prefixed_name("fs", "read_file"), "mcp__fs__read_file")

    def test_parse_prefixed_name(self):
        from cherie_core.mcp_client import _parse_prefixed_name
        self.assertEqual(_parse_prefixed_name("mcp__rea__inspect_binary"), ("rea", "inspect_binary"))
        self.assertEqual(_parse_prefixed_name("mcp__fs__read_file"), ("fs", "read_file"))

    def test_parse_prefixed_name_non_mcp(self):
        from cherie_core.mcp_client import _parse_prefixed_name
        self.assertEqual(_parse_prefixed_name("read_file"), ("", "read_file"))

    def test_roundtrip(self):
        from cherie_core.mcp_client import _make_prefixed_name, _parse_prefixed_name
        server, tool = "my_server", "my_tool"
        prefixed = _make_prefixed_name(server, tool)
        parsed_server, parsed_tool = _parse_prefixed_name(prefixed)
        self.assertEqual(parsed_server, server)
        self.assertEqual(parsed_tool, tool)


class TestMCPInputSchemaConversion(unittest.TestCase):
    """Test MCP schema to OpenAI format conversion."""

    def test_empty_schema(self):
        from cherie_core.mcp_client import _mcp_input_schema_to_openai_params
        result = _mcp_input_schema_to_openai_params({})
        self.assertEqual(result["type"], "object")
        self.assertEqual(result["properties"], {})

    def test_full_schema(self):
        from cherie_core.mcp_client import _mcp_input_schema_to_openai_params
        mcp_schema = {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "offset": {"type": "integer"}
            },
            "required": ["path"]
        }
        result = _mcp_input_schema_to_openai_params(mcp_schema)
        self.assertEqual(result["type"], "object")
        self.assertIn("path", result["properties"])
        self.assertEqual(result["required"], ["path"])


class TestMCPManagerEmpty(unittest.TestCase):
    """Test MCPManager with no servers configured."""

    def test_no_servers_configured(self):
        from cherie_core.mcp_client import MCPManager
        mgr = MCPManager({"mcp_servers": {}})
        result = mgr.connect_all()
        self.assertEqual(result, {})
        self.assertFalse(mgr.has_servers())
        self.assertEqual(mgr.get_all_tool_schemas(), [])
        self.assertEqual(mgr.get_status(), {})

    def test_no_mcp_key(self):
        from cherie_core.mcp_client import MCPManager
        mgr = MCPManager({})
        result = mgr.connect_all()
        self.assertEqual(result, {})

    def test_system_prompt_block_empty(self):
        from cherie_core.mcp_client import MCPManager
        mgr = MCPManager({})
        self.assertEqual(mgr.get_system_prompt_block(), "")


class TestMCPServerConnection(unittest.TestCase):
    """Test MCPServerConnection unit behavior."""

    def test_initial_state(self):
        from cherie_core.mcp_client import MCPServerConnection
        conn = MCPServerConnection("test", "echo", ["hello"])
        self.assertFalse(conn.is_connected)
        self.assertEqual(conn.tool_count, 0)
        self.assertEqual(conn.get_openai_tool_schemas(), [])

    def test_has_tool_empty(self):
        from cherie_core.mcp_client import MCPServerConnection
        conn = MCPServerConnection("test", "echo", [])
        self.assertFalse(conn.has_tool("anything"))


class TestMCPManagerRouting(unittest.TestCase):
    """Test tool routing in MCPManager."""

    def test_get_tool_server_not_found(self):
        from cherie_core.mcp_client import MCPManager
        mgr = MCPManager({})
        self.assertIsNone(mgr.get_tool_server("mcp__fake__tool"))

    def test_call_tool_no_server(self):
        from cherie_core.mcp_client import MCPManager
        mgr = MCPManager({})
        result = mgr.call_tool("mcp__fake__tool", {})
        self.assertIn("[MCP ERROR]", result)


class TestMCPAvailableFlag(unittest.TestCase):
    """Test MCP_AVAILABLE flag."""

    def test_mcp_available_is_bool(self):
        from cherie_core.mcp_client import MCP_AVAILABLE
        self.assertIsInstance(MCP_AVAILABLE, bool)


class TestMCPStdioLifecycleAndAgentLoopDispatch(unittest.TestCase):
    """Test MCPManager stdio connection, tool discovery, env handling, and agent_loop dispatch."""

    def test_connect_discover_call_and_disconnect_via_stdio(self):
        from cherie_core import mcp_client

        captured_params = []

        class _FakeParams:
            def __init__(self, command, args, env=None):
                self.command = command
                self.args = args
                self.env = env
                captured_params.append(self)

        @contextlib.asynccontextmanager
        async def _fake_stdio_client(params):
            yield ("read_stream", "write_stream")

        class _FakeSession:
            def __init__(self, read_s, write_s):
                self.initialized = False
                self.called = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def initialize(self):
                self.initialized = True

            async def list_tools(self):
                tool_obj = types.SimpleNamespace(
                    name="inspect_binary",
                    description="Inspect a compiled binary",
                    inputSchema={
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                )
                return types.SimpleNamespace(tools=[tool_obj])

            async def call_tool(self, name, arguments):
                self.called.append((name, arguments))
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(text=f"binary ok: {arguments.get('path')}")]
                )

        cfg = {
            "mcp_servers": {
                "rea": {
                    "command": "npx",
                    "args": ["-y", "@anthropic/rea-mcp-server"],
                    "env": {"REA_API_KEY": "secret-123"},
                },
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                    "env": {},
                },
            }
        }

        with patch.object(mcp_client, "MCP_AVAILABLE", True), \
             patch.object(mcp_client, "StdioServerParameters", _FakeParams), \
             patch.object(mcp_client, "stdio_client", _fake_stdio_client), \
             patch.object(mcp_client, "ClientSession", _FakeSession):
            mgr = mcp_client.MCPManager(cfg)
            results = mgr.connect_all()
            try:
                self.assertEqual(results, {"rea": True, "filesystem": True})
                self.assertTrue(mgr.has_servers())
                # Empty env={} -> None (inherits default env); non-empty env merges os.environ
                self.assertIn("REA_API_KEY", captured_params[0].env)
                self.assertEqual(captured_params[0].env["REA_API_KEY"], "secret-123")
                self.assertIn("PATH", captured_params[0].env)
                self.assertIsNone(captured_params[1].env)

                schemas = mgr.get_all_tool_schemas()
                names = [s["function"]["name"] for s in schemas]
                self.assertIn("mcp__rea__inspect_binary", names)
                self.assertEqual(mgr.get_tool_server("mcp__rea__inspect_binary"), "rea")

                out = mgr.call_tool("mcp__rea__inspect_binary", {"path": "/bin/ls"})
                self.assertEqual(out, "binary ok: /bin/ls")
                prompt_blk = mgr.get_system_prompt_block()
                self.assertIn("- rea: inspect_binary", prompt_blk)
                self.assertIn("mcp__<server>__<tool_name>", prompt_blk)
            finally:
                mgr.disconnect_all()

            self.assertFalse(mgr.has_servers())

    def test_agent_loop_dispatches_mcp_tool_call(self):
        from cherie_core import agent_loop, api, config, memory

        fake_mcp = MagicMock()
        fake_mcp.has_servers.return_value = True
        fake_mcp.get_system_prompt_block.return_value = "\n\n[MCP SERVERS CONNECTED]\n- rea: inspect_binary"
        fake_mcp.get_all_tool_schemas.return_value = [
            {
                "type": "function",
                "function": {
                    "name": "mcp__rea__inspect_binary",
                    "description": "[MCP:rea] Inspect binary",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            }
        ]
        fake_mcp.get_tool_server.return_value = "rea"
        fake_mcp.call_tool.return_value = "ELF 64-bit LSB executable"

        turn1 = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_mcp_1",
                        "type": "function",
                        "function": {"name": "mcp__rea__inspect_binary", "arguments": '{"path": "/bin/echo"}'},
                    }],
                }
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
        turn2 = {
            "choices": [{"message": {"role": "assistant", "content": "Binary check complete."}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = dict(config.DEFAULT_CONFIG, api_key="nvapi-test", stream=False, show_thinking=False)
            mem = memory.ProjectMemory(root)
            ckpt = memory.CheckpointManager(str(root))
            trk = api.TokenTracker(str(root), cfg)
            with patch.object(api, "call_nvidia_api", side_effect=[turn1, turn2]) as mock_api:
                msgs = agent_loop.run_agent_loop(
                    "inspect /bin/echo", cfg, mem, ckpt, trk, max_iterations=4, mcp_mgr=fake_mcp
                )

        fake_mcp.call_tool.assert_called_once_with("mcp__rea__inspect_binary", {"path": "/bin/echo"})
        self.assertTrue(any(m.get("role") == "tool" and "ELF 64-bit LSB executable" in m.get("content", "") for m in msgs))
        self.assertEqual(msgs[-1]["content"], "Binary check complete.")
        self.assertEqual(mock_api.call_count, 2)

    def test_build_mcp_prompt_block_reports_mcp_capability_when_disconnected(self):
        from cherie_core import agent_loop, mcp_client

        with patch.object(mcp_client, "MCP_AVAILABLE", False):
            blk = agent_loop._build_mcp_prompt_block(None, config={"mcp_servers": {}})
        self.assertIn("built-in stdio MCP", blk)
        self.assertIn("not installed", blk)

        with patch.object(mcp_client, "MCP_AVAILABLE", True):
            blk_unconf = agent_loop._build_mcp_prompt_block(None, config={"mcp_servers": {}})
            blk_failed = agent_loop._build_mcp_prompt_block(None, config={"mcp_servers": {"rea": {"command": "npx"}}})
        self.assertIn("No external MCP servers are configured", blk_unconf)
        self.assertIn("failed to connect", blk_failed)

        fake_connected = MagicMock()
        fake_connected.has_servers.return_value = True
        fake_connected.get_system_prompt_block.return_value = "\n\n[MCP SERVERS CONNECTED]\n- rea: ping (1 tools)"
        self.assertIn("[MCP SERVERS CONNECTED]", agent_loop._build_mcp_prompt_block(fake_connected, config={}))


if __name__ == "__main__":
    unittest.main()
