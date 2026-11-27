"""Tests for MCP client module (cherie_core.mcp_client)."""

import sys
import unittest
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


if __name__ == "__main__":
    unittest.main()
