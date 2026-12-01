"""MCP (Model Context Protocol) client for Cherie.

Manages connections to external MCP servers via stdio transport,
discovers their tools, converts schemas to OpenAI function-calling format,
and routes tool calls to the correct server.

MCP support is OPTIONAL — if the `mcp` package is not installed or no
servers are configured, Cherie works exactly as before.
"""

import asyncio
import json
import logging
import os
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Lazy-check for the mcp package
try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    MCP_AVAILABLE = True
except ImportError:
    ClientSession = None
    StdioServerParameters = None
    stdio_client = None
    MCP_AVAILABLE = False


def _mcp_input_schema_to_openai_params(input_schema: dict) -> dict:
    """Convert an MCP tool's inputSchema to OpenAI function parameters format."""
    if not input_schema:
        return {"type": "object", "properties": {}}
    # MCP inputSchema is already JSON Schema — just pass it through
    return {
        "type": input_schema.get("type", "object"),
        "properties": input_schema.get("properties", {}),
        "required": input_schema.get("required", []),
    }


def _make_prefixed_name(server_name: str, tool_name: str) -> str:
    """Create a namespaced tool name: mcp__<server>__<tool>."""
    return f"mcp__{server_name}__{tool_name}"


def _parse_prefixed_name(prefixed: str) -> tuple[str, str]:
    """Parse 'mcp__<server>__<tool>' back into (server_name, tool_name)."""
    parts = prefixed.split("__", 2)
    if len(parts) == 3 and parts[0] == "mcp":
        return parts[1], parts[2]
    return "", prefixed


class MCPServerConnection:
    """Manages a single MCP server subprocess via stdio transport."""

    def __init__(self, name: str, command: str, args: list[str], env: Optional[dict] = None):
        self.name = name
        self.command = command
        self.args = args
        self.env = env
        self._tools: list[dict] = []          # Raw MCP tool metadata
        self._tool_names: set[str] = set()    # Unprefixed tool names from this server
        self._connected = False
        self._session: Optional[Any] = None
        self._read = None
        self._write = None
        self._cm_stack = None                 # Context manager stack for cleanup

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def tool_count(self) -> int:
        return len(self._tools)

    async def connect(self) -> bool:
        """Start the server subprocess and initialize the MCP session."""
        if not MCP_AVAILABLE:
            return False
        try:
            effective_env = (
                {**os.environ, **{str(k): str(v) for k, v in self.env.items()}}
                if self.env
                else None
            )
            server_params = StdioServerParameters(
                command=self.command,
                args=self.args,
                env=effective_env,
            )
            # We need to manage the context managers manually for persistent connections
            from contextlib import AsyncExitStack
            self._cm_stack = AsyncExitStack()
            transport = await self._cm_stack.enter_async_context(stdio_client(server_params))
            self._read, self._write = transport
            self._session = await self._cm_stack.enter_async_context(ClientSession(self._read, self._write))
            await self._session.initialize()

            # Discover tools
            tools_response = await self._session.list_tools()
            self._tools = []
            self._tool_names = set()
            for tool in tools_response.tools:
                self._tools.append({
                    "name": tool.name,
                    "description": tool.description or "",
                    "inputSchema": tool.inputSchema if hasattr(tool, "inputSchema") else {},
                })
                self._tool_names.add(tool.name)

            self._connected = True
            logger.info("MCP server '%s' connected — %d tools discovered", self.name, len(self._tools))
            return True
        except Exception as e:
            logger.warning("MCP server '%s' failed to connect: %s", self.name, e)
            if self._cm_stack:
                try:
                    await self._cm_stack.aclose()
                except Exception:
                    pass
            self._connected = False
            self._session = None
            self._cm_stack = None
            return False

    async def disconnect(self):
        """Clean shutdown of the MCP server subprocess."""
        try:
            if self._cm_stack:
                await self._cm_stack.aclose()
        except Exception as e:
            logger.debug("MCP server '%s' disconnect error (non-fatal): %s", self.name, e)
        finally:
            self._connected = False
            self._session = None
            self._cm_stack = None

    def get_openai_tool_schemas(self) -> list[dict]:
        """Return this server's tools in OpenAI function-calling schema format."""
        schemas = []
        for t in self._tools:
            schemas.append({
                "type": "function",
                "function": {
                    "name": _make_prefixed_name(self.name, t["name"]),
                    "description": f"[MCP:{self.name}] {t['description']}",
                    "parameters": _mcp_input_schema_to_openai_params(t.get("inputSchema", {})),
                },
            })
        return schemas

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute a tool on this MCP server and return the result as a string."""
        if not self._connected or not self._session:
            return f"[MCP ERROR] Server '{self.name}' is not connected."
        try:
            result = await self._session.call_tool(tool_name, arguments)
            # MCP result content is a list of content blocks
            parts = []
            for block in result.content:
                if hasattr(block, "text"):
                    parts.append(block.text)
                elif hasattr(block, "data"):
                    parts.append(f"[binary data: {len(block.data)} bytes]")
                else:
                    parts.append(str(block))
            return "\n".join(parts) if parts else "[MCP] Tool returned empty result."
        except Exception as e:
            return f"[MCP ERROR] Tool '{tool_name}' on server '{self.name}' failed: {e}"

    def has_tool(self, tool_name: str) -> bool:
        """Check if this server provides the given (unprefixed) tool name."""
        return tool_name in self._tool_names


class MCPManager:
    """Manages all configured MCP server connections with a persistent async event loop."""

    def __init__(self, config: dict):
        self._config = config
        self._servers: dict[str, MCPServerConnection] = {}
        self._tool_to_server: dict[str, str] = {}  # prefixed_name -> server_name
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

    def _ensure_loop(self):
        """Start a background event loop thread if not already running."""
        if self._loop is None or not self._loop.is_running():
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-event-loop")
            self._thread.start()

    def _run_async(self, coro):
        """Run an async coroutine on the persistent event loop, blocking until done."""
        self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=30)

    def connect_all(self) -> dict[str, bool]:
        """Connect to all configured MCP servers. Returns {name: success}."""
        if not MCP_AVAILABLE:
            return {}
        mcp_cfg = self._config.get("mcp_servers", {})
        if not mcp_cfg:
            return {}

        results = {}
        for name, server_cfg in mcp_cfg.items():
            command = server_cfg.get("command", "")
            args = server_cfg.get("args", [])
            env = server_cfg.get("env")
            if not command:
                results[name] = False
                continue
            conn = MCPServerConnection(name, command, args, env)
            try:
                ok = self._run_async(conn.connect())
                self._servers[name] = conn
                results[name] = ok
                if ok:
                    # Register tool routing
                    for t in conn._tools:
                        prefixed = _make_prefixed_name(name, t["name"])
                        self._tool_to_server[prefixed] = name
            except Exception as e:
                logger.warning("MCP server '%s' connect timeout/error: %s", name, e)
                results[name] = False
        return results

    def disconnect_all(self):
        """Shutdown all MCP server subprocesses."""
        for name, conn in self._servers.items():
            try:
                self._run_async(conn.disconnect())
            except Exception:
                pass
        self._servers.clear()
        self._tool_to_server.clear()
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        if self._loop and not self._loop.is_running() and not self._loop.is_closed():
            self._loop.close()
        self._loop = None
        self._thread = None

    def get_all_tool_schemas(self) -> list[dict]:
        """Return merged OpenAI-format tool schemas from all connected servers."""
        schemas = []
        for conn in self._servers.values():
            if conn.is_connected:
                schemas.extend(conn.get_openai_tool_schemas())
        return schemas

    def call_tool(self, prefixed_name: str, arguments: dict) -> str:
        """Route a tool call to the correct MCP server. Blocking."""
        server_name = self._tool_to_server.get(prefixed_name)
        if not server_name or server_name not in self._servers:
            return f"[MCP ERROR] No server found for tool '{prefixed_name}'."
        conn = self._servers[server_name]
        _, raw_tool_name = _parse_prefixed_name(prefixed_name)
        try:
            return self._run_async(conn.call_tool(raw_tool_name, arguments))
        except Exception as e:
            return f"[MCP ERROR] Call to '{raw_tool_name}' on '{server_name}' failed: {e}"

    def get_tool_server(self, prefixed_name: str) -> Optional[str]:
        """Return the server name that owns a prefixed tool, or None."""
        return self._tool_to_server.get(prefixed_name)

    def has_servers(self) -> bool:
        """Check if any MCP servers are configured and connected."""
        return any(c.is_connected for c in self._servers.values())

    def get_status(self) -> dict:
        """Return status of all configured servers."""
        status = {}
        for name, conn in self._servers.items():
            status[name] = {
                "connected": conn.is_connected,
                "tools": [t["name"] for t in conn._tools] if conn.is_connected else [],
                "tool_count": conn.tool_count,
            }
        return status

    def get_system_prompt_block(self) -> str:
        """Generate a system prompt section describing available MCP tools."""
        if not self.has_servers():
            return ""
        lines = [
            "\n\n[MCP SERVERS CONNECTED]",
            "You have access to external MCP (Model Context Protocol) servers providing additional tools.",
            "These tools are prefixed with `mcp__<server>__<tool_name>`. Call them exactly like your native tools.",
            "Available MCP servers:",
        ]
        for name, conn in self._servers.items():
            if conn.is_connected:
                tool_names = [t["name"] for t in conn._tools[:10]]
                suffix = f" ... and {len(conn._tools) - 10} more" if len(conn._tools) > 10 else ""
                lines.append(f"- {name}: {', '.join(tool_names)}{suffix} ({conn.tool_count} tools)")
        return "\n".join(lines)
