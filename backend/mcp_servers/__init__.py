"""Standalone MCP tool servers.

Each module here is a real MCP server speaking stdio, runnable on its own and
usable by any MCP client (Claude Desktop, `mcp dev`, this application). They are
deliberately not helper functions the app imports -- the agent reaches them over
the protocol, as separate processes.

    python -m mcp_servers.medical_kb
    python -m mcp_servers.drug_info
    python -m mcp_servers.web_search
"""
