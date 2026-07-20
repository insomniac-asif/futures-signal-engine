"""MCP server exposing the dashboard's READ endpoints as tools for ABL.

ABL connects to this to discover + pull any panel's data (see ABL_BRIDGE_HANDOFF.md).

Run (stdio, default — what an MCP client spawns):
    cd ~/futures && . .venv/bin/activate && python -m dashboard.mcp_server
Run (HTTP on 127.0.0.1:8091):
    python -m dashboard.mcp_server --http

Read-only by design (advisory): ONLY GET /api/* endpoints become tools.
Mutations (POST /api/chat, /api/sim/{id}/reset, /api/projects/ingest, ...) and the
HTML/SPA routes are excluded. Curate further in route_maps if desired.
"""
from __future__ import annotations

import sys

from fastmcp import FastMCP
from fastmcp.server.providers.openapi import MCPType, RouteMap

from dashboard.app import app

mcp = FastMCP.from_fastapi(
    app=app,
    name="futures-dashboard",
    route_maps=[
        RouteMap(methods=["GET"], pattern=r"^/api/", mcp_type=MCPType.TOOL),
        RouteMap(mcp_type=MCPType.EXCLUDE),  # POSTs + HTML/SPA routes -> not exposed
    ],
)


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run(transport="http", host="127.0.0.1", port=8091)
    else:
        mcp.run()  # stdio
