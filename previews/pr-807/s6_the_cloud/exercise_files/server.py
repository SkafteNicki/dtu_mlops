from datetime import date
from typing import Any

import httpx2  # an HTTP library that comes with the SDK
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

mcp = MCPServer("rooms")


# your tools go here

if __name__ == "__main__":
    mcp.run()
