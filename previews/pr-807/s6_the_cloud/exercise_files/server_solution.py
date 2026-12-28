from datetime import date
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

mcp = MCPServer("rooms")

# Made-up example data: number of seats in each room, and the hours that are booked every day
SEATS = {"A101": 4, "B202": 12, "C303": 40}
BOOKED_HOURS = {"A101": [9, 10], "B202": [10, 13], "C303": [8, 9, 10, 11]}


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
async def find_available_rooms(day: date, hour: int, people: int = 1) -> dict[str, Any]:
    """Find rooms that are available for one hour and seat enough people."""
    if not 8 <= hour <= 17:
        msg = "Rooms can only be booked from hour 8 to 17. Try another hour."
        raise ToolError(msg)
    rooms = [room for room, seats in SEATS.items() if seats >= people and hour not in BOOKED_HOURS[room]]
    return {"day": day.isoformat(), "hour": hour, "rooms": rooms}


if __name__ == "__main__":
    mcp.run()
