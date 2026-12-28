import os
from typing import Any

import wandb
from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

load_dotenv()  # reads WANDB_API_KEY, WANDB_ENTITY and WANDB_PROJECT from your .env file

mcp = MCPServer("rooms")


# your find_available_rooms tool stays here


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def get_best_run(metric: str = "train_accuracy", higher_is_better: bool = True) -> dict[str, Any]:
    """Find the W&B run with the best final value of a metric.

    Set higher_is_better to false for metrics such as train_loss, where the lowest value is best.
    """
    path = f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}"
    runs = [run for run in wandb.Api().runs(path) if isinstance(run.summary.get(metric), int | float)]
    if not runs:
        msg = f"No run in {path} has logged '{metric}'. Check the name of the metric."
        raise ToolError(msg)
    pick = max if higher_is_better else min
    best = pick(runs, key=lambda run: run.summary[metric])
    return {"run": best.name, metric: best.summary[metric], "config": dict(best.config), "url": best.url}


if __name__ == "__main__":
    mcp.run()
