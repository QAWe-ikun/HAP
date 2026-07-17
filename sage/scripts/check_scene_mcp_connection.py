import asyncio
import os
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
SERVER_SCRIPT = SERVER_DIR / "layout_wo_robot.py"


async def check_connection() -> None:
    command = (
        'source "$(conda info --base)/etc/profile.d/conda.sh" && '
        'conda activate simgen && '
        f'cd "{SERVER_DIR}" && '
        'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" && '
        'export LIBRARY_PATH="$CONDA_PREFIX/lib:${LIBRARY_PATH:-}" && '
        'export CPATH="$CONDA_PREFIX/include:${CPATH:-}" && '
        'export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig:${PKG_CONFIG_PATH:-}" && '
        f'exec python -u "{SERVER_SCRIPT}"'
    )
    params = StdioServerParameters(
        command="bash",
        args=["-c", command],
        env=os.environ.copy(),
    )

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.list_tools()
            names = [tool.name for tool in result.tools]
            print(f"Scene MCP connected: {len(names)} tools")
            print("First tools:", ", ".join(names[:8]))


if __name__ == "__main__":
    asyncio.run(check_connection())
