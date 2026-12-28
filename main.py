"""Kept so that existing client configs that run `python main.py` still work.

New setups should use the `splitwise-mcp` command. See the README.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from splitwise_mcp.server import main

if __name__ == "__main__":
    main(default_transport="http")
