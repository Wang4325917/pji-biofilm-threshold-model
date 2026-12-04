"""Central paths. Override the data location with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PJI_DATA_DIR", ROOT / "data"))
