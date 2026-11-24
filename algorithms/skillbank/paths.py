"""The frozen bundle ships with the repository. Training may write to a separate persistent disk."""

import os
from pathlib import Path

BUNDLED = Path(__file__).resolve().parent / "assets"
ROOT = Path(os.environ.get("SKILLBANK_ASSETS", BUNDLED))
ENCODER = Path(os.environ.get("SKILLBANK_ENCODER", BUNDLED / "encoder"))
