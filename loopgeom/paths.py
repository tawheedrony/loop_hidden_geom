"""Where data and results live. Set LOOPGEOM_RESULTS to keep results somewhere else."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = Path(os.environ.get("LOOPGEOM_RESULTS", ROOT / "results"))
ACTS = RESULTS / "acts"  # hidden states, tens of GB, not in git
METRICS = RESULTS / "metrics"  # everything the figures need
FIGURES = ROOT / "figures"

DATASETS = ("fineweb", "wikitext")
