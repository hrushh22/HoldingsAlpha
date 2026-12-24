"""Copy the forward test scores to a JSON file for the demo page. Standard library only."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "forward") / "scores.csv"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs") / "forward.json"
rows = list(csv.DictReader(src.open(newline=""))) if src.exists() else []
out.write_text(json.dumps(rows))
print(len(rows), "scored predictions")
