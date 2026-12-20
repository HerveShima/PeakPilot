"""Copy pipeline outputs into the static dashboard as a JS data file.

Embedding the data (instead of fetch) means docs/index.html works
when opened directly from disk and on any static host.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "outputs" / "dashboard_data.json").read_text())
out = ROOT / "docs" / "data.js"
out.write_text("window.PEAKPILOT_DATA = " + json.dumps(data) + ";\n")
print(f"wrote {out}")
