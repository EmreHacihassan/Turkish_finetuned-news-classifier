"""kagglefinal.py → kagglefinal.ipynb converter.
Splits Python source on '# ===\\n# N. <header>\\n# ===' blocks into markdown + code cells.
"""
import json, sys, re
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv)>1 else "kagglefinal.py").read_text(encoding='utf-8')
dst = sys.argv[2] if len(sys.argv)>2 else "kagglefinal.ipynb"

pattern = re.compile(r'(?m)^# =====+\s*\n# (\d+\.[^\n]+)\n# =====+\s*$')
parts = pattern.split(src)

cells = []
preamble = parts[0].strip()
if preamble:
    cells.append(("code", preamble))

for i in range(1, len(parts), 2):
    header = parts[i].strip()
    body = parts[i+1].strip() if i+1 < len(parts) else ""
    cells.append(("markdown", f"## {header}"))
    if body:
        cells.append(("code", body))

def make(c):
    if c[0] == "markdown":
        return {"cell_type":"markdown","metadata":{},"source":[c[1]]}
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[c[1]]}

nb = {
    "cells": [make(c) for c in cells],
    "metadata": {
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.11"}
    },
    "nbformat": 4, "nbformat_minor": 5,
}

Path(dst).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print(f"Wrote {dst}: {len(cells)} cells")
