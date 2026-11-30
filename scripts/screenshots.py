"""Render dashboard tabs to PNG with headless Chrome (used for the README images).

Usage: python scripts/screenshots.py [chrome-path]
Serves docs/ on a local port, then asks Chrome to screenshot each tab.
"""

from __future__ import annotations

import functools
import http.server
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "img"
SHOTS = {
    "overview": ("scifact", 1400, 1180),
    "tradeoff": ("fiqa", 1400, 1180),
    "mismatch": ("arguana", 1400, 1100),
    "explorer": ("scifact", 1400, 1300),
    "map": ("scifact", 1400, 1100),
    "finetune": ("scifact", 1400, 820),
    "significance": ("arguana", 1400, 1000),
    "geometry": ("scifact", 1400, 1000),
}


def main(chrome: str | None = None, *only: str) -> None:
    chrome = chrome or shutil.which("chrome") or shutil.which("google-chrome") or "chrome"
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DOCS))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    OUT.mkdir(exist_ok=True)
    for tab, (dataset, w, h) in SHOTS.items():
        if only and tab not in only:
            continue
        url = f"http://127.0.0.1:{port}/?ds={dataset}#{tab}"
        out = OUT / f"{tab}.png"
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--window-size={w},{h}",
                "--virtual-time-budget=15000",
                f"--screenshot={out}",
                url,
            ],
            check=True,
            capture_output=True,
            timeout=300,
        )
        print("wrote", out)
    server.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])
