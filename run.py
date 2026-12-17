from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import load_config
from app.web.app import create_app


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    app = create_app(ROOT / "config.yaml")
    host = os.environ.get("FACEATTEND_HOST", config["app"].get("host", "127.0.0.1"))
    port = int(os.environ.get("FACEATTEND_PORT", config["app"].get("port", 5000)))
    debug = bool(config["app"].get("debug", False))

    print("=" * 72)
    print(config["app"]["name"])
    print("=" * 72)
    print(f"Dashboard: http://{host}:{port}")
    print("Default admin login: admin / admin123 (change in config.yaml)")
    print("Press Ctrl+C to stop.")
    print()

    # Use waitress for a more stable local server when available
    try:
        from waitress import serve  # type: ignore

        serve(app, host=host, port=port, threads=8)
    except Exception:
        app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    main()
