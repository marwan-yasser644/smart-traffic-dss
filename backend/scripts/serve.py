"""Start the read-only STCP-DSS API with uvicorn.

Usage:
    python backend/scripts/serve.py            # host/port from config (api.host, api.port)
    python backend/scripts/serve.py --port 8001
"""

from __future__ import annotations

import argparse

import uvicorn

from stcp.config import get_settings


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Serve the STCP-DSS API")
    parser.add_argument("--host", default=settings.api.host)
    parser.add_argument("--port", type=int, default=settings.api.port)
    args = parser.parse_args()
    uvicorn.run("stcp.api.main:create_app", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
