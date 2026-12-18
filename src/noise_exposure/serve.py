"""Stdlib-only static HTTP server for the NIOSH Noise Exposure interactive dashboard."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class DashboardHTTPRequestHandler(SimpleHTTPRequestHandler):
    """Static handler with explicit web MIME types and quiet disconnect handling."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".ico": "image/x-icon",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def default_dashboard_dir() -> Path:
    cwd_candidate = Path("dashboard")
    if cwd_candidate.is_dir():
        return cwd_candidate.resolve()
    pkg_candidate = Path(__file__).resolve().parents[2] / "dashboard"
    return pkg_candidate.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="noise_exposure.serve",
        description="Serve the NIOSH Noise Exposure OHS interactive dashboard locally.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to listen on (default: 8000)",
    )
    parser.add_argument(
        "--directory",
        type=Path,
        default=None,
        help="Directory to serve (default: ./dashboard)",
    )
    return parser.parse_args(argv)


def serve_dashboard(host: str = "127.0.0.1", port: int = 8000, directory: Path | None = None) -> None:
    root_dir = (directory or default_dashboard_dir()).resolve()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dashboard directory not found: {root_dir}")

    handler = partial(DashboardHTTPRequestHandler, directory=str(root_dir))
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, port), handler)
    actual_port = server.server_address[1]
    print(f"Serving NIOSH Noise Exposure Dashboard at http://{host}:{actual_port}/")
    print(f"Embed view available at http://{host}:{actual_port}/?embed=1")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    serve_dashboard(host=args.host, port=args.port, directory=args.directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
