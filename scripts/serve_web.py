"""Zero-dependency HTTP server for the RoboMurphy Interactive Benchmark Web App.

Features:
  - Serves static frontend files from web/ (HTML, CSS, ES modules, JSON, thumbnails)
  - Mounts oracle demo videos at /videos/oracle/<path>
  - Dynamically mounts every agent listed in web/content/agents.json at /videos/agents/<agent_id>/<path>
  - Full HTTP 206 Partial Content (Range) support so HTML5 <video> seeking and 1x/2x/5x playback are instant!

Usage:
  python3 scripts/serve_web.py --port 8088
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
ORACLE_DIR = ROOT / "runs" / "oracle_demos_15fps"
AGENTS_CFG_PATH = WEB_DIR / "content" / "agents.json"

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


def _load_agent_mounts() -> tuple[dict[str, Path], dict[str, Path]]:
    mounts: dict[str, Path] = {}
    normal_mounts: dict[str, Path] = {}
    if AGENTS_CFG_PATH.exists():
        for ag in json.loads(AGENTS_CFG_PATH.read_text()):
            mounts[ag["id"]] = (ROOT / ag["run_dir"]).resolve()
            if ag.get("normal_run_dir"):
                normal_mounts[ag["id"]] = (ROOT / ag["normal_run_dir"]).resolve()
    return mounts, normal_mounts


def _safe_join(base: Path, rel: str) -> Path | None:
    try:
        target = (base / rel.lstrip("/")).resolve()
        target.relative_to(base.resolve())
        return target
    except Exception:
        return None


class MurphyWebHandler(BaseHTTPRequestHandler):
    agent_mounts: dict[str, Path] = {}
    agent_normal_mounts: dict[str, Path] = {}

    def log_message(self, fmt: str, *args):
        # Quiet successful asset fetches; log errors or page hits concisely
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _resolve_path(self, raw_path: str) -> Path | None:
        parsed = unquote(urlparse(raw_path).path)
        if parsed in ("", "/"):
            return WEB_DIR / "index.html"
        if parsed.startswith("/videos/oracle/"):
            rel = parsed[len("/videos/oracle/"):]
            return _safe_join(ORACLE_DIR, rel)
        if parsed.startswith("/videos/agents_normal/"):
            rest = parsed[len("/videos/agents_normal/"):]
            parts = rest.split("/", 1)
            if len(parts) == 2 and parts[0] in self.agent_normal_mounts:
                return _safe_join(self.agent_normal_mounts[parts[0]], parts[1])
            return None
        if parsed.startswith("/videos/agents/"):
            rest = parsed[len("/videos/agents/"):]
            parts = rest.split("/", 1)
            if len(parts) == 2 and parts[0] in self.agent_mounts:
                return _safe_join(self.agent_mounts[parts[0]], parts[1])
            return None
        return _safe_join(WEB_DIR, parsed)

    def _send_file(self, path: Path, head_only: bool = False):
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        st = path.stat()
        size = st.st_size
        etag = f'"{st.st_mtime_ns}-{size}"'
        has_version_query = "v=" in urlparse(self.path).query
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif path.suffix == ".json":
            ctype = "application/json; charset=utf-8"
        elif path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif path.suffix == ".mp4":
            ctype = "video/mp4"
        elif not ctype:
            ctype = "application/octet-stream"

        range_hdr = self.headers.get("Range")
        start, end = 0, size - 1
        status = HTTPStatus.OK

        if range_hdr:
            m = RANGE_RE.match(range_hdr.strip())
            if m:
                s_str, e_str = m.group(1), m.group(2)
                if s_str:
                    start = int(s_str)
                    end = int(e_str) if e_str else size - 1
                elif e_str:
                    suffix = int(e_str)
                    start = max(0, size - suffix)
                    end = size - 1
                if start >= size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                status = HTTPStatus.PARTIAL_CONTENT

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("ETag", etag)
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        # Only allow long-lived browser caching when URL carries a file-mtime ?v= version stamp!
        # Bare/unversioned URLs and all HTML/JS/CSS/JSON always revalidate via no-cache + ETag.
        if path.suffix in (".html", ".js", ".css", ".json"):
            self.send_header("Cache-Control", "no-cache")
        elif has_version_query:
            self.send_header("Cache-Control", "public, max-age=86400, immutable")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        if head_only:
            return

        chunk = 1024 * 1024
        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                buf = f.read(min(chunk, remaining))
                if not buf:
                    break
                try:
                    self.wfile.write(buf)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(buf)

    def do_HEAD(self):
        p = self._resolve_path(self.path)
        if p is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send_file(p, head_only=True)

    def do_GET(self):
        p = self._resolve_path(self.path)
        if p is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send_file(p, head_only=False)


def _warm_page_cache(agent_mounts: dict[str, Path], agent_normal_mounts: dict[str, Path]) -> None:
    """Pre-read all mounted Oracle + Agent (Trap & Normal seed=0) MP4s into the Linux OS page cache."""
    import threading
    import time

    def _worker():
        t0 = time.monotonic()
        mp4s: list[Path] = []
        if ORACLE_DIR.exists():
            mp4s.extend(sorted(ORACLE_DIR.glob("*_trap/oracle_demo.mp4")))
            mp4s.extend(sorted(ORACLE_DIR.glob("*_normal/oracle_demo.mp4")))
        for mdir in agent_mounts.values():
            if mdir.exists():
                mp4s.extend(sorted(mdir.glob("*_trap/sim/episode.mp4")))
        for mdir in agent_normal_mounts.values():
            if mdir.exists():
                mp4s.extend(sorted(mdir.glob("*_normal/sim/episode.mp4")))
        total_bytes = 0
        for p in mp4s:
            try:
                with p.open("rb") as f:
                    while True:
                        b = f.read(4 * 1024 * 1024)
                        if not b:
                            break
                        total_bytes += len(b)
            except OSError:
                continue
        dt = time.monotonic() - t0
        print(
            f"[RoboMurphy Web] Warmed {len(mp4s)} MP4 files ({total_bytes / 1e6:.1f} MB) into OS page cache in {dt:.1f}s",
            flush=True,
        )

    threading.Thread(target=_worker, name="mp4-page-cache-warmer", daemon=True).start()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--no-warm-cache", action="store_true", help="Disable startup OS page-cache pre-warming of MP4s")
    args = parser.parse_args()

    MurphyWebHandler.agent_mounts, MurphyWebHandler.agent_normal_mounts = _load_agent_mounts()
    srv = ThreadingHTTPServer((args.host, args.port), MurphyWebHandler)
    print(f"[RoboMurphy Web] Serving at http://127.0.0.1:{args.port}  (web={WEB_DIR})", flush=True)
    print(f"[RoboMurphy Web] Mounted agents (trap): {list(MurphyWebHandler.agent_mounts.keys())}", flush=True)
    print(f"[RoboMurphy Web] Mounted agents (normal): {list(MurphyWebHandler.agent_normal_mounts.keys())}", flush=True)
    if not args.no_warm_cache:
        _warm_page_cache(MurphyWebHandler.agent_mounts, MurphyWebHandler.agent_normal_mounts)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[RoboMurphy Web] Stopped.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
