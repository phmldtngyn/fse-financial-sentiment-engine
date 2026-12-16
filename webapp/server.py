"""Zero-dependency local Web-App server for FSE Financial Sentiment Engine.

Uses ONLY Python's built-in standard library (no FastAPI, no Streamlit).
Serves the single-page dashboard and executes real local inference on click.
"""

import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEBAPP_DIR = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_ROOT / "report"
LEGACY_PAYLOAD = PROJECT_ROOT / "data" / "processed" / "webapp_payload.json"
PRIMARY_PAYLOAD = REPORT_DIR / "webapp_payload.json"

RUN_LOCK = threading.Lock()
DEFAULT_HOST = os.environ.get("FSE_WEB_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("FSE_WEB_PORT", "8000"))


def find_payload_path() -> Path | None:
    if PRIMARY_PAYLOAD.exists():
        return PRIMARY_PAYLOAD
    if LEGACY_PAYLOAD.exists():
        return LEGACY_PAYLOAD
    sample = WEBAPP_DIR / "sample_payload.json"
    if sample.exists():
        return sample
    return None


def load_payload() -> dict:
    path = find_payload_path()
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_predict_command() -> list[str]:
    """Build the local prediction command using the active Python/venv interpreter."""
    python_exe = sys.executable
    predict_script = PROJECT_ROOT / "scripts" / "11_benchmark_dl_architectures.py"
    if predict_script.exists():
        return [
            python_exe,
            str(predict_script),
            "--mode",
            "predict",
            "--models",
            "ann,bilstm,transformer,mamba,mambaformer",
            "--sentiment-source",
            "model",
        ]
    orch_script = PROJECT_ROOT / "orchestrator" / "run_all_v2.py"
    if orch_script.exists():
        return [python_exe, str(orch_script), "--mode", "predict"]
    return []


class FSEWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        ts = time.strftime("%H:%M:%S")
        print(f"[FSE-Web {ts}] {self.address_string()} - {format % args}")

    def send_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def send_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix.lower() == ".html":
            mime = "text/html; charset=utf-8"
        elif mime is None:
            mime = "application/octet-stream"
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = unquote(parsed.path)

        if route in ("/", "/index.html"):
            self.send_file(WEBAPP_DIR / "index.html")
            return

        if route == "/api/payload":
            payload_path = find_payload_path()
            if payload_path is None:
                self.send_json(
                    {
                        "ok": False,
                        "error": "Chưa tìm thấy report/webapp_payload.json. Hãy bấm nút Chạy Dự báo Trực tiếp.",
                    },
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self.send_json(
                {
                    "ok": True,
                    "source": str(payload_path.relative_to(PROJECT_ROOT)),
                    "payload": load_payload(),
                }
            )
            return

        if route.startswith("/report/figures/"):
            fname = Path(route).name
            fig_path = (REPORT_DIR / "figures" / fname).resolve()
            if fig_path.parent != (REPORT_DIR / "figures").resolve():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            self.send_file(fig_path)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Route not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run-predict":
            self.send_error(HTTPStatus.NOT_FOUND, "Route not found")
            return

        if not RUN_LOCK.acquire(blocking=False):
            self.send_json(
                {
                    "ok": False,
                    "error": "Hệ thống đang chạy dự báo. Vui lòng đợi vài giây...",
                },
                status=HTTPStatus.CONFLICT,
            )
            return

        t0 = time.perf_counter()
        try:
            cmd = resolve_predict_command()
            if not cmd:
                self.send_json(
                    {
                        "ok": False,
                        "error": "Không tìm thấy scripts/11_benchmark_dl_architectures.py trong thư mục dự án.",
                    },
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                env=env,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            combined_log = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            combined_log = combined_log.strip()

            if proc.returncode != 0:
                self.send_json(
                    {
                        "ok": False,
                        "elapsed_sec": elapsed,
                        "error": f"Tiến trình dự báo trả về mã lỗi {proc.returncode}.",
                        "log": combined_log[-3000:],
                    },
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return

            payload = load_payload()
            self.send_json(
                {
                    "ok": True,
                    "elapsed_sec": elapsed,
                    "command": " ".join(Path(c).name if i < 2 else c for i, c in enumerate(cmd)),
                    "log": combined_log[-3000:],
                    "payload": payload,
                }
            )
        except subprocess.TimeoutExpired:
            self.send_json(
                {"ok": False, "error": "Quá thời gian chờ (300 giây) khi chạy suy luận."},
                status=HTTPStatus.GATEWAY_TIMEOUT,
            )
        except Exception as exc:
            self.send_json(
                {"ok": False, "error": f"Lỗi thực thi cục bộ: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        finally:
            RUN_LOCK.release()


def main() -> None:
    open_browser = "--no-browser" not in sys.argv
    server = ThreadingHTTPServer((DEFAULT_HOST, DEFAULT_PORT), FSEWebHandler)
    url = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
    print("=" * 64)
    print("  FSE Financial Sentiment Engine — Local Interactive Web-App")
    print(f"  Project Root : {PROJECT_ROOT}")
    print(f"  Dashboard URL: {url}")
    print("  Press Ctrl+C to stop.")
    print("=" * 64)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FSE-Web] Đã dừng máy chủ cục bộ.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
