#!/usr/bin/env python3
"""Start the dependency/setup page using only Python's standard library."""

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen
import argparse
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser

from canine_limb.model_versions import available_versions


ROOT = Path(__file__).resolve().parent
ACTIONS = {"cpu", "cuda", "models", "start-cpu", "start-cuda"}


class SetupManager:
    def __init__(self, root=ROOT, setup_url="http://127.0.0.1:8765/"):
        self.root = Path(root)
        self.setup_url = setup_url
        self.lock = threading.Lock()
        self.task = {"running": False, "status": "idle", "message": "Wybierz działanie.", "url": None}
        self.logs = deque(maxlen=150)
        self.children = {}
        self.child_logs = {}

    def python(self, device):
        return self.root / (".venv-" + device) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def status(self):
        versions = available_versions(self.root / "models")
        tracker = self.root / "canine_limb" / "models"
        with self.lock:
            return {"task": {**self.task, "logs": list(self.logs)},
                    "environments": {d: self.python(d).is_file() for d in ("cpu", "cuda")},
                    "trackers_ready": all((tracker / name).is_file() for name in ("rtmpose_ap10k.onnx", "yolox_tiny.onnx")),
                    "model_version": versions[0].name if versions else None,
                    "versions": [path.name for path in versions]}

    def start(self, action):
        if action not in ACTIONS:
            raise ValueError("Nieznane działanie.")
        with self.lock:
            if self.task["running"]:
                return False
            self.task = {"running": True, "status": "working", "action": action,
                         "message": "Działanie w toku…", "url": None}
            self.logs.clear()
        threading.Thread(target=self._work, args=(action,), daemon=True).start()
        return True

    def _log(self, line):
        with self.lock:
            self.logs.append(line.rstrip())

    def _command(self, arguments):
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"
        with subprocess.Popen([str(arg) for arg in arguments], cwd=self.root, env=environment,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", bufsize=1) as process:
            for line in process.stdout:
                self._log(line)
            if process.wait():
                raise RuntimeError("Działanie nie powiodło się. Szczegóły są w logu poniżej.")

    def _pin_classifier_runtime(self, device):
        versions = available_versions(self.root / "models")
        if not versions:
            raise ValueError("Brak dołączonego modelu w models/.")
        metadata = json.loads((versions[0] / "metadata.json").read_text(encoding="utf-8"))
        version = metadata.get("versions", {}).get("sklearn")
        if version:
            if not isinstance(version, str) or not re.fullmatch(r"\d+(?:\.\d+){1,2}", version):
                raise ValueError("Nieprawidłowa wersja scikit-learn w metadata.json.")
            self._log("Dopasowywanie scikit-learn do dołączonego modelu: " + version)
            self._command([self.python(device), "-m", "pip", "install", "scikit-learn==" + version])

    def _launch(self, device):
        python = self.python(device)
        if not python.is_file():
            raise ValueError("Najpierw kliknij „Przygotuj " + device.upper() + "”.")
        self._command([python, "-c", "import flask, waitress, imageio_ffmpeg, cv2, sklearn"])
        port = 8766 if device == "cpu" else 8767
        url = f"http://127.0.0.1:{port}/"
        child = self.children.get(device)
        if child is None or child.poll() is not None:
            log_root = self.root / "web_data" / "setup"
            log_root.mkdir(parents=True, exist_ok=True)
            if device in self.child_logs:
                self.child_logs.pop(device).close()
            log = (log_root / f"app-{device}.log").open("w", encoding="utf-8")
            self.child_logs[device] = log
            child = subprocess.Popen([
                str(python), str(self.root / "web_app.py"), "--serve", "--device", "cuda:0" if device == "cuda" else "cpu",
                "--port", str(port), "--setup-url", self.setup_url,
                "--data-root", str(self.root / "web_data" / device),
            ], cwd=self.root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            self.children[device] = child
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if child.poll() is not None:
                path = self.root / "web_data" / "setup" / f"app-{device}.log"
                self._log(path.read_text(encoding="utf-8", errors="replace")[-6000:])
                raise RuntimeError("Nie można uruchomić aplikacji. Kliknij ponownie przygotowanie środowiska.")
            try:
                with urlopen(url + "api/status", timeout=1) as response:
                    status = json.load(response)
                expected = "cpu" if device == "cpu" else "cuda:0"
                if status.get("device") != expected:
                    raise RuntimeError(f"Port {port} jest zajęty przez inną aplikację.")
                return url
            except OSError:
                threading.Event().wait(0.25)
        raise RuntimeError("Uruchamianie trwa zbyt długo. Sprawdź log aplikacji w web_data/setup/.")

    def _work(self, action):
        try:
            url = None
            if action in ("cpu", "cuda"):
                self._command([sys.executable, self.root / "launcher.py", "--detailed", "--setup", action])
                self._pin_classifier_runtime(action)
                self._command([sys.executable, self.root / "launcher.py", "--detailed", "--models"])
                message = "Środowisko " + action.upper() + " i modele są gotowe. Kliknij „Uruchom aplikację”."
            elif action == "models":
                self._command([sys.executable, self.root / "launcher.py", "--detailed", "--models"])
                message = "Modele trackera pobrane i sprawdzone. Twój model predykcji pozostaje w models/."
            else:
                url = self._launch(action.removeprefix("start-"))
                message = "Aplikacja działa. Kliknij „Otwórz aplikację”."
            with self.lock:
                self.task.update(running=False, status="complete", message=message, url=url)
        except Exception as exc:
            self._log(str(exc))
            with self.lock:
                self.task.update(running=False, status="error", message=str(exc))

    def close(self):
        for child in self.children.values():
            if child.poll() is None:
                child.terminate()
        for child in self.children.values():
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        for log in self.child_logs.values():
            log.close()


def make_handler(manager, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, value, status=200, mime="application/json; charset=utf-8"):
            body = json.dumps(value, ensure_ascii=False).encode() if not isinstance(value, bytes) else value
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/setup":
                self.send(manager.status())
            elif path in ("/", "/setup"):
                page = (ROOT / "canine_limb" / "web_templates" / "setup.html").read_text(encoding="utf-8")
                self.send(page.replace("__SETUP_TOKEN__", token).encode(), mime="text/html; charset=utf-8")
            elif path in ("/static/style.css", "/static/setup.js"):
                file = ROOT / "canine_limb" / "web_static" / path.rsplit("/", 1)[-1]
                mime = "text/css; charset=utf-8" if file.suffix == ".css" else "text/javascript; charset=utf-8"
                self.send(file.read_bytes(), mime=mime)
            else:
                self.send({"error": "Nie znaleziono strony."}, 404)

        def do_POST(self):
            if not hmac.compare_digest(self.headers.get("X-Setup-Token", ""), token):
                self.send({"error": "Odśwież stronę konfiguracji."}, 403)
                return
            action = urlsplit(self.path).path.removeprefix("/api/setup/")
            if self.path != "/api/setup/" + action or action not in ACTIONS:
                self.send({"error": "Nieznane działanie."}, 404)
                return
            if manager.start(action):
                self.send({"ok": True}, 202)
            else:
                self.send({"error": "Poczekaj na zakończenie bieżącego działania."}, 409)

    return Handler


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--serve" in arguments:
        arguments.remove("--serve")
        try:
            from canine_limb.web import main as serve_app
        except ImportError as exc:
            print(f"Brak zależności: {exc}. Uruchom python web_app.py i przygotuj środowisko CPU lub CUDA.")
            return 1
        return serve_app(arguments)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="Port lokalnej strony konfiguracji")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(arguments)
    if not (3, 10) <= sys.version_info[:2] < (3, 14):
        print("Wheelczur wymaga Pythona 3.10–3.13.")
        return 1
    url = f"http://127.0.0.1:{args.port}/"
    manager = SetupManager(setup_url=url)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(manager, secrets.token_hex(32)))
    print(f"Wheelczur — konfiguracja: {url}\nZostaw to okno otwarte. Ctrl+C kończy pracę.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nZamykanie Wheelczura…")
    finally:
        server.server_close()
        manager.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
