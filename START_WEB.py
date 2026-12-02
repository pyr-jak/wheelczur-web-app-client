#!/usr/bin/env python3
"""Launch Wheelczur's web setup without installing any Python packages first.

Put this file beside web_app.py in the extracted complete app, then run it.
Only Python's standard library is used. Python 3.10 through 3.13 is supported.
"""

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import webbrowser
from http.server import ThreadingHTTPServer
import secrets


REQUIRED = (
    "web_app.py",
    "launcher.py",
    "pyproject.toml",
    "canine_limb/model_versions.py",
    "canine_limb/web_templates/setup.html",
    "canine_limb/web_static/setup.js",
    "canine_limb/web_static/style.css",
)


def supported(version):
    return (3, 10) <= tuple(version[:2]) < (3, 14)


def compatible_python():
    """Use the running Python, or find a supported installed Windows/POSIX Python."""
    if supported(sys.version_info):
        return sys.executable
    candidates = []
    if os.name == "nt" and shutil.which("py"):
        candidates.extend([["py", "-3." + str(minor)] for minor in (13, 12, 11, 10)])
    candidates.extend([["python3." + str(minor)] for minor in (13, 12, 11, 10)])
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            candidates.extend([[str(Path(local) / "Programs" / "Python" /
                                    ("Python3" + str(minor)) / "python.exe")]
                               for minor in (13, 12, 11, 10)])
    probe = "import json,sys; print(json.dumps([list(sys.version_info[:2]),sys.executable]))"
    for command in candidates:
        try:
            result = subprocess.run(command + ["-c", probe], capture_output=True,
                                    text=True, timeout=8, check=False)
            if result.returncode == 0:
                version, executable = json.loads(result.stdout.strip())
                if supported(version) and Path(executable).is_file():
                    return executable
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    raise RuntimeError(
        "The Python opening this file is " + sys.version.split()[0] + ". "
        "No Python 3.10-3.13 installation could be found. "
        "Run this file with your supported Python, for example: py -3.13 START_WEB.py"
    )


def find_project(explicit=None):
    if explicit:
        candidates = [Path(explicit).expanduser().resolve()]
    else:
        bases = [Path(__file__).resolve().parent, Path.cwd()]
        candidates = list(bases)
        for base in bases:
            for pattern in ("Wheelczur-FULL-WEB-APP*", "Wheelczur-Trainer-main*"):
                candidates.extend(sorted(path for path in base.glob(pattern) if path.is_dir()))
    for directory in candidates:
        if all((directory / name).is_file() for name in REQUIRED):
            return directory.resolve()
    raise RuntimeError(
        "Cannot find the complete web application. Extract ALL files from "
        "Wheelczur-FULL-WEB-APP.zip, then put START_WEB.py in the same folder as "
        "web_app.py. Do not run it from inside the ZIP."
    )


def start_server(project, port, open_browser=True):
    # Import by the absolute file path, so starting from Downloads/IDLE also works.
    sys.path.insert(0, str(project))
    spec = importlib.util.spec_from_file_location("wheelczur_setup_launcher", project / "web_app.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    manager = setup.SetupManager(root=project)
    handler = setup.make_handler(manager, secrets.token_hex(32))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError:
        if port == 0:
            raise
        # A previous server may occupy 8765. A free port avoids a startup crash.
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        print("The usual port is busy; using a free local port instead.", flush=True)
    url = "http://127.0.0.1:" + str(server.server_port) + "/"
    manager.setup_url = url
    logging.info("Starting web setup at %s from %s", url, project)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        print("\nWheelczur web setup: " + url, flush=True)
        print("Keep this window open. Press Ctrl+C to stop.", flush=True)
        print("Prepare CPU or CUDA on the page, then click the launch button.\n", flush=True)
        if open_browser:
            try:
                if not webbrowser.open(url, new=2):
                    print("Open the address above in your browser.", flush=True)
            except Exception as exc:
                logging.warning("Automatic browser opening failed: %s", exc)
                print("Open the address above in your browser.", flush=True)
        worker.join()
    except KeyboardInterrupt:
        print("\nStopping Wheelczur...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        worker.join(timeout=5)
    return 0


def error_message(message, pause=True):
    print("\nCould not start Wheelczur:\n" + message, file=sys.stderr, flush=True)
    if pause:
        if sys.stdin is not None and sys.stdin.isatty():
            try:
                input("\nPress Enter to close this window...")
            except (EOFError, KeyboardInterrupt):
                pass
        elif os.name == "nt":
            try:
                import tkinter
                from tkinter import messagebox
                window = tkinter.Tk()
                window.withdraw()
                messagebox.showerror("Wheelczur startup error", message)
                window.destroy()
            except Exception:
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Folder containing web_app.py")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-pause", action="store_true", help="Do not wait after an error")
    parser.add_argument("--check", action="store_true", help="Check the app files without starting the server")
    args = parser.parse_args(argv)
    log_path = Path(tempfile.gettempdir()) / "Wheelczur-startup.log"
    try:
        logging.basicConfig(filename=str(log_path), encoding="utf-8", level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s", force=True)
        interpreter = compatible_python()
        if Path(interpreter).resolve() != Path(sys.executable).resolve():
            environment = os.environ.copy()
            environment["PYTHONUTF8"] = "1"
            arguments = sys.argv[1:] if argv is None else list(argv)
            print("Starting with a supported Python: " + interpreter, flush=True)
            return subprocess.call([interpreter, str(Path(__file__).resolve())] + arguments,
                                   env=environment)
        project = find_project(args.project)
        print("Python: " + sys.version.split()[0], flush=True)
        print("Application folder: " + str(project), flush=True)
        if args.check:
            print("All web launcher files are present. No extra packages are needed for setup.", flush=True)
            return 0
        if not 0 <= args.port <= 65535:
            raise ValueError("The port must be between 0 and 65535.")
        return start_server(project, args.port, open_browser=not args.no_browser)
    except Exception as exc:
        logging.exception("Wheelczur startup failed")
        error_message(str(exc) + "\n\nStartup log: " + str(log_path), pause=not args.no_pause)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
