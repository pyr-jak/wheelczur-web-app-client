"""Local upload UI, using the existing evaluation pipeline in one background worker."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import copy
import json
import logging
import re
import shutil
import subprocess
import threading
import time
import uuid

from flask import Flask, abort, jsonify, render_template, request, send_file, url_for
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
import sklearn

from .evaluation import EvaluationConfig, run_evaluation
from .model_versions import available_versions, resolve_version
from .models import MODEL_HASHES
from .runtime import TrackingError, parse_device


ROOT = Path(__file__).resolve().parents[1]
JOB_ID = re.compile(r"[a-f0-9]{32}")
ARTIFACTS = {
    "raport.html": "text/html",
    "wyniki.json": "application/json",
    "wyniki.csv": "text/csv",
    "wyniki_okien.csv": "text/csv",
    "tracking/tracking.mp4": "video/mp4",
    "tracking/front.csv": "text/csv",
    "tracking/hind.csv": "text/csv",
    "tracking/normalization.json": "application/json",
}
LOG = logging.getLogger(__name__)


def browser_video(path):
    """OpenCV writes MPEG-4 Part 2; convert to H.264 for browser playback/seeking."""
    import imageio_ffmpeg

    path = Path(path)
    temporary = path.with_name(".browser.mp4")
    try:
        process = subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-y", "-i", str(path), "-map", "0:v:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "2",
            "-movflags", "+faststart", str(temporary),
        ], capture_output=True, timeout=1800, check=False)
        if process.returncode or not temporary.is_file() or not temporary.stat().st_size:
            LOG.error("FFmpeg failed: %s", process.stderr.decode(errors="replace")[-2000:])
            raise TrackingError("Nie udało się przygotować podglądu wideo. Spróbuj ponownie lub zaktualizuj środowisko CPU/CUDA.")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class JobQueue:
    def __init__(self, app):
        self.app = app
        self.root = Path(app.config["DATA_ROOT"]).resolve() / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wheelczur")
        self.lock = threading.RLock()
        self.active = {}
        self.cleanup()
        # A stopped server cannot resume an in-flight inference. Preserve the error
        # across restarts, while completed results remain available until expiry.
        for path in self.root.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                if job["status"] not in ("complete", "error"):
                    job.update(status="error", message="Serwer został ponownie uruchomiony. Prześlij film jeszcze raz.")
                    self._save(job)
                    self._remove_input(job)
            except (OSError, ValueError, KeyError):
                LOG.warning("Ignoring invalid job record: %s", path)

    def _save(self, job):
        folder = self.root / job["id"]
        temporary = folder / ".job.json.tmp"
        temporary.write_text(json.dumps(job, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(folder / "job.json")

    def cleanup(self):
        cutoff = time.time() - self.app.config["RETENTION_HOURS"] * 3600
        with self.lock:
            for path in self.root.iterdir():
                if (JOB_ID.fullmatch(path.name) and path.is_dir() and path.name not in self.active
                        and path.stat().st_mtime < cutoff):
                    shutil.rmtree(path)

    def reserve(self, filename, version):
        with self.lock:
            self.cleanup()
            if len(self.active) >= self.app.config["MAX_ACTIVE_JOBS"]:
                return None
            identifier = uuid.uuid4().hex
            (self.root / identifier).mkdir()
            job = {"id": identifier, "filename": filename, "model_version": version.name,
                   "status": "receiving", "progress": 0, "message": "Odbieranie filmu…",
                   "created": time.time()}
            self._save(job)
            self.active[identifier] = job
            return identifier

    def discard(self, identifier):
        with self.lock:
            self.active.pop(identifier, None)
            shutil.rmtree(self.root / identifier, ignore_errors=True)

    def get(self, identifier):
        if not JOB_ID.fullmatch(identifier):
            return None
        with self.lock:
            if identifier in self.active:
                return copy.deepcopy(self.active[identifier])
            path = self.root / identifier / "job.json"
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                if time.time() - job["created"] > self.app.config["RETENTION_HOURS"] * 3600:
                    return None
                return job
            except (OSError, ValueError, KeyError):
                return None

    def _update(self, identifier, **values):
        with self.lock:
            self.active[identifier].update(values)

    def submit(self, identifier, version):
        self._update(identifier, status="queued", message="Film czeka na analizę…")
        with self.lock:
            self._save(self.active[identifier])
        self.executor.submit(self._run, identifier, version)

    def _remove_input(self, job):
        (self.root / job["id"] / "input.mp4").unlink(missing_ok=True)

    def _run(self, identifier, version):
        folder = self.root / identifier
        self._update(identifier, status="processing", progress=2, message="Wczytywanie modeli…")

        def progress(message):
            match = re.fullmatch(r"Processed (scan|track): (\d+)/(\d+)", message)
            if match:
                phase, done, total = match[1], int(match[2]), int(match[3])
                base, span, label = ((3, 32, "Wykrywanie psa") if phase == "scan"
                                     else (35, 55, "Śledzenie kończyn"))
                percent = base + span * min(1, done / total) if total else base
                self._update(identifier, progress=round(percent, 1), message=f"{label}: {done}/{total or '?'} klatek")

        try:
            config = EvaluationConfig(folder / "input.mp4", version, folder / "results",
                                      self.app.config["DEVICE"], Path(self.app.config["TRACKER_MODELS_DIR"]))
            result = run_evaluation(config, progress)
            self._update(identifier, progress=93, message="Przygotowywanie filmu do odtwarzania…")
            output = Path(result["output_dir"])
            browser_video(output / "tracking" / "tracking.mp4")
            public = {key: result[key] for key in (
                "model_version", "models", "agreement", "score_note", "tracking", "processing_seconds")}
            self._update(identifier, status="complete", progress=100, message="Analiza zakończona.",
                         result=public, output=output.relative_to(folder).as_posix())
        except (TrackingError, ValueError, OSError, ImportError) as exc:
            LOG.warning("Analysis failed for %s: %s", identifier, exc)
            self._update(identifier, status="error", message=str(exc))
        except Exception:
            LOG.exception("Unexpected analysis failure for %s", identifier)
            self._update(identifier, status="error", message="Analiza nie powiodła się. Szczegóły zapisano w logu serwera.")
        finally:
            with self.lock:
                job = self.active[identifier]
                try:
                    self._remove_input(job)
                    self._save(job)
                finally:
                    self.active.pop(identifier, None)


def model_status(app):
    versions = available_versions(app.config["MODEL_ROOT"])
    issues = []
    if not versions:
        issues.append("Brak kompletnego modelu. Wklej folder model__002 (lub model_V002) do models/.")
    else:
        try:
            metadata = json.loads((versions[0] / "metadata.json").read_text(encoding="utf-8"))
            trained = metadata.get("versions", {}).get("sklearn")
            if trained and trained != sklearn.__version__:
                issues.append(f"Model wymaga scikit-learn {trained}; środowisko ma {sklearn.__version__}. "
                              "Zaktualizuj środowisko na stronie konfiguracji.")
        except (OSError, ValueError, AttributeError):
            issues.append("Nie można odczytać metadata.json najnowszego modelu.")
    missing = [name for name in MODEL_HASHES if not (Path(app.config["TRACKER_MODELS_DIR"]) / name).is_file()]
    if missing:
        issues.append("Brak modeli trackera. Na stronie konfiguracji kliknij „Pobierz modele trackera”.")
    return {"ready": not issues, "issues": issues, "model_version": versions[0].name if versions else None,
            "versions": [path.name for path in versions], "device": app.config["DEVICE"],
            "max_upload_mb": app.config["MAX_VIDEO_BYTES"] // (1024 * 1024)}


def create_app(config=None):
    app = Flask(__name__, template_folder="web_templates", static_folder="web_static")
    app.config.from_mapping(MODEL_ROOT=ROOT / "models", TRACKER_MODELS_DIR=ROOT / "canine_limb" / "models",
                            DATA_ROOT=ROOT / "web_data", DEVICE="cpu", MAX_VIDEO_BYTES=500 * 1024 * 1024,
                            MAX_ACTIVE_JOBS=4, RETENTION_HOURS=24, SETUP_URL="http://127.0.0.1:8765/")
    app.config.update(config or {})
    app.config["MAX_CONTENT_LENGTH"] = app.config["MAX_VIDEO_BYTES"] + 1024 * 1024
    app.config["MAX_FORM_PARTS"] = 4
    parse_device(app.config["DEVICE"])
    jobs = JobQueue(app)
    app.extensions["jobs"] = jobs

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        message = ("Film jest za duży. Limit: " + str(app.config["MAX_VIDEO_BYTES"] // (1024 * 1024)) + " MB."
                   if error.code == 413 else str(error.description))
        return jsonify(error=message), error.code

    @app.get("/")
    def index():
        return render_template("index.html", setup_url=app.config["SETUP_URL"])

    @app.get("/api/status")
    def status():
        return jsonify(model_status(app))

    @app.post("/api/jobs")
    def upload():
        # Custom header prevents cross-origin form submissions to a local server.
        if request.headers.get("X-Wheelczur-Upload") != "1":
            abort(403, description="Odśwież stronę przed przesłaniem filmu.")
        status = model_status(app)
        if not status["ready"]:
            return jsonify(error=" ".join(status["issues"])), 503
        file = request.files.get("video")
        if file is None or not file.filename:
            abort(400, description="Wybierz film MP4.")
        filename = file.filename.replace("\\", "/").rsplit("/", 1)[-1][:255]
        if Path(filename).suffix.lower() != ".mp4":
            abort(400, description="Obsługiwane są filmy .mp4. Przekonwertuj nagranie do MP4.")
        # Select anew for EVERY upload. No cached classifier and no server restart.
        version = resolve_version(None, app.config["MODEL_ROOT"])
        identifier = jobs.reserve(filename, version)
        if identifier is None:
            abort(429, description="Kolejka jest pełna. Spróbuj ponownie po zakończeniu bieżącej analizy.")
        try:
            size = 0
            with (jobs.root / identifier / "input.mp4").open("wb") as handle:
                for chunk in iter(lambda: file.stream.read(1024 * 1024), b""):
                    size += len(chunk)
                    if size > app.config["MAX_VIDEO_BYTES"]:
                        raise RequestEntityTooLarge()
                    handle.write(chunk)
            if not size:
                abort(400, description="Wybrany film jest pusty.")
            jobs.submit(identifier, version)
        except Exception:
            jobs.discard(identifier)
            raise
        return jsonify(id=identifier, status_url=url_for("job_status", identifier=identifier)), 202

    @app.get("/api/jobs/<identifier>")
    def job_status(identifier):
        job = jobs.get(identifier)
        if job is None:
            abort(404, description="Nie znaleziono analizy lub wynik wygasł. Prześlij film ponownie.")
        job.pop("output", None)
        if job["status"] == "complete":
            job["files"] = {name: url_for("artifact", identifier=identifier, name=name) for name in ARTIFACTS}
        return jsonify(job)

    @app.get("/results/<identifier>/<path:name>")
    def artifact(identifier, name):
        job = jobs.get(identifier)
        if job is None or job["status"] != "complete" or name not in ARTIFACTS:
            abort(404, description="Plik nie jest dostępny.")
        base = (jobs.root / identifier).resolve()
        path = (base / job["output"] / name).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            abort(404)
        return send_file(path, mimetype=ARTIFACTS[name], conditional=True,
                         as_attachment=request.args.get("download") == "1", download_name=Path(name).name)

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Wheelczur — strona do analizy nagrań")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-root", type=Path, default=ROOT / "models")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "canine_limb" / "models")
    parser.add_argument("--data-root", type=Path, default=ROOT / "web_data")
    parser.add_argument("--setup-url", default="http://127.0.0.1:8765/")
    args = parser.parse_args(argv)
    from waitress import serve

    app = create_app({"MODEL_ROOT": args.model_root, "TRACKER_MODELS_DIR": args.models_dir,
                      "DATA_ROOT": args.data_root, "DEVICE": args.device, "SETUP_URL": args.setup_url})
    print(f"Wheelczur: http://{args.host}:{args.port} ({args.device})", flush=True)
    try:
        serve(app, host=args.host, port=args.port, threads=4,
              max_request_body_size=app.config["MAX_CONTENT_LENGTH"])
    finally:
        app.extensions["jobs"].executor.shutdown(wait=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
