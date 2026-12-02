"""Upload, asynchronous inference, hot-swapping and browser-video delivery."""

from io import BytesIO
from pathlib import Path
import json
import shutil
import threading
import time

import pytest

from canine_limb import web
from canine_limb.model_versions import MODEL_FILES, available_versions, resolve_version
from test_evaluation import saved_version, evaluation_models
from test_training import training_models, training_video


@pytest.fixture
def web_app(tmp_path, saved_version, monkeypatch):
    # Keep real feature extraction, classifiers, normalization and video encoding;
    # only replace ONNX inference with the existing deterministic test doubles.
    tracker = tmp_path / "onnx"
    tracker.mkdir()
    for name in web.MODEL_HASHES:
        (tracker / name).touch()
    app = web.create_app({"TESTING": True, "MODEL_ROOT": saved_version.parent,
                          "TRACKER_MODELS_DIR": tracker, "DATA_ROOT": tmp_path / "web"})
    yield app
    app.extensions["jobs"].executor.shutdown(wait=True)


def wait_job(client, identifier, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{identifier}")
        assert response.status_code == 200
        job = response.get_json()
        if job["status"] in ("complete", "error"):
            return job
        threading.Event().wait(0.02)
    pytest.fail("Background analysis did not finish")


def upload(client, video, filename="walk.mp4"):
    return client.post("/api/jobs", data={"video": (BytesIO(video.read_bytes()), filename)},
                       headers={"X-Wheelczur-Upload": "1"})


def test_upload_runs_real_pipeline_and_serves_playable_video(web_app, training_video, evaluation_models):
    client = web_app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/web_static/app.js").status_code == 200
    assert client.get("/api/status").get_json()["ready"]
    response = upload(client, training_video(), "../../../film psa.MP4")
    assert response.status_code == 202
    job = wait_job(client, response.get_json()["id"])
    assert job["status"] == "complete", job["message"]
    assert job["filename"] == "film psa.MP4"
    assert job["result"]["models"]["front"]["scores"] == pytest.approx({"zdrowy": .75, "chory": .25})
    assert job["result"]["models"]["hind"]["prediction"] == "chory"
    assert "output" not in job
    assert not list(Path(web_app.config["DATA_ROOT"]).rglob("input.mp4"))
    video_url = job["files"]["tracking/tracking.mp4"]
    with client.get(video_url, headers={"Range": "bytes=0-63"}) as media:
        assert media.status_code == 206 and len(media.data) == 64
        assert media.mimetype == "video/mp4"
        assert media.headers["Content-Range"].startswith("bytes 0-63/")
    with client.get(video_url + "?download=1") as download:
        assert "attachment;" in download.headers["Content-Disposition"]
        assert b"avc1" in download.data  # H.264, not the original mp4v codec.
    with client.get(job["files"]["raport.html"]) as report:
        assert b"tracking/tracking.mp4" in report.data
    for name in ("wyniki.json", "wyniki.csv", "wyniki_okien.csv", "tracking/front.csv"):
        with client.get(job["files"][name]) as artifact:
            assert artifact.status_code == 200 and artifact.data
    for path in ("metadata.json", "../../../models/model_V001/front_model.joblib", "input.mp4"):
        assert client.get(f"/results/{job['id']}/{path}").status_code == 404
    assert client.get("/api/jobs/invalid-id").status_code == 404
    # Finished results survive a server restart.
    another = web.create_app(dict(web_app.config))
    try:
        assert another.test_client().get(response.get_json()["status_url"]).get_json()["status"] == "complete"
    finally:
        another.extensions["jobs"].executor.shutdown(wait=True)


def test_newest_model_is_selected_for_each_new_upload(web_app, saved_version, training_video, evaluation_models):
    client = web_app.test_client()
    video = training_video()
    first = upload(client, video).get_json()["id"]
    assert wait_job(client, first)["model_version"] == "model_V001"
    version = saved_version.parent / "model__10"
    shutil.copytree(saved_version, version)
    (saved_version.parent / "model__999").mkdir()  # Incomplete copy must not replace the good version.
    second = upload(client, video).get_json()["id"]
    assert wait_job(client, second)["model_version"] == "model__10"
    assert client.get("/api/status").get_json()["model_version"] == "model__10"
    assert client.get(f"/api/jobs/{first}").get_json()["model_version"] == "model_V001"


def test_bad_files_limits_and_quality_errors(web_app, training_video, evaluation_models):
    client = web_app.test_client()
    video = training_video()
    assert client.post("/api/jobs").status_code == 403
    assert client.post("/api/jobs", headers={"X-Wheelczur-Upload": "1"}).status_code == 400
    assert upload(client, video, "bad.txt").status_code == 400
    empty = client.post("/api/jobs", data={"video": (BytesIO(b""), "empty.mp4")}, headers={"X-Wheelczur-Upload": "1"})
    assert empty.status_code == 400
    web_app.config["MAX_VIDEO_BYTES"] = 10
    assert upload(client, video).status_code == 413
    assert list(web_app.extensions["jobs"].root.iterdir()) == []
    web_app.config["MAX_VIDEO_BYTES"] = 500 * 1024 * 1024
    corrupt = client.post("/api/jobs", data={"video": (BytesIO(b"not a movie"), "bad.mp4")}, headers={"X-Wheelczur-Upload": "1"})
    job = wait_job(client, corrupt.get_json()["id"])
    assert job["status"] == "error" and "result" not in job and "files" not in job
    short = upload(client, training_video(count=4)).get_json()["id"]
    assert "Za mało pewnych" in wait_job(client, short)["message"]


def test_missing_models_and_runtime_mismatch_are_actionable(web_app, saved_version):
    client = web_app.test_client()
    metadata_path = saved_version / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["versions"] = {"sklearn": "0.0.0"}
    metadata_path.write_text(json.dumps(metadata))
    status = client.get("/api/status").get_json()
    assert not status["ready"] and "scikit-learn 0.0.0" in status["issues"][0]
    shutil.rmtree(saved_version)
    assert not client.get("/api/status").get_json()["ready"]
    response = client.post("/api/jobs", headers={"X-Wheelczur-Upload": "1"})
    assert response.status_code == 503 and "Brak kompletnego modelu" in response.get_json()["error"]


def test_queue_bounds_and_model_pinned_at_upload(web_app, saved_version, training_video, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    versions = []
    web_app.config["MAX_ACTIVE_JOBS"] = 2

    def blocked(config, progress):
        versions.append(config.model_version.name)
        entered.set()
        assert finish.wait(10)
        raise web.TrackingError("Test zakończony")

    monkeypatch.setattr(web, "run_evaluation", blocked)
    client = web_app.test_client()
    video = training_video()
    try:
        first = upload(client, video).get_json()["id"]
        assert entered.wait(5)
        second = upload(client, video).get_json()["id"]
        assert client.get(f"/api/jobs/{second}").get_json()["status"] == "queued"
        assert upload(client, video).status_code == 429
        shutil.copytree(saved_version, saved_version.parent / "model__002")
    finally:
        finish.set()
    assert wait_job(client, first)["status"] == "error"
    assert wait_job(client, second)["status"] == "error"
    assert versions == ["model_V001", "model_V001"]


def test_numeric_model_names(tmp_path):
    for name in ("model__2", "model__10", "model_9", "model_V001", "model__999", "other_1000"):
        folder = tmp_path / name
        folder.mkdir()
        if name != "model__999":
            for file in MODEL_FILES:
                (folder / file).touch()
    assert [p.name for p in available_versions(tmp_path)] == ["model__10", "model_9", "model__2", "model_V001"]
    assert resolve_version("model__2", tmp_path) == (tmp_path / "model__2").resolve()


def test_abandoned_jobs_become_errors_and_expire(tmp_path, web_app):
    queue = web_app.extensions["jobs"]
    identifier = queue.reserve("interrupted.mp4", Path("model__001"))
    (queue.root / identifier / "input.mp4").write_bytes(b"video")
    queue.active.clear()  # Simulate the old process exiting before completing.
    restarted = web.create_app(dict(web_app.config))
    try:
        job = restarted.test_client().get(f"/api/jobs/{identifier}").get_json()
        assert job["status"] == "error" and "ponownie uruchomiony" in job["message"]
        assert not (queue.root / identifier / "input.mp4").exists()
        path = queue.root / identifier / "job.json"
        data = json.loads(path.read_text())
        data["created"] -= 25 * 3600
        path.write_text(json.dumps(data))
        assert restarted.test_client().get(f"/api/jobs/{identifier}").status_code == 404
    finally:
        restarted.extensions["jobs"].executor.shutdown(wait=True)
