"""The setup page works before Flask, OpenCV or the ML stack is installed."""

from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import json
import threading

import pytest
import web_app


def test_installer_is_standard_library_only():
    import subprocess
    import sys

    process = subprocess.run([sys.executable, "-S", "web_app.py", "--help"], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert "--no-browser" in process.stdout


def test_setup_endpoints_only_accept_fixed_authenticated_actions(tmp_path, monkeypatch):
    manager = web_app.SetupManager(tmp_path)
    called = []
    monkeypatch.setattr(manager, "start", lambda action: called.append(action) or True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.make_handler(manager, "local-token"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url) as response:
            html = response.read().decode()
        assert 'content="local-token"' in html and "Przygotuj / aktualizuj CPU" in html
        with urlopen(url + "/api/setup") as response:
            assert not json.load(response)["environments"]["cpu"]
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url + "/api/setup/cpu", method="POST"))
        assert error.value.code == 403 and not called
        with urlopen(Request(url + "/api/setup/cpu", method="POST", headers={"X-Setup-Token": "local-token"})) as response:
            assert response.status == 202
        assert called == ["cpu"]
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url + "/api/setup/arbitrary-command", method="POST", headers={"X-Setup-Token": "local-token"}))
        assert error.value.code == 404 and called == ["cpu"]
        with pytest.raises(HTTPError) as error:
            urlopen(url + "/../../pyproject.toml")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_install_buttons_prepare_selected_environment_match_model_and_get_trackers(tmp_path, monkeypatch, device):
    manager = web_app.SetupManager(tmp_path)
    folder = tmp_path / "models" / "model__001"
    folder.mkdir(parents=True)
    for name in ("front_model.joblib", "hind_model.joblib"):
        (folder / name).touch()
    (folder / "metadata.json").write_text(json.dumps({"versions": {"sklearn": "1.9.1"}}))
    commands = []
    monkeypatch.setattr(manager, "_command", lambda args: commands.append(list(map(str, args))))
    manager._work(device)
    assert manager.status()["task"]["status"] == "complete"
    assert commands[0][-2:] == ["--setup", device]
    assert commands[1][0] == str(manager.python(device))
    assert commands[1][-1] == "scikit-learn==1.9.1"
    assert commands[2][-1] == "--models"
    assert (folder / "metadata.json").is_file()


def test_failed_install_keeps_useful_error_and_allows_retry(tmp_path, monkeypatch):
    manager = web_app.SetupManager(tmp_path)

    def fail(_):
        raise RuntimeError("Network unavailable")

    monkeypatch.setattr(manager, "_command", fail)
    manager._work("cpu")
    task = manager.status()["task"]
    assert task["status"] == "error" and not task["running"]
    assert "Network unavailable" in task["logs"]
    manager.task["running"] = True
    assert manager.start("models") is False
