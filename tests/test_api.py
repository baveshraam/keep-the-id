"""Bad input must give a clear message. Needs ffmpeg and the service packages."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
if not shutil.which("ffprobe"):
    pytest.skip("ffmpeg is not installed", allow_module_level=True)

from fastapi.testclient import TestClient      # noqa: E402

from service.app import app                     # noqa: E402
from video import BadInput, probe             # noqa: E402  (path set by app)

client = TestClient(app)


@pytest.mark.parametrize("content, words", [(b"", "empty"), (b"not a video at all", "not a video")])
def test_bad_upload_is_explained(content, words):
    r = client.post("/track", files={"file": ("clip.mp4", content)})
    assert r.status_code == 400 and words in r.json()["detail"]


def test_unknown_job():
    assert client.get("/track/nope").status_code == 404


def test_health():
    assert client.get("/health").json()["ready"] is True


def test_playlist_cannot_read_files_on_the_server(monkeypatch, tmp_path):
    """ffmpeg follows file:// entries in playlists, so playlists are refused.

    Older ffmpeg builds (like the one in the container) open such a playlist and
    newer ones refuse it, so the ffprobe answer is faked to test our own check.
    """
    answer = "codec_type=video\nformat_name=hls\nduration=2.0\n"
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, answer, ""))
    with pytest.raises(BadInput):
        probe(tmp_path / "upload")
