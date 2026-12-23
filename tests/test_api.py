"""Bad input must give a clear message. Needs ffmpeg and the service packages."""
import shutil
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

client = TestClient(app)


@pytest.mark.parametrize("content, words", [(b"", "empty"), (b"not a video at all", "not a video")])
def test_bad_upload_is_explained(content, words):
    r = client.post("/track", files={"file": ("clip.mp4", content)})
    assert r.status_code == 400 and words in r.json()["detail"]


def test_unknown_job():
    assert client.get("/track/nope").status_code == 404


def test_health():
    assert client.get("/health").json()["ready"] is True
