"""Clip in, annotated H.264 clip and track list out."""
import subprocess
from pathlib import Path

import cv2

from detect import CLASSES
from tracker import Config, Tracker
from tracker.cmc import CameraMotion

MAX_SECONDS = 20
MAX_SIDE = 1280
MAX_FPS = 30
# Real video containers only. A playlist (HLS, DASH, concat) is a text file that
# points elsewhere, and ffmpeg would follow it to files on this server.
CONTAINERS = {"mov", "matroska", "avi", "mpegts", "mpeg", "flv", "asf", "ogg"}
# YOLOX scores sit far lower than the MOT17 FRCNN scores used for tuning,
# so only the score threshold differs from the frozen evaluation settings.
CONFIG = Config(min_score=0.35)


class BadInput(Exception):
    """A problem with the upload, worded for the person who uploaded it."""


def probe(path):
    """Return the duration in seconds (None if the file does not say)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_type:format=duration,format_name", "-of",
                        "default=noprint_wrappers=1", str(path)],
                       capture_output=True, text=True, timeout=60)
    info = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    name = info.get("format_name", "")
    if r.returncode or info.get("codec_type") != "video" or not CONTAINERS & set(name.split(",")):
        raise BadInput("This file is not a video we can read. Upload an MP4, MOV, WebM or AVI clip.")
    try:
        seconds = float(info["duration"])
    except (KeyError, ValueError):
        return None
    if seconds > MAX_SECONDS + 0.5:
        raise BadInput(f"The clip is {seconds:.0f} seconds long. The limit is {MAX_SECONDS} seconds.")
    return seconds


def normalise(src, dst):
    """Constant frame rate, upright, at most 1280 px, even sides.

    ffmpeg applies phone rotation, evens out variable frame rates and reads far
    more codecs than OpenCV. Cuts off one second past the limit.
    """
    scale = (f"scale=w='min({MAX_SIDE},iw)':h='min({MAX_SIDE},ih)':force_original_aspect_ratio=decrease:"
             "force_divisible_by=2")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", str(MAX_SECONDS + 1),
                        "-an", "-vf", f"fps='min({MAX_FPS},source_fps)',{scale}",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", str(dst)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise BadInput("The video is damaged or uses a format we cannot decode.")


def encoder(path, width, height, fps):
    """ffmpeg reading raw frames from a pipe, writing H.264 that browsers can play."""
    return subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE)


def draw(image, tracks):
    for tid, box, cls, _ in tracks:
        x1, y1, x2, y2 = box.astype(int)
        colour = tuple(int(c) for c in ((tid * 67) % 255, (tid * 137) % 255, (tid * 197) % 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        label = f"{tid} {CLASSES[cls]}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(y1, h + 6)
        cv2.rectangle(image, (x1, y - h - 6), (x1 + w + 4, y), colour, -1)
        light = sum(colour) > 380
        cv2.putText(image, label, (x1 + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0) if light else (255, 255, 255), 1, cv2.LINE_AA)


def process(src, workdir, detector, progress=lambda fraction: None):
    """Track one clip. Writes workdir/result.mp4 and returns the list of tracks."""
    workdir = Path(workdir)
    norm = workdir / "normalised.mp4"
    normalise(src, norm)
    video = cv2.VideoCapture(str(norm))
    fps = video.get(cv2.CAP_PROP_FPS)
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total < 2 or fps <= 0:
        raise BadInput("The video has no frames to track.")
    if total / fps > MAX_SECONDS + 0.5:        # for files that did not state a duration
        raise BadInput(f"The clip is longer than {MAX_SECONDS} seconds.")

    tracker, motion, seen, frame = Tracker(CONFIG), CameraMotion(), {}, 0
    out = encoder(workdir / "result.mp4", width, height, fps)
    try:
        while True:
            ok, image = video.read()
            if not ok:
                break
            dets = detector(image)
            warp = motion(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                          dets[dets[:, 4] >= CONFIG.min_score, :4])
            tracks = tracker.update(dets, 1 / fps, warp)
            for tid, _, cls, _ in tracks:
                entry = seen.setdefault(tid, {"id": tid, "class": CLASSES[cls],
                                              "first_seen_s": round(frame / fps, 2)})
                entry["last_seen_s"] = round(frame / fps, 2)
            draw(image, tracks)
            out.stdin.write(image.tobytes())
            frame += 1
            progress(min(frame / total, 0.99))
    finally:
        out.stdin.close()
        out.wait()
        video.release()
        norm.unlink(missing_ok=True)
    if out.returncode:
        raise RuntimeError("ffmpeg could not write the result")
    return [seen[i] for i in sorted(seen)]
