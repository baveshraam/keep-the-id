"""Where the time goes. Run inside the service container:

    python eval/bench.py stages clip.mp4     per-frame time of each step
    python eval/bench.py crowd               tracker time at 20, 100, 500 targets
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "service")]
from tracker import Config, Tracker          # noqa: E402
from tracker.cmc import CameraMotion         # noqa: E402
from tracker.match import iou, match         # noqa: E402


def timed(totals, name, fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    totals[name] = totals.get(name, 0) + time.perf_counter() - start
    return result


def stages(clip):
    from detect import Detector
    from video import draw
    video, detector, motion, tracker = cv2.VideoCapture(clip), Detector(), CameraMotion(), Tracker(Config(min_score=0.35))
    totals, n = {}, 0
    while True:
        ok, image = timed(totals, "decode", video.read)
        if not ok:
            break
        dets = timed(totals, "detect", detector, image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        warp = timed(totals, "camera motion", motion, gray, dets[dets[:, 4] >= 0.35, :4])
        tracks = timed(totals, "tracker", tracker.update, dets, 1 / 30, warp)
        timed(totals, "draw", draw, image, tracks)
        n += 1
    for name, s in totals.items():
        print(f"{name:14}{1000 * s / n:8.2f} ms/frame")
    print(f"{n} frames")


def crowd():
    """Synthetic people, 40x100 px, small random walk, spread over a big image."""
    rng = np.random.default_rng(0)
    for n in (20, 100, 500):
        xy = rng.uniform(0, 4000, (n, 2))
        tracker = Tracker(Config())
        frames = []
        for _ in range(60):
            xy = xy + rng.normal(0, 2, (n, 2))
            frames.append(np.c_[xy, xy + [40, 100], np.ones(n), np.zeros(n)])
        for dets in frames[:30]:
            tracker.update(dets, 1 / 30)
        totals = {}
        for dets in frames[30:]:
            boxes = np.array([t.kf.box for t in tracker.tracks])
            cls = np.zeros(len(boxes), int)
            timed(totals, "predict", lambda: [t.kf.predict(1 / 30) for t in tracker.tracks])
            timed(totals, "iou matrix", iou, boxes, dets[:, :4])
            timed(totals, "match (iou + Hungarian)", match, boxes, cls, dets[:, :4], dets[:, 5].astype(int), 0.3)
            timed(totals, "correct", lambda: [t.kf.update(d[:4]) for t, d in zip(tracker.tracks, dets)])
        print(f"--- {n} targets ({len(tracker.tracks)} tracks)")
        for name, s in totals.items():
            print(f"{name:26}{1000 * s / 30:8.2f} ms/frame")


if __name__ == "__main__":
    stages(sys.argv[2]) if sys.argv[1] == "stages" else crowd()
