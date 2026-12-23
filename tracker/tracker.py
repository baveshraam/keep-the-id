"""Track life cycle: tentative -> confirmed -> lost -> deleted."""
from dataclasses import dataclass

import numpy as np

from .kalman import Kalman
from .match import match


@dataclass
class Config:
    min_score: float = 0.7   # ignore detections below this
    min_iou: float = 0.3     # least overlap that may count as the same target
    max_age_s: float = 3.0   # how long a lost track is remembered
    min_hits: int = 2          # detections needed before a track gets an ID


class Track:
    def __init__(self, det):
        self.kf = Kalman(det[:4])
        self.cls = int(det[5])
        self.id = None          # assigned on confirmation, so IDs have no holes
        self.hits = 1
        self.lost_s = 0.0


class Tracker:
    def __init__(self, config=None):
        self.cfg = config or Config()
        self.tracks = []
        self.frame = 0
        self.next_id = 1

    def update(self, dets, dt, warp=None):
        """Process one frame.

        dets: (N,6) array of x1, y1, x2, y2, score, class.
        dt:   seconds since the previous frame.
        warp: 2x3 camera motion from the previous frame, or None.
        Returns [(id, box, class, score)] for confirmed tracks seen in this frame.
        """
        cfg = self.cfg
        self.frame += 1
        dets = dets[dets[:, 4] >= cfg.min_score]

        # 1. predict where every track is now
        for t in self.tracks:
            t.kf.predict(dt)
            if warp is not None:
                t.kf.warp(warp)

        self.predicted = {t.id: t.kf.box for t in self.tracks if t.id}   # for debugging

        # 2. match
        pairs, lost, new = match(
            np.array([t.kf.box for t in self.tracks]).reshape(-1, 4),
            np.array([t.cls for t in self.tracks], int),
            dets[:, :4], dets[:, 5].astype(int), cfg.min_iou)

        # 3. matched: correct the filter, maybe confirm
        seen = []
        for i, j in pairs:
            t = self.tracks[i]
            t.kf.update(dets[j, :4])
            t.hits += 1
            t.lost_s = 0.0
            seen.append((t, dets[j]))

        # 4. unmatched tracks: age them
        for i in lost:
            self.tracks[i].lost_s += dt

        # 5. unmatched detections: start tentative tracks
        for j in new:
            t = Track(dets[j])
            self.tracks.append(t)
            seen.append((t, dets[j]))

        out = []
        for t, det in seen:
            # on the very first frame there is no history to wait for
            if t.id is None and (t.hits >= cfg.min_hits or self.frame == 1):
                t.id, self.next_id = self.next_id, self.next_id + 1
            if t.id is not None:
                out.append((t.id, det[:4].copy(), t.cls, float(det[4])))

        # 6. delete: tentative tracks on their first miss, others after max_age_s
        self.tracks = [t for t in self.tracks
                       if (t.lost_s == 0 if t.id is None else t.lost_s <= cfg.max_age_s)]
        return out
