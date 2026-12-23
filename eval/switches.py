"""Find ID switches, say which line of logic caused each, save before/after images.

    python eval/switches.py --seq 13            table of all switches and their causes
    python eval/switches.py --seq 13 --save 104:32 141:64    write images for those switches
"""
import argparse
import collections
import os
from pathlib import Path

import cv2
import numpy as np

from run import ROOT, Config, Tracker, camera_motion, load, seq_dir
from tracker.match import iou, match


def ground_truth(data, seq):
    g = np.loadtxt(seq_dir(data, seq) / "gt" / "gt.txt", delimiter=",")
    g = g[(g[:, 6] == 1) & (g[:, 7] == 1)]          # evaluated pedestrians only
    return {int(f): (g[g[:, 0] == f, 1].astype(int),
                     np.c_[g[g[:, 0] == f, 2:4], g[g[:, 0] == f, 2:4] + g[g[:, 0] == f, 4:6]],
                     g[g[:, 0] == f, 8]) for f in np.unique(g[:, 0])}


def find(data, seq, cmc=True):
    info, frames = load(data, seq)
    warps = camera_motion(data, seq, info, frames) if cmc else [None] * len(frames)
    cfg, gt = Config(), ground_truth(data, seq)
    tracker, dt = Tracker(cfg), 1 / float(info["frameRate"])
    last, events = {}, []               # gt id -> (tracker id, frame, box)
    for f, (dets, warp) in enumerate(zip(frames, warps), start=1):
        out = tracker.update(dets, dt, warp)
        if f not in gt or not out:
            continue
        ids, boxes, visible = gt[f]
        ours = np.array([o[1] for o in out])
        zero = np.zeros(len(boxes)), np.zeros(len(ours))
        for i, j in match(boxes, zero[0], ours, zero[1], 0.5)[0]:
            person, tid = ids[i], out[j][0]
            if person in last and last[person][0] != tid:
                old, old_f, old_box = last[person]
                gap = (f - old_f - 1) / float(info["frameRate"])
                pred = tracker.predicted.get(old)
                if pred is None:
                    cause = "old track already deleted (max_age_s)"
                    overlap = None
                else:
                    overlap = float(iou(pred[None], ours[j][None])[0, 0])
                    if any(o[0] == old for o in out):
                        cause = "old ID taken by another box (assignment)"
                    elif overlap < cfg.min_iou:
                        cause = "prediction too far from detection (min_iou gate)"
                    else:
                        cause = "gate passed, another track won the box (Hungarian)"
                events.append(dict(frame=f, before=old_f, person=int(person), old=old, new=tid,
                                   gap_s=round(gap, 2), visible=round(float(visible[i]), 2),
                                   pred_iou=None if overlap is None else round(overlap, 2),
                                   camera_px=0 if warp is None else round(float(np.hypot(*warp[:, 2]))),
                                   cause=cause, old_box=old_box, new_box=ours[j]))
            last[person] = (tid, f, ours[j])
    return info, events


def save(data, seq, info, event, folder):
    video = cv2.VideoCapture(str(Path(data) / f"MOT17-{seq}.webm"))
    panels = []
    for frame, box, tid, label in ((event["before"], event["old_box"], event["old"], "before"),
                                   (event["frame"], event["new_box"], event["new"], "after")):
        video.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
        image = video.read()[1]
        scale = image.shape[1] / int(info["imWidth"])
        x1, y1, x2, y2 = (box * scale).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        # enlarged view: distant people are only a few pixels wide
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        crop = image[max(cy - 50, 0):cy + 50, max(cx - 50, 0):cx + 50]
        zoom = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        image[-zoom.shape[0]:, :zoom.shape[1]] = zoom
        cv2.putText(image, f"{label}: frame {frame}, ID {tid}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        panels.append(image)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"seq{seq}_frame{event['frame']}_person{event['person']}.jpg"
    cv2.imwrite(str(path), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("MOT_DATA", str(ROOT / "data")))
    p.add_argument("--seq", default="13")
    p.add_argument("--save", nargs="*", default=[], help="frame:person pairs")
    a = p.parse_args()
    info, events = find(a.data, a.seq)
    show = ["frame", "before", "person", "old", "new", "gap_s", "visible", "pred_iou", "camera_px", "cause"]
    print(len(events), "switches;", dict(collections.Counter(e["cause"] for e in events)))
    for e in events:
        if a.save and f"{e['frame']}:{e['person']}" in a.save:
            print({k: e[k] for k in show})
            save(a.data, a.seq, info, e, ROOT / "docs" / "id_switches")
        elif not a.save:
            print({k: e[k] for k in show})
