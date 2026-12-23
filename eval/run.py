"""Run the tracker on MOT17 public detections and score it with TrackEval.

    python eval/run.py --split tune
    python eval/run.py --split test --cmc

Data folder (--data or MOT_DATA) must hold:
    train/MOT17-XX-FRCNN/{det,gt,seqinfo.ini}   from MOT17Labels.zip
    MOT17-XX.webm                               preview videos (only for --cmc)
"""
import argparse
import configparser
import os
import sys
from dataclasses import asdict, fields
from pathlib import Path

import cv2
import numpy as np
import trackeval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracker import Config, Tracker          # noqa: E402
from tracker.cmc import CameraMotion         # noqa: E402

SPLITS = {"tune": ["02", "10"], "test": ["04", "13"]}     # see SPLIT.md
CAMERA = {"02": "still", "04": "still", "10": "moving", "13": "moving"}
PERSON = 0


def seq_dir(data, seq):
    return Path(data) / "train" / f"MOT17-{seq}-FRCNN"


def load(data, seq):
    """Return (seqinfo, list of (N,6) detection arrays, one per frame)."""
    ini = configparser.ConfigParser()
    ini.read(seq_dir(data, seq) / "seqinfo.ini")
    info = ini["Sequence"]
    raw = np.loadtxt(seq_dir(data, seq) / "det" / "det.txt", delimiter=",")
    frames = []
    for f in range(1, int(info["seqLength"]) + 1):
        d = raw[raw[:, 0] == f]
        frames.append(np.c_[d[:, 2:4], d[:, 2:4] + d[:, 4:6], d[:, 6],
                            np.full(len(d), PERSON)])
    return info, frames


def camera_motion(data, seq, info, frames):
    """One transform per frame, in label pixels. Cached: it ignores tracker settings."""
    cache = Path(data) / f"warps-{seq}.npy"
    if cache.exists():
        w = np.load(cache)
        return [None if np.isnan(a).any() else a for a in w]
    video = cv2.VideoCapture(str(Path(data) / f"MOT17-{seq}.webm"))
    estimate, warps = CameraMotion(), []
    for dets in frames:
        ok, image = video.read()
        assert ok, f"video for {seq} is shorter than its labels"
        scale = int(info["imWidth"]) / image.shape[1]    # previews are smaller
        A = estimate(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                     dets[dets[:, 4] >= 0.5, :4] / scale)
        if A is not None:
            A[:, 2] *= scale
        warps.append(A)
    print(f"{seq}: camera motion not trusted on {estimate.failed} of {len(frames)} frames")
    np.save(cache, [np.full((2, 3), np.nan) if a is None else a for a in warps])
    return warps


def track(data, seq, config, cmc):
    """Return MOTChallenge result rows for one sequence."""
    info, frames = load(data, seq)
    warps = camera_motion(data, seq, info, frames) if cmc else [None] * len(frames)
    tracker, dt = Tracker(config), 1 / float(info["frameRate"])
    rows = []
    for f, (dets, warp) in enumerate(zip(frames, warps), start=1):
        for tid, b, _, _ in tracker.update(dets, dt, warp):
            rows.append((f, tid, b[0], b[1], b[2] - b[0], b[3] - b[1], 1, -1, -1, -1))
    return rows


def score(data, out_dir, name, seqs):
    """TrackEval on result files already written. Returns {seq: metrics}."""
    names = {f"MOT17-{s}-FRCNN": s for s in seqs}
    evaluator = trackeval.Evaluator({
        **trackeval.Evaluator.get_default_eval_config(),
        "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
        "LOG_ON_ERROR": None})
    dataset = trackeval.datasets.MotChallenge2DBox({
        **trackeval.datasets.MotChallenge2DBox.get_default_dataset_config(),
        "GT_FOLDER": str(Path(data) / "train"), "TRACKERS_FOLDER": str(out_dir),
        "TRACKERS_TO_EVAL": [name], "SKIP_SPLIT_FOL": True, "PRINT_CONFIG": False,
        "SEQ_INFO": {n: len(load_length(data, s)) for n, s in names.items()}})
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"PRINT_CONFIG": False})]
    res = evaluator.evaluate([dataset], metrics)[0]["MotChallenge2DBox"][name]
    table = {}
    for full, r in res.items():
        r = r["pedestrian"]
        table[names.get(full, "both")] = {
            "HOTA": 100 * r["HOTA"]["HOTA"].mean(), "AssA": 100 * r["HOTA"]["AssA"].mean(),
            "IDF1": 100 * r["Identity"]["IDF1"], "MOTA": 100 * r["CLEAR"]["MOTA"],
            "IDSW": int(r["CLEAR"]["IDSW"])}
    return table


def load_length(data, seq):
    ini = configparser.ConfigParser()
    ini.read(seq_dir(data, seq) / "seqinfo.ini")
    return range(int(ini["Sequence"]["seqLength"]))


def evaluate(data, config, cmc, seqs, name, out_dir):
    target = Path(out_dir) / name / "data"
    target.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        np.savetxt(target / f"MOT17-{seq}-FRCNN.txt", track(data, seq, config, cmc),
                   fmt="%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%d")
    return score(data, out_dir, name, seqs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("MOT_DATA") or str(ROOT / "data"))
    p.add_argument("--split", choices=SPLITS, default="tune")
    p.add_argument("--cmc", action="store_true", help="camera-motion correction on")
    for f in fields(Config):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    a = p.parse_args()
    config = Config(**{f.name: getattr(a, f.name) for f in fields(Config)})
    name = f"{a.split}-{'cmc' if a.cmc else 'baseline'}"
    table = evaluate(a.data, config, a.cmc, SPLITS[a.split], name, ROOT / "output")
    print(name, asdict(config))
    print(f"{'seq':6}{'camera':8}{'HOTA':>7}{'AssA':>7}{'IDF1':>7}{'MOTA':>7}{'IDSW':>6}")
    for seq, m in table.items():
        print(f"{seq:6}{CAMERA.get(seq, ''):8}{m['HOTA']:7.2f}{m['AssA']:7.2f}"
              f"{m['IDF1']:7.2f}{m['MOTA']:7.2f}{m['IDSW']:6d}")


if __name__ == "__main__":
    main()
