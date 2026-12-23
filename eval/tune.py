"""Grid search on the TUNE pair only, baseline tracker (no camera correction).

    python eval/tune.py --data <folder>     writes eval/tuning.csv
"""
import argparse
import csv
import itertools
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from run import ROOT, SPLITS, Config, evaluate

GRID = {"min_score": [0.3, 0.5, 0.7, 0.9, 0.97],
        "min_iou": [0.1, 0.2, 0.3, 0.4, 0.5],
        "max_age_s": [0.5, 1.0, 2.0, 3.0],
        "min_hits": [1, 2, 3, 5]}


def one(job):
    data, values = job
    config = Config(**dict(zip(GRID, values)))
    with tempfile.TemporaryDirectory() as tmp:
        m = evaluate(data, config, False, SPLITS["tune"], "t", tmp)["both"]
    return {**asdict(config), **{k: round(v, 3) for k, v in m.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("MOT_DATA") or str(ROOT / "data"))
    data = p.parse_args().data
    jobs = [(data, v) for v in itertools.product(*GRID.values())]
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(one, jobs))
    rows.sort(key=lambda r: (r["HOTA"], r["IDF1"]), reverse=True)
    with open(ROOT / "eval" / "tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "settings tried. Best five:")
    for r in rows[:5]:
        print(r)
