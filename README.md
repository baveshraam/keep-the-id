# Keep the ID: tracking from a moving camera

Upload a clip of up to 20 s; get it back with a box and an ID on every person and boat.

## Run

```
docker compose up
```

Open <http://localhost:8080>. The first start downloads about 250 MB and builds the image:
several minutes, longer on a slow link (7 minutes at about 1 MB/s, 25 on one slower run).
Try `samples/street_10s.mp4`, then `samples/not_a_video.mp4`.

## API

```
curl -F "file=@samples/street_10s.mp4" http://localhost:8080/track     # {"job_id":"..."}
curl http://localhost:8080/track/<job_id>     # progress, then video_url and tracks
curl http://localhost:8080/health             # version, ready
```

## How it works

gateway (nginx) -> FastAPI -> one background worker: ffmpeg normalise -> YOLOX-Nano ->
camera motion -> **tracker** -> draw -> H.264. The tracker (`tracker/`): constant-velocity
Kalman prediction, cost `1 - IoU` within the same class, Hungarian matching, and a
tentative / confirmed / lost life cycle. The improvement is camera-motion correction:
optical flow on background corners, a RANSAC similarity transform, applied to each
track's position and velocity before matching.

## Results

Tuned on MOT17-02 and 10, tested on 04 and 13 ([SPLIT.md](SPLIT.md), [TUNING.md](TUNING.md)).
MOT17 FRCNN public detections, TrackEval. Each test run once per version.

| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| Baseline | still camera (04) | 55.38 | 65.14 | 53.65 | 24 |
| Baseline | moving camera (13) | 45.41 | 53.30 | 47.84 | 216 |
| With camera correction | still camera (04) | 55.38 | 65.14 | 53.65 | 24 |
| With camera correction | moving camera (13) | 49.77 | 60.25 | 49.29 | 162 |

IDF1 (and HOTA's association part, AssA: 47.10 -> 55.70 on 13) matters most here: it
says whether a target keeps one identity. MOTA is mostly the detector's misses.

Measured on an Intel i9-13900HX laptop, no GPU, Docker limited to 4 CPUs and 6 GB:
10 s clip about 21 s, 20 s clip about 53 s. Per frame at 960x540: detector 25 ms,
camera motion 19 ms, tracker 2 ms. The tracker container used about 130 MB when idle
after a job.

## Three ID switches (sequence 13, images in `docs/id_switches/`)

| Image | What happened | Line responsible |
|---|---|---|
| `frame104_person32` | Small, distant person missed for 2 frames; prediction no longer overlaps (IoU 0.0). A neighbour's track takes the box | `match.py`: `overlap >= min_iou` |
| `frame141_person64` | Prediction was right (IoU 0.95) but the track was given a different box (IoU 0.31) so that two pairs could be made instead of one | `match.py`: forbidden pairs cost `FORBIDDEN`, so pair count beats overlap |
| `frame361_person47` | Out of view for 8.6 s, returns with a new ID | `tracker.py`: deleted after `max_age_s` (3 s) |

A target hidden for 2 s is remembered (limit 3 s) and coasts on its last velocity. It
keeps its ID only if the prediction still overlaps it when it returns, which for small
or turning targets it often does not.

## One decision and what it cost

Camera correction over a second low-score pass or appearance matching: it fits the
moving-camera problem, needs no model, and FRCNN scores are nearly all close to 1, so a
second pass had little to work with. Cost: 19 ms per frame in the product, a dependence
on video frames (not only boxes), and nothing gained on a still camera.

## What still fails

- YOLOX-Nano misses small people (on the tune videos: 95% of visible people at least
  100 px tall found, 38% of all).
- Small boxes: a few pixels of error gives zero overlap.
- Matching prefers more pairs over better pairs (frame 141). The obvious fix did not
  help on the tune videos ([TUNING.md](TUNING.md)), so it is not in.
- Camera correction needs still background. Open water has little; it then does nothing.
- No appearance model, so no recovery after long occlusion.
- Jobs live in memory and run one at a time.

## Reproduce the numbers (Python 3.11)

```
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-eval.txt
mkdir data && cd data
curl -O https://motchallenge.net/data/MOT17Labels.zip && python -m zipfile -e MOT17Labels.zip .
for s in 02 04 10 13; do curl -o MOT17-$s.webm https://motchallenge.net/sequenceVideos/MOT17-$s-FRCNN-raw.webm; done
cd .. && python eval/run.py --split test && python eval/run.py --split test --cmc
python eval/switches.py --seq 13
```

`eval/tune.py` repeats the grid search; `eval/bench.py` the timings.
Tests: `pip install -r service/requirements.txt pytest httpx && pytest` (API tests need ffmpeg).

## Sources and AI use

- YOLOX-Nano weights: [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) release
  0.1.1rc0, Apache-2.0 (`models/LICENSE-YOLOX`).
- Scoring: [TrackEval](https://github.com/JonathonLuiten/TrackEval), MIT.
- Design follows the published SORT approach; code written for this task.
- Sample clip: see [samples/README.md](samples/README.md).
- AI tools: Claude Code wrote the code and documentation and ran the experiments under my
  direction.
