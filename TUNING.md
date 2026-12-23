# Tuning log (tune pair only: MOT17-02 still, MOT17-10 moving)

400 settings, baseline tracker, camera correction off. Full table: `eval/tuning.csv`.

| Setting | Values tried | Frozen |
|---|---|---|
| min_score | 0.3 0.5 0.7 0.9 0.97 | 0.7 |
| min_iou | 0.1 0.2 0.3 0.4 0.5 | 0.3 |
| max_age_s | 0.5 1 2 3 | 3.0 |
| min_hits | 1 2 3 5 | 2 |

Combined tune scores:

| Settings | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|
| Untuned (0.5 / 0.3 / 1.0 / 3) | 36.61 | 41.39 | 39.47 | 289 |
| Highest HOTA (0.7 / 0.3 / 3.0 / 1) | 37.97 | 43.69 | 39.80 | 366 |
| **Frozen (0.7 / 0.3 / 3.0 / 2)** | 37.91 | 43.82 | 39.74 | 313 |

The frozen row gives up 0.06 HOTA against the top row for higher IDF1 and 53 fewer
switches, and keeps the tentative state that stops one-frame false alarms
(`min_hits=1` switches it off). This choice was made after seeing the tune table.

`max_age_s=3` is the edge of the grid: longer memory might score higher still.

Camera correction, same frozen settings, tune pair:

| Sequence | IDF1 off -> on | ID switches off -> on |
|---|---|---|
| 02 (still) | 42.45 -> 42.26 | 47 -> 50 |
| 10 (moving) | 45.48 -> 50.73 | 266 -> 207 |

## Tried and rejected: maximise total overlap instead of pair count

Looking at one test-sequence ID switch showed the matcher breaking a 0.95-overlap
pair to make two weak ones. Because it was found on a test sequence, the fix
(`cost = -IoU for allowed pairs, 0 otherwise`) was judged on the tune pair only:

| Tune pair | Pair count first (kept) | Total overlap |
|---|---|---|
| Baseline IDF1 / ID switches | 43.82 / 313 | 43.77 / 316 |
| Camera correction IDF1 / ID switches | 46.11 / 257 | 45.91 / 256 |

No gain, so it was not adopted and the test pair was not scored again.
