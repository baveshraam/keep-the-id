# Three ID switches (sequence 13)

| Image | What happened | Line responsible |
|---|---|---|
| `frame104_person32` | Small, distant person missed for 2 frames; prediction no longer overlaps (IoU 0.0). A neighbour's track takes the box | `match.py`: `overlap >= min_iou` |
| `frame141_person64` | Prediction was right (IoU 0.95) but the track was given a different box (IoU 0.31) so that two pairs could be made instead of one | `match.py`: forbidden pairs cost `FORBIDDEN`, so pair count beats overlap |
| `frame361_person47` | Out of view for 8.6 s, returns with a new ID | `tracker.py`: deleted after `max_age_s` (3 s) |

A target hidden for 2 s is remembered (limit 3 s) and coasts on its last velocity. It
keeps its ID only if the prediction still overlaps it when it returns, which for small
or turning targets it often does not.
