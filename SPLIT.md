# Sequence split (committed before any tracker run)

| Use | Still camera | Moving camera |
|---|---|---|
| Tune | MOT17-02 | MOT17-10 |
| Test | MOT17-04 | MOT17-13 |

All use the FRCNN public detections.

Why these:
- Test sequences have many identities (04: 83, 13: 110), so ID metrics are less noisy.
- 05, 09 and 11 are not used.

Rules: settings are chosen on the tune pair only, then frozen. The test pair is
scored once per tracker version.

What had been looked at when this was written: label files only (counts and
detection score spread). No tracker had been run on any sequence.
