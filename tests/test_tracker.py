"""Hand-made boxes, no video needed."""
import numpy as np

from tracker import Config, Tracker

DT = 1 / 30


def box(x, y=100, w=40, h=100, score=0.9, cls=0):
    return [x, y, x + w, y + h, score, cls]


def run(tracker, frames, warps=None):
    out = []
    for i, dets in enumerate(frames):
        warp = warps[i] if warps else None
        out.append(tracker.update(np.array(dets, float).reshape(-1, 6), DT, warp))
    return out


def ids_left_to_right(result):
    return [t[0] for t in sorted(result, key=lambda t: t[1][0])]


def test_two_targets_keep_ids_through_a_short_gap():
    frames = [[box(100 + 4 * i), box(500 - 4 * i, y=300)] for i in range(20)]
    for i in range(8, 13):          # first target is missed for 5 frames
        frames[i] = [frames[i][1]]
    out = run(Tracker(Config()), frames)
    assert ids_left_to_right(out[0]) == [1, 2]
    assert ids_left_to_right(out[-1]) == [1, 2]
    assert [t[0] for t in out[10]] == [2]   # a coasting track is not drawn


def test_track_is_dropped_after_max_age():
    frames = [[box(100)]] * 5 + [[]] * 40 + [[box(100)]] * 5
    out = run(Tracker(Config(max_age_s=1.0)), frames)
    assert out[0][0][0] == 1 and out[-1][0][0] == 2


def test_one_frame_false_alarm_gets_no_id():
    frames = [[box(100)]] * 5 + [[box(100), box(600)]] + [[box(100)]] * 5
    out = run(Tracker(Config(min_hits=3)), frames)
    assert {t[0] for frame in out for t in frame} == {1}


def test_classes_never_swap():
    frames = [[box(100, cls=0)]] * 5 + [[box(100, cls=8)]] * 5
    out = run(Tracker(Config()), frames)
    assert out[-1][0][0] != out[0][0][0]


def test_camera_jump_is_recovered_with_the_warp():
    frames = [[box(100)]] * 5 + [[box(400)]] * 5      # camera pans 300 px
    pan = np.array([[1, 0, 300], [0, 1, 0]], float)
    warps = [None] * 5 + [pan] + [None] * 4
    assert run(Tracker(Config()), frames, warps)[-1][0][0] == 1
    assert run(Tracker(Config()), frames)[-1][0][0] != 1
