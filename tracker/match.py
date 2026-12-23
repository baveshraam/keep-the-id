"""Which detection belongs to which track."""
import numpy as np
from scipy.optimize import linear_sum_assignment

FORBIDDEN = 1e6


def iou(a, b):
    """Overlap of every box in a (N,4) with every box in b (M,4) -> (N,M)."""
    a, b = a[:, None, :], b[None, :, :]
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def match(track_boxes, track_cls, det_boxes, det_cls, min_iou):
    """Return (pairs, unmatched_track_indexes, unmatched_det_indexes).

    Cost is 1 - IoU. Pairs of different class or with too little overlap are
    forbidden. A forbidden pair costs far more than any allowed one, so the
    Hungarian solver first makes as MANY allowed pairs as it can, and only then
    picks the set with the lowest total cost. It can therefore break one very
    good pair to make two weak ones (see README, "What still fails").
    """
    pairs = []
    if len(track_boxes) and len(det_boxes):
        overlap = iou(track_boxes, det_boxes)
        allowed = (overlap >= min_iou) & (track_cls[:, None] == det_cls[None, :])
        cost = np.where(allowed, 1 - overlap, FORBIDDEN)
        rows, cols = linear_sum_assignment(cost)
        pairs = [(r, c) for r, c in zip(rows, cols) if allowed[r, c]]
    used_t = {r for r, _ in pairs}
    used_d = {c for _, c in pairs}
    return (pairs,
            [i for i in range(len(track_boxes)) if i not in used_t],
            [j for j in range(len(det_boxes)) if j not in used_d])
