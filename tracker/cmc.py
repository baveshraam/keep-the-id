"""Camera-motion correction: how did the BACKGROUND move since the last frame?"""
import cv2
import numpy as np

MIN_INLIERS = 15
MIN_INLIER_RATIO = 0.5


class CameraMotion:
    def __init__(self):
        self.prev = None
        self.prev_boxes = None
        self.failed = 0     # frames where no trustworthy motion was found

    def __call__(self, gray, boxes):
        """gray: current frame. boxes: (N,4) detections in the same pixels.

        Returns a 2x3 transform (rotation, zoom, shift) from the previous frame
        to this one, or None if it cannot be trusted.
        """
        prev, prev_boxes = self.prev, self.prev_boxes
        self.prev, self.prev_boxes = gray, boxes
        if prev is None:
            return None
        A = self._estimate(prev, gray, prev_boxes)
        self.failed += A is None
        return A

    @staticmethod
    def _estimate(prev, gray, boxes):
        mask = np.full(prev.shape, 255, np.uint8)
        for x1, y1, x2, y2 in np.clip(boxes, 0, None).astype(int):
            mask[y1:y2, x1:x2] = 0      # targets move by themselves: ignore them
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=500, qualityLevel=0.01,
                                      minDistance=7, mask=mask)
        if pts is None or len(pts) < MIN_INLIERS:
            return None
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
        ok = ok.ravel() == 1
        if ok.sum() < MIN_INLIERS:
            return None
        A, inliers = cv2.estimateAffinePartial2D(pts[ok], moved[ok], method=cv2.RANSAC,
                                                 ransacReprojThreshold=3.0)
        if A is None or inliers.sum() < MIN_INLIERS or inliers.mean() < MIN_INLIER_RATIO:
            return None
        return A
