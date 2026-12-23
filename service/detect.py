"""YOLOX-Nano (Apache-2.0) on ONNX Runtime, CPU only. People and boats."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parents[1] / "models" / "yolox_nano.onnx"
CLASSES = {0: "person", 8: "boat"}      # COCO class numbers
SIZE = 416
NMS_IOU = 0.45


class Detector:
    def __init__(self, path=MODEL, min_score=0.1):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.min_score = min_score
        # the model outputs offsets on three grids; rebuild those grids once
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = SIZE // stride
            xy = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2)
            grids.append(xy)
            strides.append(np.full((len(xy), 1), stride))
        self.grid, self.stride = np.vstack(grids), np.vstack(strides)

    def __call__(self, image):
        """BGR image -> (N,6) array of x1, y1, x2, y2, score, class."""
        h, w = image.shape[:2]
        scale = min(SIZE / h, SIZE / w)
        small = cv2.resize(image, (int(w * scale), int(h * scale)))
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)     # grey padding
        canvas[:small.shape[0], :small.shape[1]] = small
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0]

        centre = (out[:, :2] + self.grid) * self.stride / scale
        size = np.exp(out[:, 2:4]) * self.stride / scale
        found = []
        for cls in CLASSES:
            score = out[:, 4] * out[:, 5 + cls]     # "is an object" x "is this class"
            keep = score >= self.min_score
            if not keep.any():
                continue
            xywh = np.c_[centre[keep] - size[keep] / 2, size[keep]]
            picked = cv2.dnn.NMSBoxes(xywh.tolist(), score[keep].tolist(),
                                      self.min_score, NMS_IOU)
            for i in np.array(picked).reshape(-1):
                x, y, bw, bh = xywh[i]
                found.append([max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h),
                              score[keep][i], cls])
        return np.array(found, float).reshape(-1, 6)
