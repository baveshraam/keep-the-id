"""Constant-velocity Kalman filter for one box.

State: [cx, cy, aspect, height, vcx, vcy, vaspect, vheight].
Velocities are per SECOND, so uneven frame rates only change dt.
Noise grows with box height: a near (large) target moves more pixels.
"""
import numpy as np

POS = 1 / 20    # position noise, as a fraction of box height
VEL = 1 / 160   # velocity noise per frame at 30 fps, same unit
REF_FPS = 30    # frame rate the two numbers above are quoted at
H = np.eye(4, 8)


def to_xyah(box):
    x1, y1, x2, y2 = box[:4]
    h = max(y2 - y1, 1.0)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / h, h])


def to_box(x):
    cx, cy, a, h = x[:4]
    h = max(h, 1.0)
    w = max(a * h, 1.0)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Kalman:
    def __init__(self, box):
        z = to_xyah(box)
        h = z[3]
        self.x = np.r_[z, np.zeros(4)]
        std = [2 * POS * h, 2 * POS * h, 0.01, 2 * POS * h,
               10 * VEL * h * REF_FPS, 10 * VEL * h * REF_FPS, 0.001,
               10 * VEL * h * REF_FPS]
        self.P = np.diag(np.square(std))

    def predict(self, dt):
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        h = max(self.x[3], 1.0)
        std = [POS * h, POS * h, 0.01, POS * h,
               VEL * h * REF_FPS, VEL * h * REF_FPS, 0.001, VEL * h * REF_FPS]
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag(np.square(std)) * dt * REF_FPS

    def update(self, box):
        h = max(self.x[3], 1.0)
        R = np.diag(np.square([POS * h, POS * h, 0.1, POS * h]))
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ (to_xyah(box) - H @ self.x)
        self.P = self.P - K @ S @ K.T

    def warp(self, A):
        """Move the state by the 2x3 camera-motion transform A."""
        R, t = A[:, :2], A[:, 2]
        s = np.sqrt(abs(np.linalg.det(R)))      # zoom factor
        M = np.eye(8)
        M[0:2, 0:2] = M[4:6, 4:6] = R
        M[3, 3] = M[7, 7] = s
        self.x = M @ self.x
        self.x[:2] += t
        self.P = M @ self.P @ M.T

    @property
    def box(self):
        return to_box(self.x)
