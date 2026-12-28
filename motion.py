"""Stationary-camera motion trails, independent of neural inference."""

from collections import deque

import cv2 as cv
import numpy as np

from overlay import CYAN, INK, tag


class Region:
    def __init__(self, uid, center):
        self.uid = uid
        self.path = deque(maxlen=13)
        self.kf = cv.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        self.kf.statePost = np.float32([*center, 0, 0]).reshape(4, 1)
        self.kf.errorCovPost = np.diag([4, 4, 2500, 2500]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 3

    def predict(self, dt):
        m = np.eye(4, dtype=np.float32)
        m[0, 2] = m[1, 3] = dt
        self.kf.transitionMatrix = m
        self.kf.processNoiseCov = np.diag([1, 1, 400, 400]).astype(np.float32)
        return self.kf.predict().ravel()[:2]


class Motion:
    def __init__(self):
        self.last = None
        self.shape = None
        self.tracks = []
        self.serial = 0
        self.kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    def update(self, frame, now):
        h, w = frame.shape[:2]
        if self.last is None or self.shape != (h, w) or now - self.last > 0.5:
            self.bg = cv.createBackgroundSubtractorMOG2(
                history=90, varThreshold=24, detectShadows=True
            )
            self.shape = (h, w)
            self.last = None
            self.tracks = []
            self.start = now
        dt = 0 if self.last is None else now - self.last
        if self.last is not None and dt < 1 / 24:
            return
        self.last = now
        size = (320, max(1, round(320 * h / w)))
        small = cv.resize(frame, size, interpolation=cv.INTER_AREA)
        mask = self.bg.apply(
            cv.GaussianBlur(small, (5, 5), 0),
            learningRate=0.18 if now - self.start < 0.45 else 0.02,
        )
        mask = cv.threshold(mask, 200, 255, cv.THRESH_BINARY)[1]
        if now - self.start < 0.45 or cv.countNonZero(mask) > mask.size * 0.52:
            self.tracks = []
            return
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, self.kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, self.kernel, iterations=2)
        _, _, stats, centers = cv.connectedComponentsWithStats(mask)
        self.tracks = [t for t in self.tracks if now - t.seen < 0.32]
        available = {t: t.predict(dt) for t in self.tracks}
        for i in np.argsort(-stats[1:, 4])[:4] + 1:
            _x, _y, bw, bh, area = stats[i]
            if area < max(45, mask.size * 0.0015):
                break
            c = np.float32(centers[i])
            track = min(
                available, key=lambda t: np.linalg.norm(c - available[t]), default=None
            )
            if track is None or np.linalg.norm(c - available[track]) > max(
                23, min(55, max(bw, bh) * 0.6)
            ):
                if len(self.tracks) >= 8:
                    continue
                self.serial += 1
                track = Region(self.serial, c)
                self.tracks.append(track)
                track.predict(dt)
            else:
                del available[track]
            point = track.kf.correct(c.reshape(2, 1)).ravel()[:2]
            track.path.append(tuple(np.int32(point * [w / size[0], h / size[1]])))
            track.seen = now

    def draw(self, im):
        for t in self.tracks:
            if len(t.path) < 3 or t.seen != self.last:
                continue
            x, y = t.path[-1]
            cv.polylines(im, [np.int32(t.path)], False, INK, 3, cv.LINE_AA)
            cv.polylines(im, [np.int32(t.path)], False, CYAN, 1, cv.LINE_AA)
            cv.circle(im, (x, y), 4, CYAN, -1)
            tag(im, x + 6, max(0, y - 18), f"M{t.uid}", INK, CYAN, 0.4)
