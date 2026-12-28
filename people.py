"""OpenCV Zoo YuNet detection and local SFace recognition."""

import os

import cv2 as cv
import numpy as np

import extras
from pointing import HOME


class Faces:
    def __init__(self, accelerated=False):
        self.accelerated = accelerated
        self.model = self.detector = None

    def __call__(self, frame):
        h, w = frame.shape[:2]
        scale = min(1.0, 640 / max(w, h))
        size = (round(w * scale), round(h * scale))
        if self.detector is None:
            self.detector = cv.FaceDetectorYN.create(
                str(extras.ROOT / extras.YUNET), "", size, 0.82, 0.3, 500
            )
        self.detector.setInputSize(size)
        _, rows = self.detector.detect(
            cv.resize(frame, size, interpolation=cv.INTER_AREA)
        )
        if rows is None:
            return []
        if self.model is None:
            self.model = extras.Face(self.accelerated)
        result = []
        for row in rows:
            row = row.copy()
            row[:14:2] *= w / size[0]
            row[1:14:2] *= h / size[1]
            aligned = self.model.alignCrop(frame, row)
            v = self.model.feature(aligned).ravel().copy()
            norm = np.linalg.norm(v)
            if not np.isfinite(norm) or norm < 1e-8:
                return []
            result.append((tuple(map(int, row[:4])), v / norm))
        return result


class Gallery:
    def __init__(self, path=HOME / "faces.npy"):
        self.path = path
        self.vectors = []
        try:
            self.vectors = list(np.load(path, allow_pickle=False))
        except (OSError, ValueError):
            pass

    def enroll(self, v):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.vectors.append(v)
        with os.fdopen(
            os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb"
        ) as file:
            np.save(file, self.vectors)
        return f"Enrolled Person {len(self.vectors)}"

    def match(self, v):
        if self.vectors:
            scores = np.array(self.vectors) @ v
            i = int(scores.argmax())
            if scores[i] > 0.47 and (
                len(scores) == 1 or scores[i] - np.partition(scores, -2)[-2] > 0.055
            ):
                return f"Person {i + 1}"
        return "Unknown"

    def clear(self):
        self.path.unlink(missing_ok=True)
        self.vectors = []
