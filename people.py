"""RTMW face and body cues, optional local SFace enrollment."""

import os
from collections import deque

import cv2 as cv
import numpy as np

from overlay import BODY, CYAN, tag
from pointing import HOME
from vision import angle, distance


def landmarks(p, s):
    if len(p) < 91:
        return None
    f = p[23:91]
    if np.mean(s[23:91]) < 0.36 or distance(f[36], f[45]) < 32:
        return None
    return f


def encode(model, frame, faces):
    result = []
    for ident, f in faces:
        eyes = [f[36:42].mean(0), f[42:48].mean(0)]
        points = np.float32([*eyes, f[30], f[48], f[54]])
        row = np.r_[cv.boundingRect(np.float32(f)), points.ravel(), 1].astype(
            np.float32
        )
        aligned = model.alignCrop(frame, row)
        v = model.feature(aligned).ravel().copy()
        result.append((ident, v / max(1e-8, np.linalg.norm(v))))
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


def expressions(im, f):
    eye = f[45] - f[36]
    size = max(1, np.linalg.norm(eye))
    u = eye / size
    local = (f - f[30]) @ np.array([u, [-u[1], u[0]]]).T / size
    left, right = [
        distance(local[i + 1], local[i + 5])
        / max(0.01, distance(local[i], local[i + 3]))
        for i in [36, 42]
    ]
    cues = []
    if max(left, right) < 0.16:
        cues.append("blink")
    elif min(left, right) < 0.14:
        cues.append("wink")
    elif max(left, right) < 0.24:
        cues.append("squint")
    if size > 72 and min(left, right) > 0.21:
        offsets = []
        for start in [36, 42]:
            poly = np.int32(f[start : start + 6])
            x, y, w, h = cv.boundingRect(poly)
            if x < 0 or y < 0 or x + w > im.shape[1] or y + h > im.shape[0] or w < 12:
                continue
            image = cv.cvtColor(im[y : y + h, x : x + w], cv.COLOR_BGR2GRAY)
            mask = cv.fillConvexPoly(np.zeros_like(image), poly - [x, y], 1)
            dark = np.where((image < np.percentile(image[mask > 0], 25)) & (mask > 0))
            if len(dark[1]) >= 3:
                offsets.append(np.mean(dark[1]) / w)
        if len(offsets) == 2:
            offset = np.mean(offsets)
            cues.append(
                "gaze "
                + (
                    "left?"
                    if offset < 0.38
                    else "right?"
                    if offset > 0.59
                    else "center?"
                )
            )
    curve = (local[51, 1] + local[57, 1] - local[48, 1] - local[54, 1]) / 2
    if abs(curve) > 0.046:
        cues.append(
            ("smile" if curve > 0 else "frown")
            + f" {min(100, round(abs(curve) * 650))}%"
        )
    if distance(local[62], local[66]) > 0.06:
        cues.append("mouth open")
    if (local[36:48, 1].mean() - local[17:27, 1].mean()) > 0.26:
        cues.append("brows up")
    yaw = -local[[36, 45], 0].mean() * 135
    pitch = (-local[[36, 45], 1].mean() - 0.34) * 120
    roll = np.degrees(np.arctan2(*eye[::-1]))
    for a, b in [
        (0, 17),
        (17, 22),
        (22, 27),
        (27, 31),
        (31, 36),
        (36, 42),
        (42, 48),
        (48, 60),
        (60, 68),
    ]:
        cv.polylines(im, [np.int32(f[a:b])], a >= 36, CYAN, 1)
    return " ".join(cues) + f" Y{yaw:+.0f} P{pitch:+.0f} R{roll:+.0f}", yaw, pitch


class Bodies:
    def __init__(self):
        self.old = {}
        self.serial = 0
        self.history = {}

    def draw(self, im, poses, now, mesh, lab, names):
        old = self.old.copy()
        self.old = {}
        faces = []
        for p, s in poses:
            center = (p[5] + p[6]) / 2
            scale = max(40, distance(p[5], p[6]))
            ident = min(old, key=lambda k: distance(center, old[k]), default=None)
            if ident is None or distance(center, old[ident]) > scale:
                self.serial += 1
                ident = self.serial
                self.history[ident] = deque(maxlen=50)
            else:
                del old[ident]
            self.old[ident] = center
            hist = self.history[ident]
            f = landmarks(p, s)
            yaw = pitch = 0
            if f is not None:
                faces.append((ident, f))
                text = names.get(ident, "")
                if mesh:
                    cues, yaw, pitch = expressions(im, f)
                    text += " " + cues
                if text:
                    tag(im, *np.min(f, axis=0) - [0, 32], text)
            if not hist or now > hist[-1][0]:
                hist.append((now, *center, yaw, pitch))
            if not lab:
                continue
            times = np.array(hist)
            times = times[times[:, 0] > now - 0.85]
            speed = distance(times[-1, 1:3], times[0, 1:3]) / max(
                0.03, now - times[0, 0]
            )
            motion = []
            for i, label in [(3, "shake"), (4, "nod")]:
                changes = np.diff(times[:, i])
                if (
                    np.ptp(times[:, i]) > 17
                    and (changes > 1).any()
                    and (changes < -1).any()
                ):
                    motion.append(label)
            joints = []
            for a, b, c in [(5, 7, 9), (6, 8, 10), (7, 5, 11), (8, 6, 12)]:
                joints.append(
                    str(round(angle(p[a], p[b], p[c])))
                    if min(s[[a, b, c]]) > 0.32
                    else "-"
                )
            if min(s[[11, 13, 15]]) > 0.32:
                motion.append(
                    "sitting?"
                    if angle(p[11], p[13], p[15]) < 125
                    else ("walking?" if speed > scale * 0.45 else "standing?")
                )
            for i in [5, 6]:
                if min(s[i], s[i + 4]) > 0.32 and p[i + 4, 1] < p[i, 1]:
                    motion.append("arm up")
            tag(
                im,
                *center,
                f"#{ident} {' '.join(motion)} {speed:.0f}px/s elbow/shoulder {' '.join(joints)}",
            )
            # Small articulated view, inferred depth from projected limb shortening.
            q = np.zeros((17, 3))
            q[:, :2] = (p[:17] - center) / scale
            for a, b in [
                (5, 7),
                (7, 9),
                (6, 8),
                (8, 10),
                (11, 13),
                (13, 15),
                (12, 14),
                (14, 16),
            ]:
                q[b, 2] = q[a, 2] - np.sqrt(
                    max(
                        0,
                        (0.82 if b < 11 else 1.15) ** 2
                        - distance(q[a, :2], q[b, :2]) ** 2,
                    )
                )
            rot = now * 0.65
            pts = np.int32(
                q @ np.array([[np.cos(rot), 0], [0, 1], [np.sin(rot), 0]]) * 31
                + [im.shape[1] - 90, 160]
            )
            for i, j in BODY:
                if j < 17 and min(s[i], s[j]) > 0.32:
                    cv.line(im, tuple(pts[i]), tuple(pts[j]), CYAN, 2)
        for k in old:
            self.history.pop(k, None)
        return faces
