"""Palm-first tracking. No body landmarks or labels enter the hand model."""

from time import monotonic

import cv2 as cv
import numpy as np

from extras import PALM, Runner


def palm_span(p):
    """Palm size in pixels that survives a hand pointing toward the camera."""
    return max(
        np.linalg.norm(p[9] - p[0]),
        np.linalg.norm(p[5] - p[17]),
        np.linalg.norm(p[17] - p[0]),
    )


def same_hand(p, q, limit=0.42):
    """Two estimates of one hand share a wrist or have most joints together."""
    span = max(palm_span(p), palm_span(q))
    return (
        np.linalg.norm(p[0] - q[0]) < limit * span
        or np.median(np.linalg.norm(p - q, axis=1)) < 0.5 * span
    )


def anchors():
    grids = []
    for n, count in ((24, 2), (12, 6)):
        xy = np.indices((n, n))[::-1].reshape(2, -1).T
        grids.append(np.repeat((xy + 0.5) * 192 / n, count, axis=0))
    return np.vstack(grids).astype(np.float32)


CENTERS = anchors()


def decode(outputs, scale, pad):
    offsets, logits = sorted(outputs, key=lambda a: -a.shape[-1])
    score = 1 / (1 + np.exp(-np.clip(logits.reshape(-1), -50, 50)))
    ids = np.flatnonzero(score > 0.55)
    if not len(ids):
        return []
    raw = offsets[0, ids]
    origin = CENTERS[ids] - pad
    boxes = raw[:, :4].copy()
    boxes[:, :2] += origin - boxes[:, 2:] * 0.5
    keep = cv.dnn.NMSBoxes(boxes.tolist(), score[ids].tolist(), 0.55, 0.29)
    points = (raw[:, 4:].reshape(-1, 7, 2) + origin[:, None]) / scale
    return [points[i] for i in np.asarray(keep).ravel()[:2]]


class Palms:
    def __init__(self, accelerated):
        self.det = Runner("palm", PALM, accelerated)
        self.last = []
        self.refreshed = -1
        self.stamp = -1
        self.tile = 0
        self.next_tile = 0

    def detect(self, frame):
        h, w = frame.shape[:2]
        ratio = 192 / max(h, w)
        dims = np.maximum(1, np.rint([w * ratio, h * ratio]).astype(int))
        x, y = (192 - dims) // 2
        rgb = np.zeros((192, 192, 3), np.uint8)
        rgb[y : y + dims[1], x : x + dims[0]] = cv.resize(frame, tuple(dims))[
            :, :, ::-1
        ]
        return decode(
            self.det(rgb[None].astype(np.float32) / 255), ratio, np.array([x, y])
        )

    def run(self, frame, world):
        now = monotonic()
        tracked = self.last if now - self.stamp < 0.14 else []
        refresh = not tracked or now - self.refreshed > 0.14
        results = []

        def estimate(points, initial):
            for seed in points:
                xyz = world(frame, seed, initial)
                if xyz is not None and initial and world.confidence < 0.9:
                    # A second crop centered on the new joints settles weak starts.
                    keep = ("refined", "confidence", "label", "extra")
                    first = xyz, [getattr(world, k, None) for k in keep]
                    xyz = world(frame, world.refined)
                    if xyz is None or world.confidence < first[1][1]:
                        xyz = first[0]
                        for k, value in zip(keep, first[1]):
                            setattr(world, k, value)
                # Starting needs more evidence than keeping a hand. Dropping and
                # finding it again makes every joint jump.
                if xyz is None or world.confidence < (0.74 if initial else 0.55):
                    continue
                p = world.refined
                span = palm_span(p)
                if span < 10 or np.max(np.linalg.norm(p - p[0], axis=1)) > 5.5 * span:
                    continue
                if any(same_hand(p, old) for old, *_ in results):
                    continue
                extra = getattr(world, "extra", None)
                results.append(
                    (p, np.full(21, world.confidence), xyz, world.label, extra)
                )
                if len(results) == 2:
                    break

        estimate(tracked, False)
        if (refresh or len(results) < len(tracked)) and len(results) < 2:
            fresh = self.detect(frame)
            self.refreshed = now
            estimate(
                [
                    a
                    for a in fresh
                    if not any(
                        np.linalg.norm(a[0] - p[0]) < 0.52 * palm_span(p)
                        for p, *_ in results
                    )
                ],
                True,
            )
        # A small hand may cover only a few cells of the full-frame detector.
        # Alternate overlapping tiles while looking for an absent second hand.
        if len(results) < 2 and now >= self.next_tile and max(frame.shape[:2]) >= 600:
            h, w = frame.shape[:2]
            side = min(min(h, w), round(max(h, w) * 0.62))
            left = round((w - side) * (self.tile % 3) / 2)
            top = round((h - side) * (self.tile % 3) / 2)
            self.tile += 1
            self.next_tile = now + (0.16 if results else 0.045)
            seeds = self.detect(frame[top : top + side, left : left + side])
            estimate(
                [
                    a + [left, top]
                    for a in seeds
                    if not any(
                        np.linalg.norm(a[0] + [left, top] - p[0]) < 0.52 * palm_span(p)
                        for p, *_ in results
                    )
                ],
                True,
            )
        self.stamp = now
        self.last = [p for p, *_ in results]
        return results


def behind(p, xyz):
    """Compare projected finger depth with the interpolated wrist/knuckle surface."""
    mask = np.zeros(21, bool)
    span = np.linalg.norm(xyz[0] - xyz[9])
    if span < 1e-6:
        return mask
    tips = np.array([3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20])
    for a, b in ((5, 9), (9, 13), (13, 17)):
        u, v = p[a] - p[0], p[b] - p[0]
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 4:
            continue
        rel = p[tips] - p[0]
        i = (rel[:, 0] * v[1] - rel[:, 1] * v[0]) / det
        j = (rel[:, 1] * u[0] - rel[:, 0] * u[1]) / det
        plane = xyz[0, 2] + i * (xyz[a, 2] - xyz[0, 2]) + j * (xyz[b, 2] - xyz[0, 2])
        mask[tips] |= (
            (i >= -0.05)
            & (j >= -0.05)
            & (i + j <= 1.05)
            & (xyz[tips, 2] > plane + 0.055 * span)
        )
    # Also mark distal links blocked by a nearer segment of the same curled finger.
    width = 0.13 * np.linalg.norm(p[9] - p[0])
    for k in (1, 5, 9, 13, 17):
        axis = p[k + 1] - p[k]
        distal = p[k + 2 : k + 4] - p[k]
        t = np.clip(distal @ axis / max(1.0, axis @ axis), 0.0, 1.0)
        depth = xyz[k, 2] + t * (xyz[k + 1, 2] - xyz[k, 2])
        mask[k + 2 : k + 4] |= (
            np.linalg.norm(distal - t[:, None] * axis, axis=1) < width
        ) & (xyz[k + 2 : k + 4, 2] > depth + 0.05 * span)
    return mask
