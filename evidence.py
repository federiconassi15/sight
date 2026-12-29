"""Joins several looks at the scene into one name and one score for each thing.

Every picture gets a fast look. Now and then larger detectors look at one part, or at the
whole picture, with more care. How far each of these can be trusted was fitted on photos
of cluttered rooms, see loop/fit_evidence.py.
"""

import json
from collections import defaultdict
from math import exp, log
from operator import mul
from pathlib import Path

import numpy as np

SURE = 0.35  # Shown and allowed to start a track.
KEEP = 0.18  # Only allowed to continue one.
HINT = 0.25  # A detector this sure of a doubtful name is worth a second opinion.
HERE = Path(__file__).parent
FAST, PART, WHOLE = 0, 1, 2  # Kinds of look, two detectors each.
LEAST = 0.08  # Rows below this say nothing.
FLOOR = 0.02


def families(path=HERE / "alike.txt"):
    """Words that may stand for the same thing, and the everyday class they mean."""
    alike, everyday = defaultdict(set), {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        head, colon, rest = line.partition(":")
        if colon:
            everyday[head] = head
        for word in (rest if colon else line).split(",") + [head] * bool(colon):
            if word := word.strip():
                alike[word].add(number)
                if colon:
                    everyday.setdefault(word, head)
    return dict(alike), everyday


ALIKE, EVERYDAY = families()
WEIGHTS = json.loads((HERE / "evidence.json").read_text())


def same(a, b):
    return a == b or not ALIKE.get(a, set()).isdisjoint(ALIKE.get(b, ()))


def logit(p):
    p = min(max(float(p), FLOOR), 1 - FLOOR)
    return log(p / (1 - p))


def overlaps(a, b):
    """Overlap of every box in a with every box in b."""
    corner = np.maximum(a[:, None, :2], b[None, :, :2])
    end = np.minimum(a[:, None, 2:], b[None, :, 2:])
    both = np.prod(np.clip(end - corner, 0, None), axis=2)
    size = [np.prod(v[:, 2:] - v[:, :2], axis=1) for v in (a, b)]
    return both / np.maximum(1, size[0][:, None] + size[1][None] - both)


def overlap(a, b):
    x, y, r, d = a
    u, v, w, h = b
    both = max(0, min(r, w) - max(x, u)) * max(0, min(d, h) - max(y, v))
    return both / max(1, (r - x) * (d - y) + (w - u) * (h - v) - both)


class Thing:
    """Everything the looks said about one place."""

    def __init__(self, box, word, everyday):
        self.box, self.word, self.everyday = box, word, everyday
        self.best = np.zeros((3, 2))  # Kind of look, open or everyday detector.
        self.votes = defaultdict(float)
        self.rival = 0.0  # Best score of another name for this place.
        self.said = {}  # All words for this place, those of rivals too.


def group(rows):
    """Rows of box, word, score, kind of look, everyday or not. Similar ones join."""
    rows = [r for r in rows if r[2] >= LEAST]
    rows.sort(key=lambda r: -r[2] - 0.1 * r[4])
    if not rows:
        return []
    near = overlaps(*[np.array([r[0] for r in rows], float)] * 2) > 0.5
    things, heads = [], []
    for i, (box, word, score, kind, everyday) in enumerate(rows):
        for thing, head in zip(things, heads):
            if near[i, head] and same(thing.word, word):
                break
        else:
            thing = Thing(box, word, everyday)
            things.append(thing)
            heads.append(i)
        cell = kind, int(everyday)
        thing.best[cell] = max(thing.best[cell], score)
        thing.votes[word] += score
        if everyday and not thing.everyday:
            thing.word, thing.everyday = word, True
    for a, i in zip(things, heads):
        a.said = dict(a.votes)
        for b, j in zip(things, heads):
            if j != i and near[i, j]:
                a.rival = max(a.rival, b.best.max())
                for word, score in b.votes.items():
                    a.said[word] = max(score, a.said.get(word, 0))
    return things


def features(thing, seen):
    x, y, r, b = thing.box
    scores = [thing.best[kind, k] for kind in seen for k in (0, 1)]
    return [
        1,
        *map(logit, scores),
        logit(max(scores[1::2])),
        logit(thing.rival),
        log(max(((r - x) * (b - y)) ** 0.5, 10) / 60),
    ]


def trust(thing, seen):
    """How likely an everyday name is right, given which looks covered the place."""
    weights = WEIGHTS["".join(str(kind) for kind in seen)]
    return 1 / (1 + exp(-sum(map(mul, weights, features(thing, seen)))))


def judge(rows, seen, sure=0.36):
    """Final rows, and what the looks said about each box.

    seen(box) tells which kinds of look covered a place lately. Names scored below SURE
    are for the tracker, and for the second opinion, which can still confirm them.
    """
    found = []
    for thing in group(rows):
        best = float(thing.best.max())
        if thing.word in EVERYDAY:
            # Moved so that the best limit becomes the one the tracker starts at.
            odds = logit(trust(thing, seen(thing.box))) - logit(WEIGHTS["limit"])
            score = 1 / (1 + exp(-odds - logit(SURE)))
        else:
            score = best if best >= sure else 0
        if score < KEEP:
            if best < HINT:
                continue
            score = KEEP
        found.append((score, thing))
    found.sort(key=lambda v: -v[0])
    result = []
    for score, thing in found:
        if all(overlap(thing.box, row[0]) < 0.55 for row in result):
            result.append((thing.box, thing.word, score))
    votes = {thing.box: thing.said for _, thing in found[::-1]}
    return result, votes
