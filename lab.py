"""Compact list of tracked objects and recent changes."""

from collections import Counter

from overlay import tag


def inventory(im, scene, now, focus):
    counts = Counter(o.name for o in scene.visible)
    tag(
        im, 10, 102, "Inventory   " + "   ".join(f"{k} x{v}" for k, v in counts.items())
    )
    for i, line in enumerate(list(scene.history)[-4:]):
        tag(im, 10, 130 + i * 24, line)
