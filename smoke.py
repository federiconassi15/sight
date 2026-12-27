"""Run all inference workers against a supplied image without a display."""

import argparse
import time

import cv2 as cv

from overlay import render
from sight import KINDS, Worker
from vision import total

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output")
    parser.set_defaults(weights="yoloe-26s-seg-pf.pt", size=640, conf=0.36)
    args = parser.parse_args()
    frame = cv.imread(args.image)
    if frame is None:
        parser.error("Could not read image")
    workers = [Worker(k, args) for k in KINDS]
    for w in workers:
        w.start()
    try:
        for iteration in range(3):
            start = time.monotonic()
            for w in workers:
                w.submit((start, frame))
            while any(w.latest[0] != start for w in workers):
                if (
                    not all(w.is_alive() for w in workers)
                    or time.monotonic() - start > 180
                ):
                    raise RuntimeError("Check model errors or timeouts above")
                time.sleep(0.02)
            data = {w.kind: w.latest[1] for w in workers}
            status = "   ".join(
                f"{w.kind} {len(w.latest[1])} / {w.latest[2]}" for w in workers
            )
            print(status, "fingers", total(data["hands"]), flush=True)
        if args.output and not cv.imwrite(
            args.output, render(frame, data, status, None)
        ):
            raise OSError("Cannot write preview")
    finally:
        for w in workers:
            w.submit((0, None))
        for w in workers:
            w.join()
