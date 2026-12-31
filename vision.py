"""Model adapters and camera-independent finger geometry."""

from time import monotonic

import numpy as np

import acceleration as gpu
import digits
import sharp
from palms import attach, behind, palm_span
from tracking import Objects, SteadyBody, TrackedPose

SURE_FINGER = 0.2  # Distance from 0.5 at which the trained finger score decides.


def distance(a, b):
    return float(np.linalg.norm(a - b))


def angle(a, b, c):
    u, v = a - b, c - b
    cosine = np.dot(u, v) / max(1e-8, np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def fingers(p):
    # Use palm-relative distances so turning the wrist doesn't flip the count.
    palm = distance(p[0], p[9])
    if palm < 5:
        return None
    thumb = (
        angle(p[2], p[3], p[4]) > 137
        and distance(p[4], p[17]) > 1.12 * palm
        and distance(p[4], p[9]) > 0.72 * palm
    )
    bits = [bool(thumb)]
    for i in (5, 9, 13, 17):
        bits.append(
            bool(
                angle(p[i], p[i + 1], p[i + 3]) > 140
                and distance(p[0], p[i + 3]) > distance(p[0], p[i + 1]) + 0.11 * palm
            )
        )
    return tuple(bits)


def gesture(bits):
    if bits and bits[1:] == (True, False, False, False):
        return "Pointing"
    if bits and bits[1:] == (False, True, False, False):
        return "Middle finger"
    return {
        (False, True, True, False, False): "V",
        (True,) * 5: "Open",
        (False,) * 5: "Fist",
        (True, False, False, False, False): "Thumb",
    }.get(bits, "")


def fused(bits, q, label):
    """Only override ambiguous 2D joints with decisive 3D or gesture evidence."""
    if q is None or bits is None:
        return bits
    angles = [angle(q[i], q[i + 1], q[i + 3]) for i in [1, 5, 9, 13, 17]]
    palm = distance(q[0], q[9])
    if palm < 1e-5:
        return bits
    out = list(bits)
    for j, i in enumerate((5, 9, 13, 17), 1):
        reach = distance(q[i], q[i + 3]) / max(
            1e-6, sum(distance(q[k], q[k + 1]) for k in range(i, i + 3))
        )
        if angles[j] > 143 and reach > 0.91:
            out[j] = True
        elif angles[j] < 98 or reach < 0.59:
            out[j] = False
    spread = distance(q[4], q[5]) / palm
    # How far the thumb tip lies outside the index knuckle, in palm widths. A thumb
    # folded over the palm is on the other side even when the joints look straight.
    across = q[5] - q[17]
    outside = np.dot(q[4] - q[5], across) / max(1e-9, np.dot(across, across))
    if angles[0] < 113 or spread < 0.36:
        out[0] = False
    elif angles[0] > 151 and spread > 0.64:
        out[0] = True
    # An open thumb can lie beside the index finger rather than splay out.
    if (
        all(out[1:])
        and (
            spread > 0.38
            or spread > 0.30
            and angles[0] > 151
            and distance(q[4], q[17]) > 1.10 * palm
        )
        and distance(q[0], q[4]) > 1.16 * palm
        and angles[0] > 125
    ):
        out[0] = True
    kind, score = label
    if score >= 0.67:
        if kind == 1 and not any(out[1:]):
            out[0] = False
        if kind == 2 and all(out[1:]) and spread > 0.44:
            out[0] = True
        if kind in (4, 5) and not any(out[1:]):
            out[0] = True
        if kind == 3 and angles[1] > 126 and max(angles[2:]) < 123:
            out[1:] = [True, False, False, False]
        if kind == 6 and min(angles[1:3]) > 120 and max(angles[3:]) < 120:
            out[1:] = [True, True, False, False]
    if angles[0] > 135:
        if outside > (0.12 if sum(out[1:]) >= 3 else 0.35):
            out[0] = True
        elif outside < -0.25:
            out[0] = False
    return tuple(out)


def name_sign(bits, lone):
    """A lone raised finger must not contradict fingers that were counted open."""
    if bits is not None and (
        lone == "Pointing"
        and any(bits[2:])
        or lone == "Middle finger"
        and (bits[1] or any(bits[3:]))
    ):
        lone = ""
    return lone or gesture(bits)


def single_digit(p, s, xyz=None):
    """Classify a lone raised index or middle even if the thumb is hidden."""
    q = xyz if xyz is not None and np.isfinite(xyz).all() else p
    palm = distance(q[9], q[0])
    if palm < 1e-5 or s[0] < 0.28:
        return ""
    state = []
    for base in (5, 9, 13, 17):
        if min(s[base : base + 4]) < 0.28 and xyz is None:
            state.append(None)
            continue
        chain = q[base : base + 4]
        length = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
        if length < 0.28 * palm:
            state.append(None)
            continue
        straight = distance(chain[0], chain[-1]) / length
        state.append(
            straight > 0.9
            and angle(chain[0], chain[1], chain[-1]) > 142
            and distance(q[0], chain[-1]) > distance(q[0], chain[1]) + 0.08 * palm
        )
    for i, name in enumerate(("Pointing", "Middle finger")):
        if (
            state[i]
            and state[1 - i] is not None
            and sum(bool(v) for v in state) == 1
            and state.count(None) <= 1
        ):
            return name
    return ""


class HandFrames(list):
    def __init__(self):
        super().__init__()
        self.world = {}
        self.rays = {}
        self.ids = []
        self.confidence = []
        self.counts = []
        self.hidden = []
        self.behind = []
        self.signs = []


def distinct(poses):
    kept = []
    for p, s in sorted(poses, key=lambda v: -np.mean(v[1])):
        if not np.isfinite(p).all() or not np.isfinite(s).all():
            continue
        span = max(8, distance(p[9], p[0]))
        if any(
            distance(p[0], q[0]) < 0.28 * span
            and np.median(np.linalg.norm(p - q, axis=1)) < 0.24 * span
            for q, _ in kept
        ):
            continue
        kept.append((p, s))
    return kept


class Backoff:
    """Retry a failed optional model after 2 s, doubling to at most a minute."""

    def __init__(self):
        self.until = 0
        self.delay = 2

    @property
    def active(self):
        return monotonic() < self.until

    def fail(self, name, exc):
        print(f"{name} failed, retrying in {self.delay} s:", exc, flush=True)
        self.until = monotonic() + self.delay
        self.delay = min(60, self.delay * 2)


class HandPipeline:
    def __init__(self, predict, accelerated):
        self.predict = predict
        self.tracker = Hands()
        self.accelerated = accelerated
        self.model = None
        self.palms = None
        self.pause = Backoff()
        self.palm_pause = Backoff()
        self.read_pause = Backoff()
        self.retry = 0
        self.pair = -10.0
        self.recovered = False
        self.args = None

    def arms(self):
        """Forearms the body worker saw recently, to know where hands must be."""
        stamp, arms = getattr(self.args, "arms", (0, []))
        age = monotonic() - stamp
        if age > 0.25:
            # The hand has moved on, the arm is still about there.
            arms = [arm[:7] for arm in arms]
        return arms if age < 0.5 else []

    def on_face(self, p):
        """A hand on a face with no wrist of the body anywhere near it."""
        from palms import attach

        stamp, faces = getattr(self.args, "heads", (0, []))
        if monotonic() - stamp > 0.5:
            return False
        middle = p[[0, 5, 9, 13, 17]].mean(0)
        return any(distance(middle, c) < r for c, r in faces) and not attach(
            p, self.arms()
        )

    def __call__(self, frame):
        from extras import PALM, ROOT, World
        from palms import Palms, same_hand

        full, share = sharp.detail(self.args, frame)
        fresh = []
        if (
            not self.palm_pause.active
            and not self.pause.active
            and (ROOT / PALM).is_file()
        ):
            try:
                if self.model is None:
                    self.model = World(self.accelerated)
                if self.palms is None:
                    self.palms = Palms(self.accelerated)
                    second = getattr(self.predict, "model", None)
                    self.palms.pose = getattr(second, "pose_model", None)
                # Only for finding hands. The finger models learned from softer pictures
                # and read a few less pointing hands in sharper ones.
                self.palms.full = full if share > 1 else None
                fresh = [
                    hand
                    for hand in self.palms.run(frame, self.model, self.arms())
                    if not self.on_face(hand[0])
                ]
            except Exception as exc:  # noqa: BLE001 - keep the independent RTM fallback
                self.palm_pause.fail("Palm model", exc)
        poses = []
        # The slower RTM search recovers hands the palm model misses. Follow a hand it
        # already found, search often just after losing one and rarely otherwise.
        now = monotonic()
        if len(fresh) == 2:
            self.pair = now
        if len(fresh) < 2 and (now >= self.retry or self.recovered and not fresh):
            self.retry = now + (0.26 if not fresh or now - self.pair < 1 else 1.2)
            poses = distinct(self.predict(frame))
            poses = [
                (p, s)
                for p, s in poses
                if not any(same_hand(p, a, 0.65) for a, *_ in fresh)
                and not self.on_face(p)
            ][: 2 - len(fresh)]
        else:
            self.predict.gray = None
            self.predict.poses = []
        self.recovered = bool(poses)
        if len(fresh) + len(poses) == 2:
            self.pair = now
        refinements = []
        measured = [s for _, s in poses]
        for index, (p, s) in enumerate(poses):
            xyz = None
            label = (0, 0.0)
            extra = None
            if not self.pause.active and np.mean(s) > 0.32:
                try:
                    if self.model is None:
                        self.model = World(self.accelerated)
                    xyz = self.model(frame, p)
                    label = self.model.label
                    extra = (
                        getattr(self.model, "extra", None)
                        if xyz is not None
                        else self.model.picture(frame, p)
                    )
                    if xyz is not None and self.model.confidence > 0.85:
                        poses[index] = digits.reconcile(
                            p, s, self.model.refined, self.model.confidence
                        )
                except Exception as exc:  # noqa: BLE001 - keep basic tracking if optional model fails
                    self.pause.fail("3D hand model", exc)
            refinements.append((xyz, label, extra))
        if self.palms is not None:
            self.palms.last.extend(p for p, s in poses if min(s[0], s[9]) > 0.35)
        for p, s, q, label, *extra in fresh:
            poses.append((p, s))
            measured.append(s)
            refinements.append((q, label, *extra))
        return self.tracker.update(
            poses, [self.read(r) for r in refinements], measured, self.arms()
        )

    def read(self, refinement):
        """Replace the kept crop with finger evidence, once per hand and frame."""
        xyz, label, *rest = refinement
        extra = rest[0] if rest else None
        if extra is None or len(extra) < 3:
            return refinement
        ray, straight, seen = extra
        odds = None
        if seen is not None and not self.read_pause.active:
            try:
                odds = self.model.fingers(seen)
            except Exception as exc:  # noqa: BLE001 - the joints can be counted too
                self.read_pause.fail("Finger reader", exc)
        return xyz, label, (ray, straight, odds)


class Hands:
    def __init__(self):
        self.tracks = []
        self.serial = 0
        self.profile = None
        self.check = 0
        self.profile_stamp = None

    def update(self, poses, refinements=None, measured=None, arms=()):
        now = monotonic()
        if now >= self.check:
            self.check = now + 1
            try:
                stamp = digits.PROFILE.stat().st_mtime_ns
                if stamp != self.profile_stamp:
                    v = np.load(digits.PROFILE)
                    if (
                        v.shape == (5, 5)
                        and np.isfinite(v).all()
                        and (v[:, :4] > 0).all()
                        and v[0, 4] > 0
                    ):
                        self.profile = v
                        self.profile_stamp = stamp
            except (ValueError, OSError):
                self.profile = None
                self.profile_stamp = None
        result = HandFrames()
        matches = digits.associate(poses, self.tracks, now)
        self.tracks = [track for track in self.tracks if now - track.stamp < 0.32]
        for i, (p, s) in enumerate(poses):
            if np.mean(s) < 0.32:
                continue
            track = matches.get(i)
            if track is None:
                self.serial += 1
                track = digits.Track(self.serial, p.copy(), now)
                self.tracks.append(track)
            p, s, hidden = track.update(
                p, s, now, measured[i] if measured is not None else None
            )
            visible = (s > 0.28) & ~hidden
            straight = None
            p = track.smooth(p, visible, now)
            result.hidden.append(hidden)
            result.behind.append(np.zeros(21, bool))
            history = track.history
            bits = fingers(p) if s.min() > 0.28 else None
            confidence = np.clip(s[1:].reshape(5, 4).mean(1), 0, 1)
            occluded = hidden[1:].reshape(5, 4).any(1)
            confidence[occluded] *= 0.4
            supported = np.zeros(5, bool)
            count = None
            odds = lead = None
            if refinements:
                xyz, label, *extra = refinements[i]
                extra = (extra[0] if extra else None) or (None, None)
                ray, straight = extra[:2]
                odds = extra[2] if len(extra) > 2 else None
                lead = track.leads(odds, now)
                odds = None if odds is None else odds[:5]
                if xyz is not None and np.isfinite(xyz).all():
                    xyz = track.smooth(xyz, visible, now)
                    result.behind[-1] = behind(p, xyz)
                    # Image angles are meaningless on a foreshortened palm.
                    if distance(p[0], p[9]) < 0.72 * palm_span(p) and bits is not None:
                        bits = fingers(xyz * 1000)
                    prob, valid = digits.scores(xyz, self.profile)
                    supported = valid & (abs(prob - 0.5) > 0.40)
                    if measured is None:
                        supported[:] = False
                    else:
                        supported &= ~(
                            (measured[i][1:] <= 0.28) & (s[1:] < 0.34)
                        ).reshape(5, 4).any(1)
                        # Avoid persisting a guessed state forever after a lost digit.
                        lost = (now - track.last_valid[1:]).reshape(5, 4).max(1) > 0.105
                        if np.any(lost & occluded & ~supported):
                            bits = None
                    if valid[1] and np.linalg.norm(xyz[8] - xyz[5]) > 1e-5:
                        result.world[len(result)] = xyz
                        if ray is not None:
                            result.rays[len(result)] = track.steady_ray(ray, now)
                    count = int((prob > 0.5).sum()) if valid.all() else None
                    confidence *= np.where(valid, 0.55 + 0.45 * abs(2 * prob - 1), 0.2)
                    if bits is not None:
                        vote = list(fused(bits, xyz, label))
                        for j in range(5):
                            if occluded[j] and supported[j] and j != 0:
                                vote[j] = bool(prob[j] > 0.5)
                            elif not valid[j]:
                                vote[j] = bits[j]
                            elif (
                                j != 0
                                and confidence[j] > 0.4
                                and vote[j] != bits[j]
                                and abs(prob[j] - 0.5) > 0.48
                            ):
                                vote[j] = bool(prob[j] > 0.5)
                        for j in range(1, 5):
                            if (
                                result.behind[-1][4 * j + 4]
                                and valid[j]
                                and prob[j] < 0.2
                            ):
                                vote[j] = False
                        if straight is not None:
                            for j in range(4):
                                if abs(straight[j] - 0.5) > SURE_FINGER:
                                    vote[j + 1] = bool(straight[j] > 0.5)
                        bits = tuple(vote)
            if bits is not None and history and history[-1] is not None:
                bits = tuple(
                    history[-1][j] if confidence[j] < 0.24 and not supported[j] else v
                    for j, v in enumerate(bits)
                )
                if sum(a != b for a, b in zip(bits, history[-1])) >= 2:
                    history.clear()
            if (not history or history[-1] is None) and np.any(occluded & ~supported):
                bits = None
            history.append(bits)
            if bits is not None and len(history) == 3 and None not in history:
                bits = tuple(sum(v) >= 2 for v in zip(*history))
            reading = track.read(odds, now)
            if reading is not None:
                bits = reading
                if odds is not None:
                    straight = digits.together(straight, odds[1:])
                sign = gesture(bits)
            else:
                lone = single_digit(p, s, result.world.get(len(result)))
                sign = name_sign(bits, lone)
            stretched = reaching(p, s, arms)
            ahead = digits.ahead(p, s)
            leading = ahead > digits.STANDS_OUT
            if lead is not None and lead < digits.OPEN:
                stretched = leading = False
            elif lead is not None and lead > digits.LEADS:
                # A finger that looks short may point into the picture. One that is
                # seen in full length has to stand out at least a little.
                leading = leading or ahead == 0 or ahead > 0.1
            arm = attach(p, arms)
            # A hand on the hip or with a hidden index finger cannot point.
            unable = (
                (arm is not None and len(arm) > 5 and arm[5])
                or result.behind[-1][8]
                or (occluded[1] and not supported[1])
            )
            if straight is None and (stretched or leading):
                straight = np.zeros(4)
            if straight is not None and (sign != "Middle finger" or leading):
                if stretched or leading:
                    # Fingers held together behind the index finger still point.
                    straight = np.r_[max(straight[0], 0.8), 0.0, 0.0, 0.0]
                if unable:
                    straight = np.r_[0.0, straight[1:]]
                others = reading is not None and not stretched and track.others
                if track.points(straight, now, others):
                    sign = "Pointing"
                    if (
                        bits is not None
                        and (stretched or reading is not None)
                        and not others
                    ):
                        bits = (bits[0], True, False, False, False)
                elif sign == "Pointing" and straight[0] < 0.5:
                    sign = gesture(bits)
            if unable and sign == "Pointing":
                sign = ""
            result.signs.append(sign)
            result.append((p, s, bits))
            result.ids.append(track.uid)
            result.confidence.append(confidence)
            result.counts.append(count)
        return result


def reaching(p, s, arms):
    """Whether an outstretched arm points with a hand that is seen from its edge."""
    span = palm_span(p)
    finger = p[8] - p[5]
    long = np.linalg.norm(finger)
    if min(s[0], s[5], s[8]) < 0.3 or long < 0.45 * span:
        return False
    # Knuckles in one line and tips together. An open hand toward the camera is not.
    if np.linalg.norm(p[5] - p[17]) > 0.5 * span:
        return False
    if max(np.linalg.norm(p[k] - p[8]) for k in (12, 16, 20)) > 0.75 * span:
        return False
    arm = attach(p, arms)
    if arm is None or arm[3] is None:
        return False
    wrist, elbow, _, shoulder = arm[:4]
    upper, fore = elbow - shoulder, wrist - elbow
    size = np.linalg.norm(fore)
    if size < 1 or fore[1] > 0.75 * size:
        return False  # Hanging down.
    straight = upper @ fore / max(1.0, np.linalg.norm(upper) * size)
    # A raised forearm may point with a bent elbow.
    limit = 0.3 if fore[1] > 0.3 * size else -0.2
    return bool(straight > limit and finger @ fore > 0.75 * long * size)


def at_hip(p, side, trunk):
    """Whether a hand rests on the hip, with the elbow out to the side."""
    wrist, elbow, hip = p[9 + side], p[7 + side], p[11 + side]
    middle = (p[11][0] + p[12][0]) / 2
    out = abs(elbow[0] - middle) - abs(wrist[0] - middle)
    return bool(
        np.linalg.norm(wrist - hip) < 0.35 * trunk
        and np.linalg.norm(wrist - elbow) > 0.3 * trunk
        and out > 0.15 * trunk
    )


SEEN_HAND = 0.6  # Mean score from which hand joints of the body model are used.


def forearms(poses):
    """Wrist, elbow, body size, shoulder, torso length, at rest and eye of every arm.

    Last come the joints and scores of the hand when the body model sees them well.
    """
    found = []
    for p, s in poses:
        seen = [i for i in (1, 2) if s[i] > 0.4] or [i for i in (0,) if s[i] > 0.4]
        eye = p[seen].mean(0).astype(float) if seen else None
        torso = p[5:13][s[5:13] > 0.35]
        size = float(np.linalg.norm(np.ptp(torso, axis=0))) * 0.5 if len(torso) else 0
        trunk = [np.linalg.norm(p[5 + i] - p[11 + i]) for i in (0, 1)]
        clear = min(s[5], s[6], s[11], s[12]) > 0.5
        trunk = float(np.mean(trunk)) if clear else None
        for i in (0, 1):
            if min(s[7 + i], s[9 + i]) > 0.4:
                shoulder = p[5 + i].astype(float) if s[5 + i] > 0.4 else None
                wrist, elbow = p[9 + i].astype(float), p[7 + i].astype(float)
                rests = trunk is not None and at_hip(p, i, trunk)
                hand = None
                if len(p) >= 133:
                    own = slice(91 + 21 * i, 112 + 21 * i)
                    if np.mean(s[own]) > SEEN_HAND:
                        hand = p[own].astype(float), s[own]
                found.append((wrist, elbow, size, shoulder, trunk, rests, eye, hand))
    return found[:4]


def heads(poses):
    """Center and radius of every face, which can look like a hand when blurred."""
    found = []
    for p, s in poses:
        face = p[:5][s[:5] > 0.4]
        if len(face) >= 3:
            shoulders = np.linalg.norm(p[5] - p[6]) if min(s[5], s[6]) > 0.4 else 0
            radius = max(np.ptp(face, axis=0).max() * 0.9, 0.32 * shoulders)
            found.append((face.mean(0), float(radius)))
    return found


def total(hands):
    if not hands or any(bits is None for _, _, bits in hands):
        return None
    return sum(sum(bits) for _, _, bits in hands)


def pose_adapter(model, limit):
    return TrackedPose(model, limit)


def hand_pipeline(predict, accelerated, args):
    pipeline = HandPipeline(predict, accelerated)
    pipeline.args = args
    return pipeline


def load(kind, args):
    accelerated = gpu.use_gpu(args)
    if kind == "objects":
        import naming
        from targets import Dual
    if kind == "objects" and accelerated:
        if args.weights and args.weights != "yoloe-26s-seg-pf.pt":
            raise ValueError("GPU plans require the built-in YOLOE weights")
        if args.size not in (None, 512, 640):
            raise ValueError("GPU sizes are 512 or 640")
        look = Dual(gpu.object_predictor(args), args, True)
        return Objects(look, args, naming.load(True))
    if kind == "objects":
        import torch
        from ultralytics import YOLOE

        from vocabulary import mute

        torch.set_num_threads(2)
        device = "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
        weights = args.weights or "yoloe-26s-seg-pf.pt"
        model = YOLOE(weights)
        if weights == "yoloe-26s-seg-pf.pt":
            mute(model.model)
        print("Objects on", device, flush=True)

        def detect(frame, least=None):
            output = model.predict(
                frame,
                device=device,
                verbose=False,
                conf=args.conf if least is None else least,
                imgsz=640
                if getattr(args, "detail", False)
                else args.size or (384 if device == "cpu" else 512),
                quantize=16 if device != "cpu" else None,
                max_det=40 if least is None else 120,
            )[0]
            return [
                (tuple(map(int, row[:4])), output.names[int(row[-1])], float(row[-2]))
                for row in output.boxes.data.cpu().numpy()
            ]

        return Objects(Dual(detect, args, False), args, naming.load(False))
    if accelerated:
        predict = pose_adapter(gpu.pose_models(kind), 3 if kind == "body" else 2)
        if kind == "body":
            return SteadyBody(predict)
        return hand_pipeline(predict, True, args)
    import onnxruntime as ort

    ort.disable_telemetry_events()
    from rtmlib import Hand, Wholebody

    # Avoid four independent pools each spinning on every Jetson CPU core.
    model = Wholebody(mode="performance") if kind == "body" else Hand()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    for part in (model.det_model, model.pose_model):
        path = getattr(part.session, "_model_path", None)
        if path:
            part.session = ort.InferenceSession(
                path, opts, providers=["CPUExecutionProvider"]
            )
    if kind == "body":
        return SteadyBody(pose_adapter(model, 3))
    predict = pose_adapter(model, 2)
    return hand_pipeline(predict, False, args)
