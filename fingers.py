"""Read which fingers are open from a small picture of the hand and its joints.

The joint model invents plausible joints for fingers it cannot see. This network also
looks at the picture and reports a low certainty instead. See train_fingers.py.
"""

from pathlib import Path

import cv2 as cv
import numpy as np

from hand3d import inputs

FILE = Path(__file__).with_name("fingers.onnx")
SIDE = 96
COUNT = 131


def view(tensor, joints=None):
    """What the network needs from one 224 px crop, kept until the crop is chosen.

    Joints are the four outputs of the joint model, or None when it was not sure.
    """
    crop = tensor[0]
    if crop.dtype == np.uint8:
        crop = crop[:, :, ::-1]
    else:
        crop = np.clip(crop * 255, 0, 255).astype(np.uint8)
    # The network replaces zeros by an average hand and reads the picture alone.
    joints = np.zeros(COUNT) if joints is None else inputs(*joints)
    return crop, joints.astype(np.float32)


class Fingers:
    def __init__(self, path=FILE):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, seen):
        """Log odds that thumb, index, middle, ring and little finger are open.

        The sixth value is the log odds that the index finger stands out from the
        others, also when they are only half bent.
        """
        crop, joints = seen
        small = cv.resize(crop, (SIDE, SIDE), interpolation=cv.INTER_AREA)
        picture = small.transpose(2, 0, 1)[None].astype(np.float32)
        return self.net.run(None, {"picture": picture, "joints": joints[None]})[0][0]
