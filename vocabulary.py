"""Words of the open detector that name things one can point at.

The detector knows 4585 tags, among them verbs, moods, places and jobs. Removing those
inside the network lets the best real thing win instead of hiding the box afterwards.
"""

import hashlib
from pathlib import Path

THINGS = frozenset(
    Path(__file__).with_name("things.txt").read_text(encoding="utf-8").split("\n")
) - {""}
# Networks are built for one word list, so a changed list gets a new file.
LIST = hashlib.sha256("\n".join(sorted(THINGS)).encode()).hexdigest()[:8]
CAREFUL = f"careful-names-{LIST}.onnx"
# Plain words for rare tags.
PLAIN = {
    "caldron": "cauldron",
    "cassette deck": "cassette player",
    "church bench": "bench",
    "crock pot": "slow cooker",
    "dinning table": "dining table",
    "droplight": "pendant light",
    "footstall": "footstool",
    "garbanzo": "chickpea",
    "hassock": "footstool",
    "hautboy": "oboe",
    "holothurian": "sea cucumber",
    "monocycle": "unicycle",
    "mollymawk": "albatross",
    "plaster bandage": "bandage",
    "plectrum": "guitar pick",
    "plug hat": "top hat",
    "table tennis table": "ping-pong table",
    "underdrawers": "underwear",
}


def mute(network):
    """Silence every other word in the class layers of a prompt-free YOLOE."""
    import torch

    head = network.model[-1]
    names = [network.names[i] for i in range(len(network.names))]
    other = torch.tensor([name not in THINGS for name in names])
    with torch.no_grad():
        for branch in (*head.lrpc, *head.one2one_lrpc):
            layer = branch.vocab
            layer.weight[other] = 0
            layer.bias[other] = -40.0
