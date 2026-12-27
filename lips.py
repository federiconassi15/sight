"""Optional visual-only English clip decoder. No camera or audio access here."""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path.home() / ".cache" / "sight" / "avsr"
REV = "182b62837773ab01052d4ac21ef1d2203ea7d267"
SOURCE = ROOT / ("auto_avsr-" + REV)
WEIGHTS = ROOT / "vsr_trlrs3_base.pth"


def download(name, url, digest):
    dest = ROOT / name
    if not dest.exists():
        part = dest.with_suffix(".part")
        print("Downloading", name, flush=True)
        urllib.request.urlretrieve(url, part)
    else:
        part = dest
    sha = hashlib.sha256()
    with part.open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise SystemExit(
            f"Unexpected checksum for {part}. Verify the upstream release."
        )
    if part != dest:
        part.replace(dest)
    return dest


def setup():
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = download(
        "avsr.zip",
        f"https://codeload.github.com/mpc001/auto_avsr/zip/{REV}",
        "e31327617d7ada139c33b999b7624561b20ca7aa99e811f79638f9854cfd3129",
    )
    with zipfile.ZipFile(archive) as z:
        z.extractall(
            ROOT,
            [
                p
                for p in z.namelist()
                if p.startswith((SOURCE.name + "/espnet/", SOURCE.name + "/spm/"))
                or p.endswith("/LICENSE")
            ],
        )
    download(
        WEIGHTS.name,
        "https://drive.usercontent.google.com/download?id=12PNM5szUsk_CuaV1yB9dL_YWvSM1zvAd&export=download&confirm=t",
        "ef7fef5639a25c5837a48dd71ba1b366ca2c10f9215f9e99a913c7ec0fb5a148",
    )
    print("Ready. Press L in Sight.")


def decode(clip):
    import torch

    sys.path.insert(0, str(SOURCE))
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

    torch.set_num_threads(2)
    units = (SOURCE / "spm/unigram/unigram5000_units.txt").read_text().splitlines()
    vocab = ["<blank>"] + [line.split()[0] for line in units] + ["<eos>"]
    weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    model = E2E(len(vocab), "video")
    model.load_state_dict(weights, assign=True)
    model.eval()
    search = BatchBeamSearch(
        beam_size=4,
        vocab_size=len(vocab),
        weights={"decoder": 0.9, "ctc": 0.1},
        scorers=model.scorers(),
        sos=model.odim - 1,
        eos=model.odim - 1,
        token_list=vocab,
        pre_beam_score_key="decoder",
    )
    with torch.inference_mode():
        x = torch.tensor(clip, dtype=torch.float32)[None, :, None]
        x = model.frontend((x / 255 - 0.421) / 0.165)
        enc, _ = model.encoder(model.proj_encoder(x), None)
        best = search(enc[0])[0]
    return (
        "".join(vocab[int(i)] for i in best.yseq[1:] if 0 < int(i) < len(vocab) - 1)
        .replace("▁", " ")
        .strip()
    )


if __name__ == "__main__":
    if "--setup" in sys.argv:
        setup()
    else:
        print(
            "SIGHT_RESULT="
            + decode(
                np.frombuffer(sys.stdin.buffer.read(), np.uint8).reshape(-1, 88, 88)
            )
        )
