"""Rebuilds names.npz after things.txt changed. Needs `pip install "tokenizers<1"`.

python loop/word_vectors.py FOLDER

The folder holds text_model_fp16.onnx and tokenizer.json of
huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX (Apache-2.0).
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from naming import Words
from vocabulary import THINGS

LENGTH, END = 64, 1

folder = Path(sys.argv[1])
tokens = Tokenizer.from_file(str(folder / "tokenizer.json"))
model = ort.InferenceSession(str(folder / "text_model_fp16.onnx"))
words = Words().words
words += sorted(THINGS - set(words))
vectors = []
for word in words:
    ids = [i for i in tokens.encode(f"this is a photo of a {word}.".lower()).ids if i]
    ids = ids if ids[-1] == END else [*ids, END]
    ids = np.array([(ids + [0] * LENGTH)[:LENGTH]], np.int64)
    vector = model.run(["pooler_output"], {"input_ids": ids})[0][0]
    vectors.append(np.round(127 * vector / abs(vector).max()).astype(np.int8))
np.savez_compressed(HERE / "names.npz", words=np.array(words), vectors=vectors)
