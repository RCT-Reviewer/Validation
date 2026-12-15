"""NumPy inference for the original RobotReviewer CNN ensemble.

Loads the ten original HDF5 models from robotreviewer-master and runs the
Embedding -> Conv1D(k=1,3,5) -> global MaxPool -> Dense -> Sigmoid forward
pass without TensorFlow/Keras. Weight files are used as-is; tokenization
mirrors the original KerasVectorizer (lowercase, word bigrams/words, English
stop words, start token 1, OOV 2, pre-padding/truncation to 400).
"""

import pickle
from pathlib import Path

import h5py
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def _load_weights(path):
    f = h5py.File(path, "r")
    mw = f["model_weights"]
    emb = None
    convs = []
    dense = None

    def walk_all(g):
        nonlocal emb, dense
        for k in g:
            o = g[k]
            if isinstance(o, h5py.Dataset):
                if k == "embeddings:0":
                    emb = o[:].astype(np.float32)
            elif isinstance(o, h5py.Group):
                if "kernel:0" in o:
                    w = o["kernel:0"][:]
                    b = o["bias:0"][:]
                    if w.ndim == 3:
                        convs.append((w.astype(np.float32), b.astype(np.float32)))
                    elif w.ndim == 2:
                        dense = (w.astype(np.float32), b.astype(np.float32))
                else:
                    walk_all(o)

    walk_all(mw)
    convs.sort(key=lambda x: x[0].shape[0])
    f.close()
    if emb is None or dense is None or len(convs) != 3:
        raise ValueError(f"unexpected CNN HDF5 structure: {path}")
    return {"emb": emb, "convs": convs, "dense": dense}


class CNNEnsemble:
    def __init__(self, rct_data_dir, rr_data_dir):
        rct_data_dir = Path(rct_data_dir)
        rr_data_dir = Path(rr_data_dir)
        with open(rct_data_dir / "cnn_vocab_map.pck", "rb") as f:
            self.vocab = pickle.load(f)
        self.models = []
        for i in range(10):
            path = rr_data_dir / "robotreviewer" / "data" / "rct" / f"cnn{i}.h5"
            self.models.append(_load_weights(path))
        self._analyzer = CountVectorizer(
            lowercase=True, token_pattern=r"(?u)\b\w\w+\b",
            stop_words="english").build_analyzer()

    def encode(self, texts, maxlen=400):
        encoded = []
        for text in texts:
            tokens = self._analyzer(text)
            ids = [1] + [self.vocab.get(w, 2) for w in tokens]
            if len(ids) > maxlen:
                ids = ids[-maxlen:]
            if len(ids) < maxlen:
                ids = [0] * (maxlen - len(ids)) + ids
            encoded.append(ids)
        return np.asarray(encoded, dtype=np.int32)

    def predict_proba(self, texts, batch_size=128):
        X = self.encode(texts)
        all_probs = []
        for start in range(0, len(X), batch_size):
            xb = X[start:start + batch_size]
            probs = []
            for model in self.models:
                emb = model["emb"][xb]
                bsz, seq_len, _ = emb.shape
                pooled = []
                for kernel, bias in model["convs"]:
                    k = kernel.shape[0]
                    out_len = seq_len - k + 1
                    out = np.zeros((bsz, out_len, kernel.shape[2]),
                                   dtype=np.float32)
                    for j in range(k):
                        out += np.tensordot(emb[:, j:j + out_len, :],
                                            kernel[j], axes=([2], [0]))
                    out += bias
                    out = np.maximum(out, 0.0)
                    pooled.append(out.max(axis=1))
                feat = np.concatenate(pooled, axis=1)
                w, b = model["dense"]
                logit = feat @ w + b
                probs.append((1.0 / (1.0 + np.exp(-logit)))[:, 0])
            all_probs.append(np.vstack(probs))
        return np.hstack(all_probs)
