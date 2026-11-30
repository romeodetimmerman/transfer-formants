"""
saving and loading per-utterance predictions ({utt_id: array (T, 3)})
"""

import numpy as np


def save_predictions(predictions, path):
    utt_ids = list(predictions)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        utt_ids=np.array(utt_ids),
        lengths=np.array([len(predictions[u]) for u in utt_ids]),
        formants=np.concatenate([predictions[u] for u in utt_ids]).astype(np.float32),
    )


def load_predictions(path):
    data = np.load(path)
    chunks = np.split(data["formants"], np.cumsum(data["lengths"])[:-1])
    return dict(zip(data["utt_ids"].tolist(), chunks, strict=True))
