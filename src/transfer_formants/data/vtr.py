"""
readers for the vtr annotation files
"""

import struct

import numpy as np

N_FORMANTS = 3  # F1-F3 are tracked, F4 and bandwidths are ignored


def read_fb(path):
    """
    formant track of one utterance: float32 array (n_frames, 3), F1-F3 in hz
    """
    with open(path, "rb") as f:
        n_frames, _period, frame_bytes, _kind = struct.unpack(">iihh", f.read(12))
        raw = f.read()

    n_cols = frame_bytes // 4
    if n_cols != 8 or len(raw) != n_frames * frame_bytes:
        raise ValueError(f"unexpected .fb layout in {path}: {n_frames} frames x {n_cols} cols")

    data = np.frombuffer(raw, dtype=">f4").reshape(n_frames, n_cols)
    return data[:, :N_FORMANTS].astype(np.float32) * 1000.0


def read_phn(path):
    """
    phone segments of one utterance: list of (start_sample, end_sample, label)
    """
    segments = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                segments.append((int(parts[0]), int(parts[1]), parts[2]))
    return segments
