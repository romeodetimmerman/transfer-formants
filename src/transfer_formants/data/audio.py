"""
audio loading
"""

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def load_audio(path):
    """
    mono float32 waveform at 16 khz
    """
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz audio, got {sr} Hz")
    return np.ascontiguousarray(wav.mean(axis=1))


def num_samples(path):
    """
    length in samples, read from the header without decoding the audio
    """
    return sf.info(str(path)).frames
