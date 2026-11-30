"""
put vtr annotations on the hubert frame grid

hubert's convolutional frontend turns 16 khz audio into one frame per 320 samples (20 ms), each seeing a 400-sample (25 ms) window, so frame t is centered on sample 320 t + 200

vtr frames are 10 ms (160 samples) apart, their count matches an analysis window of 200 samples (12.5 ms) for every one of the 516 utterances
n_vtr = floor((n_samples - 200) / 160) + 1, so vtr frame k is centered on sample 160 k + 100

hubert frame t sits at vtr index (320 t + 200 - 100) / 160 = 2 t + 0.625, and targets are linearly interpolated there (taking every second vtr frame, i.e. index 2 t, would be 6.25 ms early) 
phone labels are looked up at the same center times
"""

from dataclasses import dataclass

import numpy as np

from .audio import num_samples
from .corpus import utterance_files
from .vtr import read_fb, read_phn

HUBERT_HOP, HUBERT_WIN = 320, 400
VTR_HOP, VTR_WIN = 160, 200

# (kernel, stride) of the hubert / wav2vec2 feature-encoder conv layers
_HUBERT_CONVS = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]


def hubert_num_frames(n_samples):
    """
    number of frames hubert outputs for an input of n_samples
    """
    n = n_samples
    for kernel, stride in _HUBERT_CONVS:
        n = (n - kernel) // stride + 1
    return n


def vtr_num_frames(n_samples):
    """
    number of vtr frames expected for an utterance of n_samples
    """
    return (n_samples - VTR_WIN) // VTR_HOP + 1


@dataclass
class FrameTargets:
    formants: np.ndarray  # (T, 3) float32, F1-F3 in hz at hubert frame centers
    phones: np.ndarray  # (T,) object, phone label at each center ("" if unlabelled)
    centers: np.ndarray  # (T,) int, center of each frame in samples


def align(utt_id, vtr_root, timit_root):
    """
    formant targets and phone labels on the hubert frame grid of one utterance

    raises error if the vtr track length does not match the audio length, which would mean the frame-timing assumptions above do not hold
    """
    files = utterance_files(utt_id, vtr_root, timit_root)
    n_samples = num_samples(files["wav"])
    track = read_fb(files["fb"])

    if len(track) != vtr_num_frames(n_samples):
        raise ValueError(
            f"{utt_id}: {len(track)} vtr frames, expected {vtr_num_frames(n_samples)} "
            f"for {n_samples} samples"
        )

    n_frames = hubert_num_frames(n_samples)
    centers = np.arange(n_frames) * HUBERT_HOP + HUBERT_WIN // 2

    # fractional vtr index of each hubert frame center
    pos = (centers - VTR_WIN / 2) / VTR_HOP
    if pos[-1] > len(track) - 1:
        raise ValueError(f"{utt_id}: hubert frames extend past the vtr track")
    vtr_idx = np.arange(len(track))
    formants = np.stack(
        [np.interp(pos, vtr_idx, track[:, j]) for j in range(track.shape[1])], axis=1
    ).astype(np.float32)

    phones = np.full(n_frames, "", dtype=object)
    for start, end, label in read_phn(files["phn"]):
        phones[(centers >= start) & (centers < end)] = label

    return FrameTargets(formants=formants, phones=phones, centers=centers)
