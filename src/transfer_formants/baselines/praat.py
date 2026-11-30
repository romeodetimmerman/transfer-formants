"""
praat (burg lpc) formant tracking baseline
formants are tracked with praat's burg method using praat's recommended formant ceiling per speaker sex (5000 hz male, 5500 hz female)
"""

import numpy as np
import parselmouth
from tqdm import tqdm

from ..data.alignment import align
from ..data.audio import SAMPLE_RATE, load_audio
from ..data.corpus import sex, utterance_files


def praat_track(wav, centers, ceiling, max_formants, window, pre_emphasis):
    """
    F1-F3 at the given center samples: array (T, 3) in hz, nan where praat has no value
    """
    sound = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=SAMPLE_RATE)
    formant = sound.to_formant_burg(
        time_step=None,  # praat default: a quarter of the window
        max_number_of_formants=max_formants,
        maximum_formant=ceiling,
        window_length=window,
        pre_emphasis_from=pre_emphasis,
    )
    times = centers / SAMPLE_RATE
    return np.array(
        [[formant.get_value_at_time(n, t) for n in (1, 2, 3)] for t in times],
        dtype=np.float64,
    )


def run_praat(utt_ids, config):
    """
    {utt_id: (T, 3)} praat predictions on the hubert frame grid
    """
    pc = config.praat
    predictions = {}
    for utt_id in tqdm(utt_ids, desc="praat"):
        frames = align(utt_id, config.data.vtr_root, config.data.timit_root)
        files = utterance_files(utt_id, config.data.vtr_root, config.data.timit_root)
        ceiling = pc.ceiling_female if sex(utt_id) == "f" else pc.ceiling_male
        predictions[utt_id] = praat_track(
            load_audio(files["wav"]), frames.centers, ceiling,
            pc.max_formants, pc.window, pc.pre_emphasis,
        )  # fmt: skip
    return predictions
