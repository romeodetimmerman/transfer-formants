"""
cache of frozen hubert hidden states

for each utterance all hidden states (the conv/embedding output plus every transformer layer) are stored as one float16 tensor of shape (n_layers, T, 768) in <features.dir>/<model>/<utt key>.pt 
"""

from pathlib import Path

import torch
from tqdm import tqdm

from .data.alignment import hubert_num_frames
from .data.audio import SAMPLE_RATE, load_audio
from .data.corpus import utterance_files


def resolve_device(name):
    """
    "auto" picks cuda, then mps, then cpu
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cache_path(features_dir, model_name, utt_id):
    return Path(features_dir) / model_name.split("/")[-1] / f"{utt_id.replace('/', '_')}.pt"


def load_features(features_dir, model_name, utt_id):
    """
    cached hidden states of one utterance: float16 tensor (n_layers, T, 768)
    """
    return torch.load(cache_path(features_dir, model_name, utt_id), weights_only=True)


class HubertExtractor:
    """
    frozen hubert that returns all hidden states for one waveform
    """

    def __init__(self, model_name, device):
        from transformers import AutoFeatureExtractor, HubertModel

        self.device = device
        self.preprocess = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = HubertModel.from_pretrained(model_name).to(device).eval()

    @torch.inference_mode()
    def __call__(self, wav):
        inputs = self.preprocess(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        out = self.model(inputs.input_values.to(self.device), output_hidden_states=True)
        hidden = torch.stack(out.hidden_states, dim=0).squeeze(1)  # (n_layers, T, 768)

        expected = hubert_num_frames(len(wav))
        if hidden.shape[1] != expected:
            raise RuntimeError(f"hubert gave {hidden.shape[1]} frames, expected {expected}")
        return hidden.to(torch.float16).cpu()


def cache_features(utt_ids, vtr_root, timit_root, features_dir, model_name, device):
    """
    extract and save hidden states for every utterance not yet cached
    """
    todo = [u for u in utt_ids if not cache_path(features_dir, model_name, u).exists()]
    print(f"{len(utt_ids) - len(todo)} cached, {len(todo)} to extract ({model_name} on {device})")
    if not todo:
        return

    extractor = HubertExtractor(model_name, device)
    for utt_id in tqdm(todo):
        wav = load_audio(utterance_files(utt_id, vtr_root, timit_root)["wav"])
        path = cache_path(features_dir, model_name, utt_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(extractor(wav), path)
