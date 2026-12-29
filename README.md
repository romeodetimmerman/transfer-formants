# transfer-formants

Code for *TransFormant: Formant tracking through transfer learning and self-supervised speech representations* (under review).

We track the first three formants (F1–F3) with lightweight regression heads (MLP or CNN) on top of a frozen or LoRA-finetuned HuBERT Base, trained and evaluated on the Vocal Tract Resonance (VTR) database, and compare against Praat's Burg tracker.

## Data

VTR and TIMIT are not included and must be obtained separately (TIMIT is distributed by the LDC). Place them under `data/VTR` and `data/TIMIT`, or change the paths in `configs/config.yaml`.

## Setup

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/):

    uv sync

## Reproducing the paper

    uv run transfer-formants info                      # check config and data paths
    uv run transfer-formants splits                    # speaker-disjoint train/val/test split
    uv run transfer-formants features                  # cache frozen HuBERT hidden states

    # frozen backbone, three seeds each
    uv run transfer-formants train --head mlp --layer all --seed 0
    uv run transfer-formants train --head cnn --layer all --seed 0
    # LoRA-finetuned backbone
    uv run transfer-formants finetune --head mlp --seed 0
    uv run transfer-formants finetune --head cnn --seed 0

    # evaluation
    uv run transfer-formants evaluate <run> --split test
    uv run transfer-formants summarize mlp-all cnn-all lora-mlp lora-cnn --split test
    uv run transfer-formants vds <runs> --split test   # monophthong/diphthong/semivowel protocol
    uv run transfer-formants praat --split test        # Praat baseline
    uv run transfer-formants probe --split test        # per-layer linear probes

All model and hyperparameter choices were made on the validation split; the test split was used once for the final evaluation.

## Repository structure

- `src/transfer_formants/`: data loading and alignment, models, training, evaluation, Praat baseline, probes
- `configs/config.yaml`: all settings used in the paper
- `splits/`: the train/validation/test speaker lists
- `references/`: published results from prior work used in the comparison tables