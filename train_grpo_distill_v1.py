"""Common state, sampling and corpus scoring for Canary GRPO experiments."""
import random

import numpy as np
import torch
from jiwer import process_words

from utils.canary_batch import audio_inputs, decode_rows


def cpu_snapshot(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_snapshot(v) for v in value)
    return value


def rng_state():
    name, keys, offset, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), offset, gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def corpus_wer(references, hypotheses):
    if not references or len(references) != len(hypotheses):
        raise ValueError("Expected one prediction per non-empty reference batch")
    from train_grpo import normalize_text
    return process_words(list(map(normalize_text, references)), list(map(normalize_text, hypotheses))).wer


@torch.no_grad()
def transcripts(model, batch, tokenizer, max_new_tokens, **kwargs):
    device = next(model.parameters()).device
    prompt = batch["prompt"].to(device)
    audio = {key: value.to(device) for key, value in audio_inputs(batch).items()}
    generated = model.generate(**audio, decoder_input_ids=prompt, max_new_tokens=max_new_tokens,
                               synced_gpus=False, **kwargs)
    return (decode_rows(tokenizer, batch["labels"], prompt),
            decode_rows(tokenizer, generated[:, prompt.size(1):], prompt))


if __name__ == "__main__":
    from train_grpo_distill import main
    main()
