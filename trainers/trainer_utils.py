"""Utilities shared by the audio-conditioned training integrations."""
import math
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

from train_grpo_distill_v1 import cpu_snapshot, rng_state, restore_rng

def get_model_params(model, config=None):
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content):
    if is_main_process():
        print(content)


def get_lr(current_step, total_steps, lr):
    return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))


def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return local_rank


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


def save_training_state(directory, model, tokenizer, optimizer, *, iteration=0, scheduler=None):
    """Save a reloadable ASR checkpoint and optimizer/RNG state."""
    from pathlib import Path
    output = Path(directory)
    if is_main_process():
        core = getattr(model, "module", model)
        core.save_pretrained(output)
        tokenizer.save_pretrained(output)
        state = dict(iteration=iteration, optimizer=cpu_snapshot(optimizer.state_dict()), rng=rng_state(),
                     scheduler=scheduler.state_dict() if scheduler else None)
        torch.save(state, output / "asr_state.tmp")
        (output / "asr_state.tmp").replace(output / "asr_state.pt")


def load_training_state(directory, optimizer, scheduler=None):
    from pathlib import Path
    state = torch.load(Path(directory) / "asr_state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"])
    return state["iteration"]


class ASRRewardModel:
    """Score a transcription against its manifest reference."""
    def __init__(self, metric="wer"):
        self.metric = metric

    def get_score(self, reference, transcript):
        from train_grpo import transcript_reward
        return transcript_reward(reference, transcript, self.metric)
