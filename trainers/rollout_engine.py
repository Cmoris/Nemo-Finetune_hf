"""Local and remote audio-conditioned generation used by Canary GRPO."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from contextlib import nullcontext

import torch
from torch import Tensor
from torch.nn import functional as F

from utils.canary_batch import audio_inputs, decode_rows


def compute_per_token_logps(model, inputs, sequences, prefix_length, temperature=1.0):
    if temperature <= 0 or prefix_length < 1 or sequences.shape[1] <= prefix_length:
        raise ValueError("Invalid generation temperature or prompt length")
    outputs = model(**inputs, decoder_input_ids=sequences[:, :-1], use_cache=False)
    logits = outputs.logits[:, prefix_length - 1:, :].float() / temperature
    return -F.cross_entropy(logits.transpose(1, 2), sequences[:, prefix_length:], reduction="none")


def completion_mask(tokens, eos_token_id, pad_token_id):
    """Count the first EOS and exclude subsequent padding, even for a shared PAD/EOS."""
    eos = tokens.eq(eos_token_id)
    valid = (eos.cumsum(1) - eos.long()).eq(0)
    if eos_token_id != pad_token_id:
        valid &= tokens.ne(pad_token_id)
    return valid


@dataclass
class RolloutResult:
    output_ids: Tensor
    completion_ids: Tensor
    per_token_logps: Tensor
    completions: list[str]
    prompt_lens: Tensor
    completion_mask: Tensor


class RolloutEngine(ABC):
    @abstractmethod
    def rollout(self, batch, num_generations, max_new_tokens, temperature=0.8):
        """Return prompt-major groups of generated transcriptions."""

    @abstractmethod
    def update_policy(self, model):
        """Synchronize the rollout weights with the trainable student."""


class TorchRolloutEngine(RolloutEngine):
    def __init__(self, policy_model, tokenizer, device=None, autocast_ctx=None):
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.device = device or next(policy_model.parameters()).device
        self.autocast_ctx = autocast_ctx or nullcontext()

    def update_policy(self, model):
        if self.policy_model is not model:
            self.policy_model.load_state_dict(model.state_dict(), strict=True)

    @torch.no_grad()
    def rollout(self, batch, num_generations, max_new_tokens, temperature=0.8):
        if temperature <= 0 or num_generations < 1 or max_new_tokens < 1:
            raise ValueError("Invalid sampling parameters")
        model = self.policy_model
        was_training = model.training
        model.eval()
        try:
            audio = {k: v.to(self.device).repeat_interleave(num_generations, dim=0)
                     for k, v in audio_inputs(batch).items()}
            prompts = batch["prompt"].to(self.device).repeat_interleave(num_generations, dim=0)
            length = prompts.shape[1]
            with self.autocast_ctx:
                result = model.generate(**audio, decoder_input_ids=prompts, do_sample=True, temperature=temperature,
                                        top_k=0, top_p=1.0, max_new_tokens=max_new_tokens, synced_gpus=False,
                                        output_scores=True, return_dict_in_generate=True)
            ids = result.sequences
            if not torch.equal(ids[:, :length], prompts):
                raise ValueError("Invalid Canary prompt in sampled sequence")
            tokens = ids[:, length:]
            mask = completion_mask(tokens, self.tokenizer.eos_id, self.tokenizer.pad_id)
            logps = torch.stack([step.float().log_softmax(-1).gather(1, token[:, None]).squeeze(1)
                                 for step, token in zip(result.scores, tokens.unbind(1), strict=True)], dim=1)
            texts = decode_rows(self.tokenizer, tokens.masked_fill(~mask, self.tokenizer.pad_id), prompts)
            return RolloutResult(ids, tokens, logps.masked_fill(~mask, 0), texts,
                                 prompts.new_full((len(texts),), length), mask)
        finally:
            model.train(was_training)


class RemoteRolloutEngine(RolloutEngine):
    """Canary-specific JSON API. The worker reads merged model weights from shared storage."""
    def __init__(self, base_url, tokenizer, shared_ckpt_path, timeout=120):
        import requests
        self.session = requests.Session()
        self.url = base_url.rstrip("/")
        self.tokenizer = tokenizer
        self.path = Path(shared_ckpt_path).resolve()
        self.timeout = timeout

    def request(self, route, payload=None):
        response = self.session.request("GET" if payload is None else "POST", self.url + "/" + route,
                                        json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def health(self):
        return self.request("health")["ok"]

    def flush_cache(self):
        return self.request("flush_cache", {})["ok"]

    def update_policy(self, model):
        import copy
        from uuid import uuid4

        target = self.path / uuid4().hex
        if hasattr(model, "merge_and_unload"):
            model = copy.deepcopy(model).merge_and_unload()
        model.save_pretrained(target)
        self.tokenizer.save_pretrained(target)
        result = self.request("update_policy", {"checkpoint": target.name})
        if not result["ok"]:
            raise RuntimeError("Remote worker failed to load student checkpoint")

    def rollout(self, batch, num_generations, max_new_tokens, temperature=0.8):
        payload = {key: batch[key].tolist() for key in ("input_features", "attention_mask", "prompt")}
        payload.update(num_generations=num_generations, max_new_tokens=max_new_tokens, temperature=temperature)
        result = self.request("rollout", payload)
        device = batch["prompt"].device
        output = torch.tensor(result["output_ids"], device=device, dtype=torch.long)
        prompt = batch["prompt"].repeat_interleave(num_generations, dim=0)
        width = prompt.size(1)
        if not torch.equal(output[:, :width], prompt):
            raise ValueError("Remote rollout changed the Canary prefix or group order")
        tokens = output[:, width:]
        mask = completion_mask(tokens, self.tokenizer.eos_id, self.tokenizer.pad_id)
        scores = torch.tensor(result["per_token_logps"], device=device)
        if scores.shape != tokens.shape:
            raise ValueError("Remote log-probability shape differs from generated tokens")
        return RolloutResult(output, tokens, scores, decode_rows(self.tokenizer, tokens, prompt),
                             prompt.new_full((output.size(0),), width), mask)


def create_rollout_engine(backend, model, tokenizer, **options):
    if backend == "torch":
        return TorchRolloutEngine(model, tokenizer, **options)
    if backend == "remote":
        return RemoteRolloutEngine(tokenizer=tokenizer, **options)
    raise ValueError(f"Unknown Canary rollout backend: {backend}")
