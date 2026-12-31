"""Speech GRPO/CISPO for Flash with a fixed reference student."""
import argparse
import copy
import unicodedata

import torch
import torch.nn.functional as F
from transformers import Trainer

from utils.canary_batch import student_inputs, audio_inputs, decode_rows
from trainers.rollout_engine import completion_mask, compute_per_token_logps, create_rollout_engine
from train import parse_args as common_args, main as run


def normalize_text(text):
    """Ignore case/punctuation; keep word boundaries for WER."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c for c in text if not unicodedata.category(c).startswith("P")).split())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def transcript_reward(reference, hypothesis, metric="cer"):
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    if metric == "wer":
        reference, hypothesis = reference.split(), hypothesis.split()
    else:
        reference, hypothesis = "".join(reference.split()), "".join(hypothesis.split())
    # Do not cap error rates: excessive insertions should continue to be penalized.
    return -edit_distance(reference, hypothesis) / max(len(reference), 1)


def exact_match_reward(reference, hypothesis):
    if reference == hypothesis:
        return torch.ones_like(reference)
    else:
        return torch.zeros_like(hypothesis)


def grpo_loss(logps, old_logps, ref_logps, rewards, mask, num_generations,
              beta=0.04, epsilon=0.2, loss_type="grpo", epsilon_high=5.0):
    groups = rewards.reshape(-1, num_generations)
    advantages = ((groups - groups.mean(1, keepdim=True)) /
                  (groups.std(1, keepdim=True, unbiased=False) + 1e-4)).reshape(-1)
    ratio = (logps - old_logps).exp()
    if loss_type == "cispo":
        objective = ratio.clamp(max=epsilon_high).detach() * advantages[:, None] * logps
    else:
        objective = torch.minimum(ratio * advantages[:, None],
                                  ratio.clamp(1 - epsilon, 1 + epsilon) * advantages[:, None])
    kl = torch.zeros_like(logps)
    if ref_logps is not None:
        delta = ref_logps - logps
        kl = delta.exp() - delta - 1
    # Token-level mean over the batch: per-sequence means dilute negative
    # advantages of long (hallucinated) samples and favor longer outputs.
    tokens = mask.sum().clamp_min(1)
    loss = (-objective + beta * kl).masked_fill(~mask, 0).sum() / tokens
    return loss, kl.detach().masked_fill(~mask, 0).sum() / tokens


class SpeechGRPOTrainer(Trainer):
    def __init__(self, *args, grpo_args, reference_model=None, **kwargs):
        for option in ("teacher_model", "temperature", "loss_lambda"):
            kwargs.pop(option, None)
        super().__init__(*args, **kwargs)
        if reference_model is not None:
            reference_model.to(self.args.device).eval().requires_grad_(False)
        if self.args.n_gpu > 1:
            raise ValueError("Use torchrun --nproc_per_node=<GPU count> train_grpo.py "
                             "for multi-GPU GRPO, not single-process DataParallel")
        self.grpo_args = grpo_args
        self.reference_model = reference_model
        # Loss is already averaged over sampled tokens, not reference-label tokens.
        self.model_accepts_loss_kwargs = False
        self._grpo_metrics = []

    token_logps = staticmethod(compute_per_token_logps)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training:
            result = model(**student_inputs(inputs), use_cache=False)
            return (result.loss, result) if return_outputs else result.loss
        cfg = self.grpo_args
        policy = self.accelerator.unwrap_model(model)
        tokenizer = self.data_collator.tokenizer
        references = decode_rows(tokenizer, inputs["labels"], inputs["prompt"])
        group = cfg.num_generations
        audio = {k: x.repeat_interleave(group, dim=0) for k, x in audio_inputs(inputs).items()}
        prompts = inputs["prompt"].repeat_interleave(group, dim=0)
        length = prompts.size(1)
        model.eval()
        try:
            if cfg.rollout_backend == "torch":
                engine = create_rollout_engine("torch", policy, tokenizer)
            else:
                if self.args.world_size != 1:
                    raise ValueError("Remote GRPO rollout supports one training process")
                if not hasattr(self, "remote"):
                    self.remote = create_rollout_engine("remote", policy, tokenizer, base_url=cfg.rollout_url,
                                                        shared_ckpt_path=cfg.shared_ckpt_path)
                engine = self.remote
                engine.update_policy(policy)
            rollout = engine.rollout(inputs, group, cfg.max_new_tokens, cfg.temperature)
            seq, mask, hyps = rollout.output_ids, rollout.completion_mask, rollout.completions
            rewards = seq.new_tensor([transcript_reward(references[i // group], text, cfg.reward_metric)
                                      for i, text in enumerate(hyps)], dtype=torch.float32)
            keep = rewards.view(-1, group).std(1, unbiased=False).gt(1e-6)
            valid_ratio = keep.float().mean()
            sample_keep = keep.repeat_interleave(group)
            scale = float(sample_keep.any())
            if not scale:
                sample_keep[:group] = True
            metrics = [rewards.mean(), mask.sum(1).float().mean()]
            audio = {k: v[sample_keep] for k, v in audio.items()}
            seq, mask, rewards = seq[sample_keep], mask[sample_keep], rewards[sample_keep]
            ref_logps = None
            if self.reference_model is not None:
                with torch.no_grad():
                    ref_logps = self.token_logps(self.reference_model, audio, seq, length, cfg.temperature)
            logps = self.token_logps(model, audio, seq, length, cfg.temperature)
            loss, kl = grpo_loss(logps, rollout.per_token_logps[sample_keep], ref_logps, rewards, mask, group, cfg.beta,
                                 cfg.epsilon, cfg.loss_type, cfg.epsilon_high)
            self._grpo_metrics.append(torch.stack([metrics[0], kl * scale, metrics[1], valid_ratio]).detach())
            return loss * scale
        finally:
            model.train()

    def log(self, logs, start_time=None):
        if "loss" in logs and self._grpo_metrics:
            stats = torch.stack(self._grpo_metrics).mean(0)
            stats = self.accelerator.gather(stats[None]).mean(0).tolist()
            logs.update(dict(zip(
                ("reward", "reference_kl", "completion_length", "valid_group_ratio"), stats)))
            self._grpo_metrics.clear()
        super().log(logs, start_time)


    @staticmethod
    def prepare_models(student, teacher, args):
        reference = copy.deepcopy(student).eval().requires_grad_(False) if args.beta else None
        return dict(reference_model=reference, grpo_args=args)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout_backend", choices=["torch", "remote"], default="torch")
    parser.add_argument("--rollout_url", default="http://127.0.0.1:8998")
    parser.add_argument("--shared_ckpt_path", default="output/rollout")
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--epsilon_high", type=float, default=5.0)
    parser.add_argument("--loss_type", choices=["grpo", "cispo"], default="grpo")
    parser.add_argument("--reward_metric", choices=["cer", "wer"], default="cer")
    args = common_args(argv, parser=parser)
    if args.num_generations < 2 or args.max_new_tokens < 1 or args.temperature <= 0:
        parser.error("Require at least two generations, positive max_new_tokens and temperature")
    if not 0 < args.epsilon < 1 or args.beta < 0 or args.epsilon_high <= 0:
        parser.error("Invalid clipping or reference penalty")
    return args


def main(argv=None):
    run(args=parse_args(argv), trainer_class=SpeechGRPOTrainer)


if __name__ == "__main__":
    main()
