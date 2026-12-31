"""Group-relative selection among discrete, batch-level CE/KD mixtures."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

import train_grpo_distill_v3 as v3
from train_grpo_distill_v1 import corpus_wer, cpu_snapshot, rng_state, restore_rng
from train_grpo_distill_v2 import QFormerDistillationTrainer
from train_grpo_distill_v3 import evaluate_wer
from utils.canary_batch import student_inputs, to_device


def parse_args(argv=None):
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--ce_weights", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    known, rest = extra.parse_known_args(argv)
    if len(set(known.ce_weights)) != len(known.ce_weights) or not all(0 < w < 1 for w in known.ce_weights):
        extra.error("CE weights must be distinct values strictly between zero and one")
    args = v3.parse_args(rest)
    args.ce_weights = known.ce_weights
    if args.output_dir == "output/grpo_distill_v3":
        args.output_dir = "output/grpo_distill"
    return args


def strategy_grpo_loss(logits, actions, old_logps, rewards, reference_logps,
                       beta=0.04, epsilon=0.2, entropy_coef=0.01):
    logp = logits.log_softmax(-1)
    advantages = (rewards.mean() - rewards) / (rewards.std(unbiased=False) + 1e-4)
    ratio = (logp[actions] - old_logps.detach()).exp()
    gain = torch.minimum(ratio * advantages, ratio.clamp(1 - epsilon, 1 + epsilon) * advantages)
    kl = (logp.exp() * (logp - reference_logps.detach())).sum()
    return -gain.mean() + beta * kl + entropy_coef * (logp.exp() * logp).sum()


@dataclass
class StrategyConfig:
    ce_weights: list
    max_tokens: int = 1024


class Strategy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.logits = nn.Parameter(torch.zeros(len(config.ce_weights)))

    def save_pretrained(self, directory):
        torch.save({"actions": self.config.ce_weights, "logits": self.logits.detach().cpu()},
                   Path(directory) / "strategy.pt")

    @classmethod
    def from_pretrained(cls, directory):
        data = torch.load(Path(directory) / "strategy.pt", weights_only=True, map_location="cpu")
        policy = cls(StrategyConfig(data["actions"]))
        policy.logits.data.copy_(data["logits"])
        return policy


def distill_steps(student, teacher, optimizer, batches, ce_weight, temperature, max_grad_norm):
    if not 0 <= ce_weight <= 1:
        raise ValueError("Invalid CE weight")
    if ce_weight < 1:
        _, targets = v3.collect_policy_contexts(student, teacher, batches, 1024, temperature)
        return v3.token_distill_steps(student, optimizer, batches, targets,
                                     [torch.full_like(b["labels"], 1 - ce_weight, dtype=torch.float32)
                                      for b in batches], temperature, max_grad_norm)
    student.train()
    losses = []
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = student(**to_device(student_inputs(batch), next(student.parameters()).device), use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    optimizer.zero_grad(set_to_none=True)
    return sum(losses) / len(losses)


class StrategyDistillationTrainer(QFormerDistillationTrainer):
    metric_file = "strategy_metrics.jsonl"

    @staticmethod
    def create_policy(args, student_config, teacher_config):
        source = args.resume_from_checkpoint or args.qformer_model
        policy = Strategy.from_pretrained(source) if source else Strategy(StrategyConfig([1.0, *args.ce_weights]))
        if policy.config.ce_weights != [1.0, *args.ce_weights]:
            raise ValueError("Checkpoint actions differ from --ce_weights")
        return policy.to(args.device)

    def __init__(self, student, teacher, policy, args=None):
        if args is None:
            args = policy
            policy = self.create_policy(args, None, None)
        super().__init__(student, teacher, policy, args)
        self.ce_weights = policy.config.ce_weights

    def probabilities(self):
        return (self.policy.logits / self.args.sampling_temperature).softmax(-1)

    @torch.no_grad()
    def sample_actions(self, contexts):
        cfg = self.args
        probs = self.probabilities()
        self.indices = torch.multinomial(probs, cfg.num_generations, replacement=True)
        if v3.dist_info()[1] > 1:
            torch.distributed.broadcast(self.indices, 0)
        self.chosen = [self.ce_weights[i] for i in self.indices.tolist()]
        self.candidates = [torch.tensor([1 - w for w in self.chosen])[:, None, None].expand(
            -1, ctx["mask"].shape[0], 1) for ctx in contexts]
        return self.candidates, probs[self.indices].log().detach()

    def update_policy(self, contexts, actions, old_logps, rewards):
        cfg = self.args
        logits = self.policy.logits / cfg.sampling_temperature
        reference = (self.reference_policy.logits / cfg.sampling_temperature).log_softmax(-1)
        loss = strategy_grpo_loss(logits, self.indices, old_logps, rewards.to(logits), reference,
                                  cfg.beta, cfg.epsilon, cfg.entropy_coef)
        self.policy_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.policy_optimizer.step()
        return loss.item()

    def step(self, batches, score):
        metrics = super().step(batches, score)
        metrics.update(selected_ce_weight=self.chosen[self.selected], sampled_ce_weights=self.chosen,
                       strategy_probabilities=self.probabilities().detach().tolist())
        return metrics


def main(argv=None):
    v3.main(args=parse_args(argv), trainer_class=StrategyDistillationTrainer)


if __name__ == "__main__":
    main()
