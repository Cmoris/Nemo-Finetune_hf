"""V3 + Ada-KD prior: the policy only learns a logit-space residual on Ada-KD.

Based on train_grpo_distill_v3_4.py, but Ada-KD is a PRIOR, not a reward term:
    logit(w_{i,t}) = logit(alpha_i) + delta_{i,t},  delta ~ Normal(loc, std),
i.e. w ~ LogitNormal(logit(alpha_i) + loc, std). The Q-Former (logit-normal
model/qformer_policy_v2.py) outputs only (loc, std) of delta.

Ada-KD alpha (arXiv:2405.08019): x_i is sample i's teacher mean CE on valid
tokens, t = --teacher_loss_threshold, k decays linearly k_start -> k_end:
    alpha_i = exp(-exp(k*(x_i - t)/2)), clamped to [1e-3, 1 - 1e-3].

- A new policy starts with loc = 0 (std 1.5); --qformer_init_weight must be 0.5.
  The main student uses the MEDIAN sigmoid(logit(alpha)+loc) (not the mean,
  which logit noise pulls toward 0.5), so it starts exactly at Ada-KD alpha.
- The policy and the frozen reference share the same alpha shift, so the GRPO
  KL(pi || pi_ref) is KL on delta only: beta keeps the policy near Ada-KD.
- Reward is pure v3: WER_after - WER_before. No ada_reward_coef; equal rewards
  skip the policy update (only the Ada-KD prior then moves w through k).
"""

import argparse
import math
import sys

import torch

import train_grpo_distill_v3 as v3
import train_grpo_distill_v3_4 as v3_4
from model.qformer_policy_v2 import DecoderQFormerPolicy, LogitNormal, QFormerPolicyConfig

_v3_parse_args = v3.parse_args
_V3Trainer = v3.QFormerDistillationTrainer
ALPHA_EPS = 1e-3


def parse_args(argv=None):
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--teacher_loss_threshold", type=float, default=1.0,
                       help="Global teacher mean CE t (results/teacher_loss_*.json)")
    extra.add_argument("--k_start", type=float, default=8.0, help="Initial k, >= 0")
    extra.add_argument("--k_end", type=float, default=-8.0, help="Final k, <= 0")
    known, rest = extra.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not (math.isfinite(known.teacher_loss_threshold) and known.teacher_loss_threshold >= 0
            and math.isfinite(known.k_start) and math.isfinite(known.k_end)
            and known.k_end <= 0 <= known.k_start):
        extra.error("Require finite teacher_loss_threshold >= 0 and k_end <= 0 <= k_start")
    args = _v3_parse_args(rest)
    if args.qformer_init_weight != 0.5:
        extra.error("v3_5 residual policy starts at delta loc 0; keep qformer_init_weight 0.5")
    for name, value in vars(known).items():
        setattr(args, name, value)
    return args


def prior_logit(teacher_loss, k, threshold):
    """[B] logit of the clamped Ada-KD alpha for each sample."""
    alpha = v3_4.ada_alpha(teacher_loss - threshold, k).clamp(ALPHA_EPS, 1 - ALPHA_EPS)
    return torch.logit(alpha)


class AdaPriorTrainer(v3_4.AdaRewardTrainer):
    """v3 step and WER reward; distributions are shifted by the Ada-KD prior."""

    def _distribution(self, policy, context):
        # Iteration is incremented only after every _distribution call of a step,
        # so k is fixed within the step (sampling, GRPO updates, student weights).
        shift = prior_logit(context["teacher_loss"], self.current_k(),
                            self.args.teacher_loss_threshold)
        residual = super()._distribution(policy, context)
        return LogitNormal(residual.loc + shift.to(residual.loc)[:, None], residual.scale)

    @torch.no_grad()
    def sample_actions(self, contexts):
        self._prior_stats = dict(
            ada_k=self.current_k(),
            ada_mean_alpha=v3_4.alpha_mean(contexts, self.current_k(),
                                           self.args.teacher_loss_threshold,
                                           next(self.student.parameters()).device))
        return super().sample_actions(contexts)

    @torch.no_grad()
    def student_weights(self, contexts):
        """Median sigmoid(logit(alpha) + loc), not the mean: logit noise would pull
        the mean toward 0.5, so delta loc = 0 gives exactly the Ada-KD alpha."""
        self.policy.eval()
        return [self._distribution(self.policy, context).loc.sigmoid().cpu()
                for context in contexts]

    def step(self, train_batches, score):
        metrics = _V3Trainer.step(self, train_batches, score)
        metrics.update(self._prior_stats)
        return metrics


def main(argv=None):
    v3.main(args=parse_args(argv), trainer_class=AdaPriorTrainer, policy_class=DecoderQFormerPolicy, policy_config=QFormerPolicyConfig)


if __name__ == "__main__":
    main()
