"""Counterfactual RL KD with a Beta policy that predicts both mean and concentration of w.

Built on train_counterfactual_kd_beta.py (unchanged); the only difference is that the
concentration κ is no longer fixed but predicted by the policy as well:
    w ~ Beta(μκ, (1-μ)κ)
    μ = sigmoid(logit(prior_mean) + l1 - l0)
    κ = exp(clamp(log(beta_concentration) + l2 - l0, log(min_concentration), log(max_concentration)))
  - l0, l1, l2 are the three outputs of the (zero-initialized) policy head, so initially
    μ = --prior_mean and κ = --beta_concentration;
  - κ is clamped to [--min_concentration, --max_concentration] so the distribution can neither
    collapse to a point nor become too flat; std = sqrt(μ(1-μ)/(κ+1)).
All other arguments and behaviour match train_counterfactual_kd_beta.py.
Policy checkpoints of train_counterfactual_kd_beta.py (2 outputs) are not compatible.
"""

from utils.canary_batch import student_inputs, to_device, align_teacher, decode_rows, audio_inputs
import argparse
import math

import torch
from torch.distributions import Beta

from train_counterfactual_kd import CounterfactualKDTrainer
from train_counterfactual_kd_beta import BetaCounterfactualKDTrainer, parse_args as parse_beta_args
from train_distil import main as train_main


class KappaBetaCounterfactualKDTrainer(BetaCounterfactualKDTrainer):
    def __init__(self, *args, prior_mean=0.5, beta_concentration=10.0, mean_reg=0.0,
                 min_concentration=2.0, max_concentration=200.0,
                 advantage="group", baseline_weight=0.5, **kwargs):
        # 跳过父类 __init__（其固定两路输出），三个占位动作 -> 策略三路输出 l0, l1, l2。
        kwargs["actions"] = [0.0, 0.5, 1.0]
        CounterfactualKDTrainer.__init__(self, *args, advantage="group", **kwargs)
        self.baseline_weight = baseline_weight if advantage == "fixed" else None
        self.prior_mean = prior_mean
        self.prior_logit = math.log(prior_mean / (1 - prior_mean))
        self.beta_concentration = beta_concentration
        self.log_kappa_range = (math.log(min_concentration), math.log(max_concentration))
        self.mean_reg = mean_reg
        self._last_kappa = beta_concentration

    def _beta(self, policy_inputs):
        logits = self.policy(policy_inputs).logits
        mu = torch.sigmoid(self.prior_logit + logits[..., 1] - logits[..., 0]).clamp(1e-3, 1 - 1e-3)
        log_kappa = math.log(self.beta_concentration) + logits[..., 2] - logits[..., 0]
        kappa = log_kappa.clamp(*self.log_kappa_range).exp()
        self._last_kappa = kappa.item()
        return Beta(mu * kappa, (1 - mu) * kappa)

    def _counterfactual_step(self, model, ce, kd, policy_inputs):
        super()._counterfactual_step(model, ce, kd, policy_inputs)
        self._record("policy_concentration", self._last_kappa)


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--min_concentration", type=float, default=2.0, help="κ 下限")
    pre.add_argument("--max_concentration", type=float, default=200.0, help="κ 上限")
    kappa_args, rest = pre.parse_known_args(argv)
    args = parse_beta_args(rest)
    vars(args).update(vars(kappa_args))
    if not 0 < args.min_concentration <= args.beta_concentration <= args.max_concentration:
        raise SystemExit("要求 0 < min_concentration <= beta_concentration <= max_concentration")
    return args


def main(argv=None):
    args = parse_args(argv)
    train_main(args=args, trainer_class=KappaBetaCounterfactualKDTrainer, trainer_kwargs={
        "actions": args.actions,
        "policy_mode": args.policy_mode,
        "num_sampled_actions": args.num_sampled_actions,
        "advantage": args.advantage,
        "baseline_weight": args.baseline_weight,
        "normalize_reward": args.normalize_reward,
        "reward_metric": args.reward_metric,
        "reward_max_new_tokens": args.reward_max_new_tokens,
        "virtual_update": args.virtual_update,
        "cf_lr": args.cf_lr,
        "cf_interval": args.cf_interval,
        "policy_lr": args.policy_lr,
        "entropy_coef": args.entropy_coef,
        "real_action": args.real_action,
        "reward_data": args.reward_data,
        "reward_holdout": args.reward_holdout,
        "reward_batch_size": args.reward_batch_size,
        "reward_num_workers": args.reward_num_workers,
        "policy_checkpoint": args.resume_from_checkpoint,
        "policy_input": args.policy_input,
        "policy_topk": args.policy_topk,
        "prior_mean": args.prior_mean,
        "beta_concentration": args.beta_concentration,
        "mean_reg": args.mean_reg,
        "min_concentration": args.min_concentration,
        "max_concentration": args.max_concentration,
    })


if __name__ == "__main__":
    main()
