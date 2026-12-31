"""Counterfactual RL KD with a continuous Beta policy over the KD weight w.

Built on train_counterfactual_kd.py (unchanged); only how w is chosen differs:
    w ~ Beta(μκ, (1-μ)κ),  μ = sigmoid(logit(prior_mean) + z(s))
  - z(s) is the logit difference of the policy's two outputs; the head is zero-initialized, so
    the initial mean equals --prior_mean;
  - κ = --beta_concentration is fixed, std = sqrt(μ(1-μ)/(κ+1)), so the variance cannot collapse
    (≈0.15 for μ=0.5, κ=10);
  - --mean_reg adds mean_reg * (μ - prior_mean)^2 to the policy loss, pulling the mean towards the
    prior (0: the mean is determined by the reward alone; large: the mean is effectively fixed).
Each counterfactual step samples --num_sampled_actions values of w, makes a virtual update for
each and evaluates it on the reward batch, then runs REINFORCE (log_prob * A). The real update
samples w from the updated policy (--real_action sample) or uses the mean μ (greedy).
--advantage group subtracts the group mean; fixed subtracts the reward of a fixed
w=--baseline_weight (which must be in --actions; leave --actions at its default).
Only --policy_mode sample is supported. All other arguments match train_counterfactual_kd.py.
"""

from utils.canary_batch import student_inputs, to_device, align_teacher, decode_rows, audio_inputs
import argparse
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributions import Beta

from train_counterfactual_kd import CounterfactualKDTrainer, parse_args as parse_cf_args
from train_distil import distillation_loss, main as train_main


class BetaCounterfactualKDTrainer(CounterfactualKDTrainer):
    def __init__(self, *args, prior_mean=0.5, beta_concentration=10.0, mean_reg=0.0,
                 advantage="group", baseline_weight=0.5, **kwargs):
        # 两个动作 -> 策略两路输出，其 logit 之差作为均值偏移 z(s)。
        kwargs["actions"] = [0.0, 1.0]
        super().__init__(*args, advantage="group", **kwargs)
        self.baseline_weight = baseline_weight if advantage == "fixed" else None
        self.prior_mean = prior_mean
        self.prior_logit = math.log(prior_mean / (1 - prior_mean))
        self.beta_concentration = beta_concentration
        self.mean_reg = mean_reg

    def _beta(self, policy_inputs):
        logits = self.policy(policy_inputs).logits
        z = logits[..., 1] - logits[..., 0]
        mu = torch.sigmoid(self.prior_logit + z).clamp(1e-3, 1 - 1e-3)
        return Beta(mu * self.beta_concentration, (1 - mu) * self.beta_concentration)

    def _sample_w(self, beta, n):
        """n weights sampled on rank 0 and broadcast (all ranks use the same w)."""
        return self._broadcast(beta.sample((n,)).clamp(1e-4, 1 - 1e-4).tolist())

    def _scores_for(self, model, params, g_ce, g_kd, norms, weights, reward_batch):
        # 复用父类 _virtual_scores（按 self.actions[idx] 取 w），临时把 actions 换成连续权重。
        actions, self.actions = self.actions, list(weights)
        try:
            scores = self._virtual_scores(model, params, g_ce, g_kd, norms,
                                          range(len(weights)), reward_batch)
        finally:
            self.actions = actions
        return {weights[i]: v for i, v in scores.items()}

    def _counterfactual_step(self, model, ce, kd, policy_inputs):
        params = [p for g in self._inner_optimizer().param_groups for p in g["params"]]
        scaler = getattr(self.accelerator, "scaler", None)
        scale = float(scaler.get_scale()) if scaler is not None else 1.0
        world = self._world_size()

        def grads(loss):
            out = torch.autograd.grad(loss * scale, params, retain_graph=True, allow_unused=True)
            out = [torch.zeros_like(p) if g is None else g for g, p in zip(out, params)]
            for g in out:
                g.div_(scale)
                if world > 1:
                    dist.all_reduce(g)
                    g.div_(world)
            return out

        g_ce, g_kd = grads(ce), grads(kd)
        finite = bool(torch.stack([torch.isfinite(g).all() for g in g_ce + g_kd]).all())
        norms = [sum(float((a * b).sum(dtype=torch.float64)) for a, b in zip(x, y))
                 for x, y in ((g_ce, g_ce), (g_kd, g_kd), (g_ce, g_kd))]

        with torch.autocast(self.args.device.type, enabled=False):
            beta = self._beta(policy_inputs)
            weights = self._sample_w(beta, self.num_sampled_actions)
            score = {}
            if finite:
                needed = set(weights) | ({self.baseline_weight}
                                         if self.baseline_weight is not None else set())
                score = self._scores_for(model, params, g_ce, g_kd, norms, sorted(needed),
                                         self._next_reward_batch())
            del g_ce, g_kd

            device = self.args.device
            adv = torch.zeros(len(weights), device=device)
            if score:
                rewards = torch.tensor([-score[w] for w in weights], device=device)
                baseline = (-score[self.baseline_weight] if self.baseline_weight is not None
                            else rewards.mean())
                adv = rewards - baseline
                if self.normalize_reward:
                    std = rewards.std(unbiased=False) if len(weights) > 1 else rewards.new_zeros(())
                    adv = adv / (std + 1e-8) if std > 1e-8 else torch.zeros_like(adv)

            # 不论是否跳过都执行更新与 all_reduce，避免多卡死锁（跳过时优势为 0）。
            objective = (beta.log_prob(torch.tensor(weights, device=device)) * adv).mean()
            entropy = beta.entropy()
            policy_loss = (-objective - self.entropy_coef * entropy
                           + self.mean_reg * (beta.mean - self.prior_mean) ** 2)
            self.policy_optimizer.zero_grad(set_to_none=False)
            policy_loss.backward()
            for p in self.policy.parameters():
                p.grad.copy_(self._sync_mean(p.grad))
            self.policy_optimizer.step()

        self._record("policy_loss", policy_loss.item())
        self._record("policy_mean", beta.mean.item())
        self._record("policy_std", beta.stddev.item())
        self._record("cf_skipped", float(not score))
        if score:
            values = [score[w] for w in weights]
            self._record(f"cf_{self.reward_metric}_mean", sum(values) / len(values))
            self._record(f"cf_{self.reward_metric}_spread", max(values) - min(values))
            self._record("cf_best_w", min(score, key=score.get))
            self._record("cf_all_tied", float(len(set(score.values())) == 1))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        labels = inputs["labels"]
        mask = labels.ne(-100)
        outputs, teacher_outputs, teacher_logits = self.aligned_outputs(model, inputs, self.need_hidden)
        ce = F.cross_entropy(outputs.logits.float().reshape(-1, outputs.logits.size(-1)),
                             labels.reshape(-1), ignore_index=-100)
        kd = self.bridge.loss(outputs.logits, teacher_outputs.logits, inputs["positions"], self.temperature)

        with torch.autocast(self.args.device.type, enabled=False):
            if self.policy_input == "stats":
                state = self._batch_state(outputs.logits, teacher_logits, labels, mask)
                self.policy.update_stats(self._sync_mean(state))
                policy_inputs = self.policy.normalize(state)
            else:
                policy_inputs = self.policy.prepare(
                    labels, teacher_logits, outputs.logits,
                    align_teacher(teacher_outputs.decoder_hidden_states[-1], inputs) if self.need_hidden else None,
                    outputs.decoder_hidden_states[-1] if self.need_hidden else None)
        del teacher_outputs
        if self._micro_step % self.cf_interval == 0:
            self._counterfactual_step(model, ce, kd, policy_inputs)
        self._micro_step += 1

        with torch.no_grad(), torch.autocast(self.args.device.type, enabled=False):
            beta = self._beta(policy_inputs)
            w = (self._sample_w(beta, 1)[0] if self.real_action == "sample"
                 else self._broadcast(beta.mean.item()))
        self.state.log_history.append({
                "step": self.state.global_step + 1, "kd_choice": w})
        self._record("kd_weight", w)
        self._record("train_ce", ce.item())
        self._record("train_kd", kd.item())
        loss = (1 - w) * ce + w * kd
        return (loss, outputs) if return_outputs else loss


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--prior_mean", type=float, default=0.5, help="w 的先验/初始均值")
    pre.add_argument("--beta_concentration", type=float, default=10.0,
                     help="Beta 浓度 κ，std = sqrt(μ(1-μ)/(κ+1))")
    pre.add_argument("--mean_reg", type=float, default=0.0,
                     help="均值正则 mean_reg * (μ - prior_mean)^2")
    beta_args, rest = pre.parse_known_args(argv)
    args = parse_cf_args(rest)
    vars(args).update(vars(beta_args))
    if args.policy_mode != "sample":
        raise SystemExit("Beta 策略仅支持 --policy_mode sample")
    if not 0 < args.prior_mean < 1 or args.beta_concentration <= 0 or args.mean_reg < 0:
        raise SystemExit("要求 0 < prior_mean < 1、beta_concentration > 0、mean_reg >= 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    train_main(args=args, trainer_class=BetaCounterfactualKDTrainer, trainer_kwargs={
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
    })


if __name__ == "__main__":
    main()
