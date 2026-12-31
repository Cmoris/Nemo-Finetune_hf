"""V3 + Ada-KD reward: look-ahead WER reward plus a teacher-loss prior reward.

Identical to train_grpo_distill_v3.py (Beta token policy, (1-w)*CE + w*T^2*KL,
look-ahead virtual students, main student trained with the policy mean),
except for the reward used by GRPO.

Ada-KD prior (arXiv:2405.08019): for sample i, x_i is the teacher's mean CE on
its valid tokens, t is the GLOBAL teacher loss (--teacher_loss_threshold, from
scripts/compute_teacher_loss.sh). With k decaying linearly from k_start to
k_end over iterations,
    alpha_i = exp(-1/sqrt(exp(-k*(x_i - t)))) = exp(-exp(k*(x_i - t)/2)).
Early (k>0) easy samples (x_i<t) get large alpha; late (k<0) hard ones do.

Per generation g, both terms are costs (lower is better):
    wer_cost_g = WER_after_g - WER_before                    (v3 reward)
    ada_cost_g = mean_i |mean_valid_tokens(w_g,i) - alpha_i|
Each is z-normalized within the group (constant -> 0), then
    reward_g = z(wer_cost)_g + ada_reward_coef * z(ada_cost)_g.
GRPO renormalizes this sum. If every combined reward is equal, the policy
update is skipped. ada_reward_coef=0 recovers v3.
"""

import argparse
import copy
import math
import sys

import torch
import torch.nn.functional as F

import train_grpo_distill_v3 as v3
from train_grpo_distill_v1 import restore_rng, rng_state

_v3_parse_args = v3.parse_args


def parse_args(argv=None):
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--teacher_loss_threshold", type=float, default=1.0,
                       help="Global teacher mean CE t (results/teacher_loss_*.json)")
    extra.add_argument("--k_start", type=float, default=8.0, help="Initial k, >= 0")
    extra.add_argument("--k_end", type=float, default=-8.0, help="Final k, <= 0")
    extra.add_argument("--ada_reward_coef", type=float, default=1.0,
                       help="Weight of the z-normalized Ada-KD cost; 0 recovers v3")
    known, rest = extra.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not (math.isfinite(known.teacher_loss_threshold) and known.teacher_loss_threshold >= 0
            and math.isfinite(known.k_start) and math.isfinite(known.k_end)
            and known.k_end <= 0 <= known.k_start):
        extra.error("Require finite teacher_loss_threshold >= 0 and k_end <= 0 <= k_start")
    if not math.isfinite(known.ada_reward_coef) or known.ada_reward_coef < 0:
        extra.error("ada_reward_coef must be finite and nonnegative")
    args = _v3_parse_args(rest)
    for name, value in vars(known).items():
        setattr(args, name, value)
    return args


def ada_alpha(teacher_loss, k):
    """exp(-1/sqrt(exp(-k(x-t)))), written stably as exp(-exp(k(x-t)/2))."""
    return torch.exp(-torch.exp((k * teacher_loss / 2).clamp(-80, 80)))


def group_zscore(values):
    centered = values - values.mean()
    std = values.std(unbiased=False)
    return centered / std if std > 0 else torch.zeros_like(values)


@torch.no_grad()
def collect_policy_contexts(student, teacher, batches, max_tokens, temperature):
    return v3.collect_policy_contexts(student, teacher, batches, max_tokens, temperature, difficulty=True)


class AdaRewardTrainer(v3.QFormerDistillationTrainer):
    def collect(self, batches):
        return collect_policy_contexts(self.student, self.teacher, batches, self.policy.config.max_tokens,
                                       self.args.temperature)

    def _distribution(self, policy, context):
        # The policy only takes mask/hidden states, not the cached teacher loss.
        context = {key: value for key, value in context.items() if key != "teacher_loss"}
        return super()._distribution(policy, context)

    def current_k(self):
        progress = min(self.iteration / max(self.args.num_iterations - 1, 1), 1.0)
        return (1 - progress) * self.args.k_start + progress * self.args.k_end

    def ada_costs(self, contexts, actions, k):
        """[G] mean_i |sentence-mean sampled w - alpha_i| over all samples (all ranks)."""
        costs = torch.zeros(self.args.num_generations, dtype=torch.float64)
        count = 0
        for context, weights in zip(contexts, actions):
            mask = context["mask"].float()
            sentence_w = (weights * mask).sum(-1) / mask.sum(-1)  # [G, B]
            alpha = ada_alpha(context["teacher_loss"] - self.args.teacher_loss_threshold, k)
            costs += (sentence_w - alpha).abs().sum(-1).double()
            count += mask.shape[0]
        sums = v3.all_reduce_sum(costs.tolist() + [count], next(self.student.parameters()).device)
        return torch.tensor(sums[:-1], dtype=torch.float32) / sums[-1]

    def step(self, train_batches, score):
        """v3 step; only the reward differs (WER cost + Ada-KD prior cost)."""
        if not train_batches:
            raise ValueError("At least one training batch is required")
        cfg = self.args
        k = self.current_k()
        learning_rate = self.apply_lr_schedule()
        # Live on-device baseline, as in v3 (main student untouched during look-ahead).
        baseline = self.student.state_dict()
        optimizer_baseline = self.optimizer.state_dict()

        trial = copy.deepcopy(self.student)
        trial_optimizer = self._student_optimizer(trial)
        with v3.frozen_models(self.student, self.teacher):
            with torch.no_grad():
                before = float(score(self.student))
            if not math.isfinite(before):
                raise FloatingPointError("Non-finite baseline WER")
            contexts, teacher_targets = collect_policy_contexts(
                self.student, self.teacher, train_batches, self.policy.config.max_tokens,
                cfg.temperature)
            actions, old_logps = self.sample_actions(contexts)
            trial_rng = rng_state()
            after_values, losses = [], []
            for index in range(cfg.num_generations):
                trial.load_state_dict(baseline)
                trial_optimizer.load_state_dict(copy.deepcopy(optimizer_baseline))
                restore_rng(trial_rng)
                losses.append(v3.token_distill_steps(
                    trial, trial_optimizer, train_batches, teacher_targets,
                    [weights[index] for weights in actions], cfg.temperature, cfg.max_grad_norm))
                with torch.no_grad():
                    after = float(score(trial))
                if not math.isfinite(after):
                    raise FloatingPointError("Non-finite virtual student WER")
                after_values.append(after)
            del trial_optimizer, trial
            restore_rng(trial_rng)
            wer_costs = torch.tensor([value - before for value in after_values],
                                     dtype=torch.float32)
            ada_costs = self.ada_costs(contexts, actions, k)
            mean_alpha = alpha_mean(contexts, k, cfg.teacher_loss_threshold,
                                    next(self.student.parameters()).device)
            rewards = group_zscore(wer_costs) + cfg.ada_reward_coef * group_zscore(ada_costs)
            policy_skipped = bool(rewards.max() == rewards.min())
            policy_losses = [] if policy_skipped else [
                self.update_policy(contexts, actions, old_logps, rewards)
                for _ in range(cfg.policy_update_steps)]
            updated_weights = self.student_weights(contexts)
        best_index = min(range(cfg.num_generations), key=after_values.__getitem__)
        restore_rng(trial_rng)
        with v3.frozen_models(self.policy):
            student_loss = v3.token_distill_steps(
                self.student, self.optimizer, train_batches, teacher_targets,
                updated_weights, cfg.temperature, cfg.max_grad_norm)
        del teacher_targets

        restore_rng(trial_rng)
        self.iteration += 1
        count, mean_weights, student_mean_weight = self.weight_stats(
            contexts, actions, updated_weights)
        teacher_losses = torch.cat([context["teacher_loss"] for context in contexts])
        loss_sum, sample_count = v3.all_reduce_sum(
            [teacher_losses.sum().item(), teacher_losses.numel()],
            next(self.student.parameters()).device)
        return dict(
            iteration=self.iteration, wer_before=before, wer_after=after_values,
            wer_costs=wer_costs.tolist(), ada_costs=ada_costs.tolist(),
            rewards=rewards.tolist(), ada_k=k, ada_mean_alpha=mean_alpha,
            teacher_loss_mean=loss_sum / sample_count,
            best_lookahead_index=best_index, best_lookahead_wer=after_values[best_index],
            policy_loss=sum(policy_losses) / len(policy_losses) if policy_losses else None,
            policy_losses=policy_losses, policy_update_steps=len(policy_losses),
            policy_skipped=policy_skipped,
            distillation_losses=losses, student_loss=student_loss,
            learning_rate=learning_rate,
            sampled_mean_kd_weights=mean_weights, student_mean_kd_weight=student_mean_weight,
            student_weight_source="updated_policy_mean",
            # Rank 0's local shard only.
            student_update_weights=[weights.tolist() for weights in updated_weights],
            valid_policy_tokens=int(count),
        )


def alpha_mean(contexts, k, threshold, device):
    """Mean Ada-KD alpha over all ranks' samples."""
    alphas = torch.cat([ada_alpha(context["teacher_loss"] - threshold, k) for context in contexts])
    total, count = v3.all_reduce_sum([alphas.sum().item(), alphas.numel()], device)
    return total / count


def main(argv=None):
    v3.main(args=parse_args(argv), trainer_class=AdaRewardTrainer)


if __name__ == "__main__":
    main()
