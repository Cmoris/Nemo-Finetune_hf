"""Train only the Q-Former via virtual Flash updates and held-out WER."""
import copy
import torch

import train_grpo_distill_v3 as v3
from train_grpo_distill_v1 import cpu_snapshot, restore_rng, rng_state


def parse_args(argv=None):
    args = v3.parse_args(argv)
    if args.resume_from_checkpoint:
        raise ValueError("Policy-only checkpoints contain weights only. Load with --qformer_model.")
    if args.output_dir == "output/grpo_distill_v3":
        args.output_dir = "output/train_policy"
    return args


class PolicyOnlyTrainer(v3.QFormerDistillationTrainer):
    metric_file = "policy_metrics.jsonl"

    def __init__(self, student, teacher, policy, args):
        self.trial_trainable_flags = [p.requires_grad for p in student.parameters()]
        super().__init__(student, teacher, policy, args)
        self.student.eval().requires_grad_(False)

    def _student_optimizer(self, model):
        if hasattr(self, "student") and model is not self.student:
            for p, trainable in zip(model.parameters(), self.trial_trainable_flags, strict=True):
                p.requires_grad_(trainable)
        return super()._student_optimizer(model)

    def update_student(self, batches, targets, weights):
        # Only the temporary students in the look-ahead are optimized.
        return None

    def step(self, train_batches, score):
        metrics = super().step(train_batches, score)
        for name in ("student_loss", "student_update_weights", "student_weight_source"):
            metrics.pop(name, None)
        metrics["reward_std"] = torch.tensor(metrics["rewards"]).std(unbiased=False).item()
        return metrics

    def evaluate_policy(self, batches, score):
        rng = rng_state()
        trial = copy.deepcopy(self.student)
        optimizer = self._student_optimizer(trial)
        try:
            before = score(self.student)
            contexts, targets = self.collect(batches)
            loss = v3.token_distill_steps(trial, optimizer, batches, targets, self.student_weights(contexts),
                                          self.args.temperature, self.args.max_grad_norm)
            after = score(trial)
            return {"wer_before": before, "mean_lookahead_wer": after, "virtual_loss": loss}
        finally:
            restore_rng(rng)

    def save_checkpoint(self, directory, processor=None):
        if v3.dist_info()[0] == 0:
            self.policy.save_pretrained(directory)


def main(argv=None):
    v3.main(args=parse_args(argv), trainer_class=PolicyOnlyTrainer)


if __name__ == "__main__":
    main()
