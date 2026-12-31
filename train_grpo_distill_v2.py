"""Token-level look-ahead that replays the best sampled update (v2)."""
import train_grpo_distill_v3 as v3
from train_grpo_distill_v3 import (
    build_policy, evaluate_wer, collect_policy_contexts, token_grpo_loss,
    token_distillation_loss, token_distill_steps,
)


def parse_args(argv=None):
    args = v3.parse_args(argv)
    if args.output_dir == "output/grpo_distill_v3":
        args.output_dir = "output/grpo_distill_v2"
    return args


class QFormerDistillationTrainer(v3.QFormerDistillationTrainer):
    """Use the v3 isolated trial loop but replay the winning action with identical dropout."""
    def update_student(self, batches, targets, weights):
        return token_distill_steps(self.student, self.optimizer, batches, targets, self.winner,
                                  self.args.temperature, self.args.max_grad_norm)

    def choose_update(self, contexts, actions, winner):
        self.selected = winner
        self.winner = [weights[winner] for weights in actions]
        return self.winner

    def step(self, train_batches, score):
        metrics = super().step(train_batches, score)
        metrics.update(selected_index=self.selected, student_weight_source="replayed_best")
        return metrics


def main(argv=None):
    v3.main(args=parse_args(argv), trainer_class=QFormerDistillationTrainer)


if __name__ == "__main__":
    main()
