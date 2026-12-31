"""Canary v4 Q-Former policy with the shared look-ahead loop."""
import train_grpo_distill_v3 as v3
from model.qformer_policy_single import DecoderQFormerPolicy, QFormerPolicyConfig
from train_grpo_distill_v3 import (
    collect_policy_contexts,
    token_distill_steps, evaluate_wer, frozen_models, sample_training_batches,
    build_data_loader,
)


def token_grpo_loss(distribution, actions, old_logps, rewards, reference, mask,
                    beta=0.04, epsilon=0.2, entropy_coef=0.01):
    return v3.token_grpo_loss(distribution, actions, old_logps, rewards, reference,
                              mask.any(dim=1, keepdim=True), beta, epsilon, entropy_coef)


def token_distillation_loss(student_logits, teacher_targets, labels, weights, temperature):
    if weights.shape != (labels.shape[0], 1):
        raise ValueError("Expected sentence weights with shape [batch,1]")
    return v3.token_distillation_loss(student_logits, teacher_targets, labels, weights, temperature)


class QFormerDistillationTrainer(v3.QFormerDistillationTrainer):
    def action_mask(self, context):
        return context["mask"].any(1, keepdim=True)

    def step(self, train_batches, score):
        metrics = super().step(train_batches, score)
        count = v3.all_reduce_sum([sum(batch["labels"].size(0) for batch in train_batches)],
                                  next(self.student.parameters()).device)[0]
        metrics.update(weight_level="sentence", valid_policy_actions=int(count))
        return metrics


def parse_args(argv=None):
    args = v3.parse_args(argv)
    if args.output_dir == "output/grpo_distill_v3":
        args.output_dir = "output/grpo_distill_v4"
    return args


def build_policy(args, student_config, teacher_config):
    return v3.build_policy(args, student_config, teacher_config, DecoderQFormerPolicy, QFormerPolicyConfig)


def main(argv=None):
    v3.main(args=parse_args(argv), trainer_class=QFormerDistillationTrainer, policy_class=DecoderQFormerPolicy, policy_config=QFormerPolicyConfig)


if __name__ == "__main__":
    main()
