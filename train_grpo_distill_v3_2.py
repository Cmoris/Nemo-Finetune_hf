"""Canary v3_2 Q-Former policy with the shared look-ahead loop."""
import train_grpo_distill_v3 as v3
from model.qformer_policy_v2 import DecoderQFormerPolicy, QFormerPolicyConfig
from train_grpo_distill_v3 import (
    QFormerDistillationTrainer, collect_policy_contexts, token_distillation_loss,
    token_distill_steps, token_grpo_loss, evaluate_wer, frozen_models, sample_training_batches,
    build_data_loader,
)


def parse_args(argv=None):
    args = v3.parse_args(argv)
    if args.output_dir == "output/grpo_distill_v3":
        args.output_dir = "output/grpo_distill_v3_2"
    return args


def build_policy(args, student_config, teacher_config):
    return v3.build_policy(args, student_config, teacher_config, DecoderQFormerPolicy, QFormerPolicyConfig)


def main(argv=None):
    v3.main(args=parse_args(argv), policy_class=DecoderQFormerPolicy, policy_config=QFormerPolicyConfig)


if __name__ == "__main__":
    main()
