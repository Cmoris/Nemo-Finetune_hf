"""Frame-level ASR group-relative encoder distillation."""
from train_grpo_distill_v3_encoder import (
    EncoderKDStudent, EncoderQFormerDistillationTrainer, build_policy, collect_encoder_contexts,
    encoder_distill_steps, encoder_distillation_loss, main, parse_args, pool_segments,
)


if __name__ == "__main__":
    main()
