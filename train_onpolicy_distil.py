"""On-policy distillation with separate Canary tokenizers."""
import argparse
import torch
from train_distil import DistillationTrainer, main as train_main, parse_args as parse_distil_args
from utils.canary_batch import audio_inputs, rollout_batch, student_inputs


class OnPolicyDistillationTrainer(DistillationTrainer):
    return_sampling_logps = False

    def __init__(self, *args, max_new_tokens=128, generation_temperature=1.0, **kwargs):
        if max_new_tokens <= 0 or generation_temperature <= 0:
            raise ValueError("max_new_tokens and generation_temperature must be positive")
        super().__init__(*args, **kwargs)
        self.max_new_tokens = max_new_tokens
        self.generation_temperature = generation_temperature

    @torch.no_grad()
    def sample_sequences(self, model, inputs, encoder_outputs=None):
        policy = self.accelerator.unwrap_model(model)
        prefix = inputs["prompt"]
        limit = policy.config.decoder_config.max_position_embeddings - prefix.size(1)
        generated = policy.generate(
            **audio_inputs(inputs), decoder_input_ids=prefix, synced_gpus=False,
            do_sample=True, top_k=0, top_p=1.0, temperature=self.generation_temperature,
            max_new_tokens=min(limit, self.max_new_tokens),
            return_dict_in_generate=self.return_sampling_logps, output_scores=self.return_sampling_logps,
        )
        if self.return_sampling_logps:
            tokens = generated.sequences[:, prefix.size(1):]
            scores = torch.stack([step.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
                                  for step, ids in zip(generated.scores, tokens.unbind(1), strict=True)], dim=1)
            return generated.sequences, prefix.size(1), scores
        return generated, prefix.size(1)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        ratio = getattr(self, "on_policy_ratio", 1.0)
        if not model.training or self.loss_lambda == 1 or ratio == 0:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        model.eval()
        try:
            sequences, _ = self.sample_sequences(model, inputs)
            collator = self.data_collator
            rollout = rollout_batch(inputs, sequences, collator.tokenizer, collator.teacher_processor)
            with torch.no_grad(), self.accelerator.autocast():
                target = self.teacher_model(**rollout["teacher"], use_cache=False)
            outputs = model(**student_inputs(rollout), use_cache=False)
            kd = self.bridge.loss(outputs.logits, target.logits, rollout["positions"], self.temperature)
            loss = (1 - self.loss_lambda) * ratio * kd
            if self.loss_lambda or ratio < 1:
                reference = model(**student_inputs(inputs), use_cache=False)
                loss = loss + self.loss_lambda * reference.loss
                if ratio < 1:
                    with torch.no_grad(), self.accelerator.autocast():
                        target = self.teacher_model(**inputs["teacher"], use_cache=False)
                    off = self.bridge.loss(reference.logits, target.logits, inputs["positions"], self.temperature)
                    loss = loss + (1 - self.loss_lambda) * (1 - ratio) * off
            return (loss, outputs) if return_outputs else loss
        finally:
            model.train()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="每次学生在线采样的最大新 token 数（受师生位置上限约束）")
    parser.add_argument("--generation_temperature", type=float, default=1.0,
                        help="学生采样温度，与蒸馏 KL 的 --temperature 独立")
    args = parse_distil_args(argv, parser=parser)
    if args.max_new_tokens <= 0 or args.generation_temperature <= 0:
        parser.error("max_new_tokens 和 generation_temperature 必须大于 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    train_main(args=args, trainer_class=OnPolicyDistillationTrainer, trainer_kwargs={
        "max_new_tokens": args.max_new_tokens,
        "generation_temperature": args.generation_temperature,
    })


if __name__ == "__main__":
    main()
