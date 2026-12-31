import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from utils.canary_batch import decode_rows, rollout_batch
from train_distil import DistillationTrainer
from train_distil import main as train_main, parse_args as parse_distil_args
from train_onpolicy_distil import OnPolicyDistillationTrainer


def exact_match_reward(reference: str, hypothesis: str) -> float:
    """Binary outcome reward: 1 for a correct response, otherwise 0.

    Section 5.1 / Table 5 use task verifiers (math correctness or all tests
    passing), not CER/WER or partial credit. For Canary transcripts the
    verifier is exact string equality after decoding without special tokens.
    Case, punctuation, whitespace and Unicode differences remain significant.
    This ASR verifier is explicit; it is not a verifier supplied by the paper.
    """
    return float(reference == hypothesis)


def completion_mask(tokens, eos_token_id, pad_token_id):
    """Only completion tokens, including first EOS even when EOS == PAD."""
    eos = tokens.eq(eos_token_id)
    valid = (eos.cumsum(-1) - eos.long()).eq(0)
    if pad_token_id != eos_token_id:
        valid &= tokens.ne(pad_token_id)
    return valid


def opd_surrogate(logps, old_logps, teacher_logps, rollout_logps=None):
    """Eq. 9 plus the detached rollout correction from Appendix A.2."""
    old_logps = old_logps.detach()
    losses = (logps - old_logps).exp() * (logps - teacher_logps.detach())
    if rollout_logps is None:
        return losses
    # Only the training-to-sampling correction is capped. The differentiable
    # policy ratio above supplies the +1 term in Appendix F.
    correction = (old_logps - rollout_logps.detach()).clamp_max(math.log(5)).exp()
    return correction * losses


def reward_objective(logps, rewards, mask, num_generations):
    """On-policy GRPO reward ascent, no reference KL; constant groups give zero."""
    groups = rewards.reshape(-1, num_generations)
    advantages = ((groups - groups.mean(1, keepdim=True)) /
                  (groups.std(1, keepdim=True, unbiased=False) + 1e-4)).flatten().detach()
    ratio = (logps - logps.detach()).exp()
    token_rewards = (ratio * advantages[:, None]).masked_fill(~mask, 0)
    return (token_rewards.sum(1) / mask.sum(1).clamp_min(1)).mean()


def gradients(objective, parameters):
    values = torch.autograd.grad(objective, parameters, allow_unused=True)
    return tuple(torch.zeros_like(p) if g is None else g.detach()
                 for p, g in zip(parameters, values))


def token_alignment_scores(token_losses, parameters, direction):
    """Exact -JVP via two VJPs, without materializing token x parameter Jacobians."""
    probe = torch.zeros_like(token_losses, requires_grad=True)
    vjp = torch.autograd.grad(token_losses, parameters, grad_outputs=probe,
                              create_graph=True, allow_unused=True)
    active = [(g, d.detach()) for g, d in zip(vjp, direction)
              if g is not None and g.requires_grad]
    if not active:
        return torch.zeros_like(token_losses)
    score = torch.autograd.grad(tuple(g for g, _ in active), probe,
                               grad_outputs=tuple(d for _, d in active))[0]
    return -score.detach()


class AdamWLookahead:
    """Read-only AdamW step and its gradient VJP (Eq. 12), including clipping.

    No optimizer.step(), state initialization, .grad writes or scheduler changes.
    The derivative at zero second moment uses the continuous zero-gradient limit
    rather than sqrt(0)'s NaN from naive autograd through AdamW.
    """

    def __init__(self, optimizer, parameters, raw_gradients, max_grad_norm):
        optimizer = getattr(optimizer, "optimizer", optimizer)
        if not isinstance(optimizer, torch.optim.AdamW):
            raise ValueError("RAD lookahead requires torch.optim.AdamW")
        self.raw_gradients = tuple(g.detach() for g in raw_gradients)
        norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(g) for g in self.raw_gradients]))
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite RAD lookahead gradient")
        self.norm = norm
        self.max_grad_norm = max_grad_norm
        self.scale = ((max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
                      if max_grad_norm > 0 else norm.new_tensor(1.0))
        groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        self.updated, self.diagonals = [], []
        with torch.no_grad():
            for parameter, raw in zip(parameters, self.raw_gradients):
                group = groups[id(parameter)]
                if any(group.get(flag, False) for flag in ("amsgrad", "maximize", "differentiable")):
                    raise ValueError("RAD does not support AMSGrad/maximize/differentiable AdamW")
                state = optimizer.state.get(parameter, {})
                step = int(state.get("step", 0)) + 1
                beta1, beta2 = group["betas"]
                grad = raw * self.scale
                first = state.get("exp_avg", torch.zeros_like(parameter))
                second = state.get("exp_avg_sq", torch.zeros_like(parameter))
                m_hat = (beta1 * first + (1 - beta1) * grad) / (1 - beta1 ** step)
                v_hat = (beta2 * second + (1 - beta2) * grad.square()) / (1 - beta2 ** step)
                root = v_hat.sqrt()
                denom = root + group["eps"]
                lr = group["lr"]
                self.updated.append(parameter.detach() * (1 - lr * group["weight_decay"])
                                    - lr * m_hat / denom)
                a = (1 - beta1) / (1 - beta1 ** step)
                b = (1 - beta2) / (1 - beta2 ** step)
                # d(m_hat / (sqrt(v_hat) + eps)) / d(clipped_gradient).
                correction = torch.where(root > 0,
                    m_hat * b * grad / (root.clamp_min(torch.finfo(root.dtype).tiny) * denom.square()),
                    torch.zeros_like(root))
                self.diagonals.append(lr * (a / denom - correction))

    def reward_direction(self, reward_gradients):
        """p = -(d AdamW / d raw_gradient)^T grad J, without lambda/N."""
        values = tuple(d * r for d, r in zip(self.diagonals, reward_gradients))
        if self.scale < 1:
            dot = sum((g * value).sum() for g, value in zip(self.raw_gradients, values))
            correction = self.max_grad_norm * dot / (self.norm * (self.norm + 1e-6).square())
            return tuple(self.scale * value - g * correction
                         for g, value in zip(self.raw_gradients, values))
        return values


@contextmanager
def temporary_parameters(parameters, values):
    """Always roll back parameters, including when meta generation raises."""
    originals = [p.detach().clone() for p in parameters]
    try:
        with torch.no_grad():
            for parameter, value in zip(parameters, values):
                parameter.copy_(value)
        yield
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)


class RADTrainer(OnPolicyDistillationTrainer):
    return_sampling_logps = True

    def __init__(self, *args, rad_variant="rad", rad_coefficient=0.1,
                 initial_weight=0.0, weight_learning_rate=None, num_generations=4,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if rad_variant not in ("rad", "simple"):
            raise ValueError("Invalid RAD variant")
        if num_generations < 2 or not 0 <= initial_weight <= 1:
            raise ValueError("num_generations >= 2 and 0 <= initial_weight <= 1 required")
        if weight_learning_rate is None:
            weight_learning_rate = 1e4 if rad_variant == "rad" else 3.0
        if not all(math.isfinite(x) and x > 0 for x in (rad_coefficient, weight_learning_rate)):
            raise ValueError("RAD coefficient and weight learning rate must be finite and positive")
        if (self.args.world_size != 1 or self.args.gradient_accumulation_steps != 1
                or self.args.fp16 or self.args.bf16 or self.args.torch_compile
                or self.args.gradient_checkpointing or self.is_deepspeed_enabled
                or self.is_fsdp_enabled):
            raise ValueError("RAD requires single-process FP32, accumulation=1, no compile/checkpointing/FSDP/DeepSpeed")
        if self.model.config.model_type != "canary":
            raise ValueError("RAD currently requires a pretrained Canary/Distil-Canary student")
        if self.generation_temperature != 1:
            raise ValueError("RAD requires generation_temperature=1 for on-policy scoring")
        if any(p.dtype != torch.float32 for p in self.model.parameters() if p.requires_grad):
            raise ValueError("RAD trainable parameters must be float32")
        self.rad_variant = rad_variant
        self.rad_coefficient = rad_coefficient
        self.initial_weight = initial_weight
        self.weight_learning_rate = weight_learning_rate
        self.num_generations = num_generations
        # sample_sequences keeps Canary's suppress masks; score the same distribution.
        config = self.model.generation_config
        self.suppress_tokens = list(getattr(config, "suppress_tokens", None) or [])
        self.begin_suppress_tokens = list(getattr(config, "begin_suppress_tokens", None) or [])
        self.first_token_count = None
        self._rad_metrics = []

    def _rollout(self, model, inputs):
        expanded = {key: value.repeat_interleave(self.num_generations, dim=0)
                    for key, value in inputs.items()
                    if key in ("input_features", "attention_mask", "labels", "prompt")}
        sequences, prefix_length, sampling_logps = self.sample_sequences(model, expanded)
        completions = sequences[:, prefix_length:]
        mask = completion_mask(completions, self.model.config.eos_token_id,
                               self.model.config.pad_token_id)
        if not mask.any(1).all():
            raise ValueError("Every actor/meta rollout must contain a valid completion token")
        tokenizer = self.data_collator.tokenizer
        references = decode_rows(tokenizer, expanded["labels"], expanded["prompt"])
        hypotheses = decode_rows(tokenizer, completions, expanded["prompt"])
        rewards = torch.tensor([exact_match_reward(ref, hyp)
                                for ref, hyp in zip(references, hypotheses)],
                               device=sequences.device, dtype=torch.float32)
        # Prefix remains visible; padding after completion EOS is hidden.
        decoder_mask = torch.cat([torch.ones_like(sequences[:, :prefix_length], dtype=torch.bool),
                                  mask], dim=1)[:, :-1]
        forward = {key: expanded[key] for key in ("input_features", "attention_mask") if key in expanded}
        forward.update(decoder_input_ids=sequences[:, :-1], decoder_attention_mask=decoder_mask)
        aligned = rollout_batch(expanded, sequences, tokenizer, self.data_collator.teacher_processor)
        return {"forward": forward, "targets": completions, "prefix_length": prefix_length,
                "alignment": aligned,
                "mask": mask, "rewards": rewards,
                "sampling_logps": sampling_logps.detach().masked_fill(~mask, 0)}

    def _logps(self, model, rollout):
        outputs = model(**rollout["forward"], use_cache=False, return_dict=True)
        logits = outputs.logits[:, rollout["prefix_length"] - 1:, :].float()
        if self.suppress_tokens:
            logits = logits.index_fill(-1, torch.tensor(self.suppress_tokens, device=logits.device), float("-inf"))
        if self.begin_suppress_tokens:
            first = logits[:, :1].index_fill(
                -1, torch.tensor(self.begin_suppress_tokens, device=logits.device), float("-inf"))
            logits = torch.cat([first, logits[:, 1:]], dim=1)
        # A suppressed PAD can have logp=-inf. Ignore it before forming ratios.
        targets = rollout["targets"].masked_fill(~rollout["mask"], -100)
        logps = -F.cross_entropy(logits.transpose(1, 2), targets, reduction="none", ignore_index=-100)
        return logps, outputs

    def _meta_batch(self, batch_size):
        # Independent prompts from TRAINING data, never the validation set.
        # Use Trainer-restored global RNG; no unserialized sampler/cursor.
        if self.train_dataset is None or not len(self.train_dataset):
            raise ValueError("Full RAD needs a nonempty indexable train_dataset for meta prompts")
        indices = torch.randint(len(self.train_dataset), (batch_size,)).tolist()
        return self._prepare_inputs(self.data_collator([self.train_dataset[i] for i in indices]))

    def _reward_gradient(self, model, rollout, parameters):
        logps, _ = self._logps(model, rollout)
        objective = reward_objective(logps, rollout["rewards"], rollout["mask"], self.num_generations)
        return gradients(objective, parameters)

    def _token_losses(self, model, actor, teacher_logps):
        logps, outputs = self._logps(model, actor)
        # All actor forwards use the original student, including after rollback.
        losses = opd_surrogate(logps, logps.detach(), teacher_logps, actor["sampling_logps"])
        return losses, outputs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training:
            # Do not invoke OnPolicyDistillationTrainer.compute_loss: RAD has a
            # different objective. Validation is fixed-reference CE + forward KL.
            return DistillationTrainer.compute_loss(self, model, inputs, return_outputs, num_items_in_batch)
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        was_training = model.training
        model.eval()
        self.teacher_model.eval()
        try:
            # Fused SDPA double backward is not supported on all torch versions.
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                actor = self._rollout(model, inputs)
                count = int(actor["mask"].sum())
                if count == 0:
                    raise ValueError("RAD rollout contains no valid completion tokens")
                if self.first_token_count is None:
                    self.first_token_count = count
                with torch.no_grad():
                    aligned = actor["alignment"]
                    target = self.teacher_model(**aligned["teacher"], use_cache=False)
                    _, student_out = self._logps(model, actor)
                    logits = self.bridge.lift(student_out.logits, target.logits, aligned["positions"], 1.0)
                    scores = logits[:, actor["prefix_length"] - 1:].log_softmax(-1)
                    teacher_logps = scores.gather(-1, actor["targets"].unsqueeze(-1)).squeeze(-1)
                    del target, student_out, logits, scores

                if self.rad_variant == "simple":
                    direction = self._reward_gradient(model, actor, parameters)
                else:
                    if self.optimizer is None:
                        self.create_optimizer()
                    losses, _ = self._token_losses(model, actor, teacher_logps)
                    inner = self.rad_coefficient * self.initial_weight * losses.sum() / count
                    inner_grads = gradients(inner, parameters)
                    del inner, losses, _
                    lookahead = AdamWLookahead(self.optimizer, parameters, inner_grads, self.args.max_grad_norm)
                    with temporary_parameters(parameters, lookahead.updated):
                        meta = self._rollout(model, self._meta_batch(inputs["labels"].shape[0]))
                        reward_grads = self._reward_gradient(model, meta, parameters)
                    direction = lookahead.reward_direction(reward_grads)
                    del lookahead, inner_grads, reward_grads, meta
                losses, _ = self._token_losses(model, actor, teacher_logps)
                scores = token_alignment_scores(losses, parameters, direction)
                del losses, direction, _
                if not torch.isfinite(scores).all():
                    raise FloatingPointError("Non-finite RAD token alignment scores")
                gamma = self.weight_learning_rate * self.first_token_count / count
                weights = (self.initial_weight + gamma * scores).clamp(
                    self.initial_weight - 1, self.initial_weight + 1).detach()
                # Fresh graph after lookahead and JVP. Reward gradient is NOT
                # added to this update; only detached token weights carry it.
                losses, outputs = self._token_losses(model, actor, teacher_logps)
                loss = self.rad_coefficient * (weights * losses).sum() / count
                valid_weights = weights[actor["mask"]]
                self._rad_metrics.append(torch.stack([
                    actor["rewards"].mean(), valid_weights.mean(),
                    (valid_weights < 0).float().mean(), scores[actor["mask"]].abs().mean(),
                    actor["mask"].sum(1).float().mean()]).detach())
                return (loss, outputs) if return_outputs else loss
        finally:
            model.train(was_training)

    def log(self, logs, start_time=None):
        if "loss" in logs and self._rad_metrics:
            values = torch.stack(self._rad_metrics).mean(0).tolist()
            logs.update(dict(zip(("rad_reward", "rad_weight", "rad_negative_fraction",
                                  "rad_score_abs", "rad_completion_length"), values)))
            self._rad_metrics.clear()
        super().log(logs, start_time)

    def _rad_settings(self):
        settings = {name: getattr(self, name) for name in (
            "rad_variant", "rad_coefficient", "initial_weight", "weight_learning_rate",
            "num_generations", "max_new_tokens")}
        settings["reward_verifier"] = "exact_decoded_text_v1"
        return settings

    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir, _internal_call=_internal_call)
        if self.args.should_save:
            path = Path(output_dir or self.args.output_dir) / "rad_state.json"
            path.write_text(json.dumps({"version": 2, "first_token_count": self.first_token_count,
                                        "settings": self._rad_settings()}, indent=2), encoding="utf-8")

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        path = Path(resume_from_checkpoint) / "rad_state.json"
        if not path.is_file():
            raise ValueError("RAD resume requires rad_state.json; use student_model for an SFT initialization")
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("version") != 2:
            raise ValueError("RAD resume requires binary-reward checkpoint version 2; "
                             "CER/WER checkpoints cannot be resumed with a different objective")
        if state.get("settings") != self._rad_settings():
            raise ValueError("RAD checkpoint settings differ; restore the original RAD hyperparameters")
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        self.first_token_count = state["first_token_count"]


class _RADArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        # Applied after train_distil registers its shared options.
        self.set_defaults(student_model="nvidia/canary-180m-flash", output_dir="output/rad",
                          fp16=False, bf16=False, per_device_train_batch_size=1,
                          per_device_eval_batch_size=1, learning_rate=1e-6, warmup_steps=0)
        return super().parse_args(args, namespace)


def parse_args(argv=None):
    parser = _RADArgumentParser(description=__doc__)
    parser.add_argument("--rad_variant", choices=("rad", "simple"), default="rad")
    parser.add_argument("--rad_coefficient", type=float, default=0.1,
                        help="论文 lambda：加权 OPD 的整体系数，与 distil --lambda 不同")
    parser.add_argument("--initial_weight", type=float, default=0.0, help="论文 c，权重范围 [c-1,c+1]")
    parser.add_argument("--weight_learning_rate", type=float, default=None,
                        help="论文 gamma 的基数，自动乘 N_first/N；RAD 默认 10000，Simple 默认 3")
    parser.add_argument("--num_generations", type=int, default=4, help="每条音频的采样组大小，至少 2")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    args = parse_distil_args(argv, parser=parser)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("RAD 当前仅支持单进程，请勿使用多进程 torchrun")
    if args.fp16 or args.bf16 or args.use_compile or args.gradient_accumulation_steps != 1:
        parser.error("RAD 当前要求 fp16=False、bf16=False、use_compile=False、gradient_accumulation_steps=1")
    if args.timestamps or args.language is None or not args.student_model:
        parser.error("RAD 需要预训练 Canary student_model、明确的 language 和 timestamps=False")
    if args.num_generations < 2 or args.max_new_tokens < 1 or not 0 <= args.initial_weight <= 1:
        parser.error("要求 num_generations>=2、max_new_tokens>0、0<=initial_weight<=1")
    if not math.isfinite(args.rad_coefficient) or args.rad_coefficient <= 0:
        parser.error("rad_coefficient 必须为有限正数")
    if args.weight_learning_rate is None:
        args.weight_learning_rate = 1e4 if args.rad_variant == "rad" else 3.0
    if not math.isfinite(args.weight_learning_rate) or args.weight_learning_rate <= 0:
        parser.error("weight_learning_rate 必须为有限正数")
    return args


def main(argv=None):
    args = parse_args(argv)
    train_main(args=args, trainer_class=RADTrainer, trainer_kwargs={
        name: getattr(args, name) for name in ("rad_variant", "rad_coefficient", "initial_weight",
            "weight_learning_rate", "num_generations", "max_new_tokens")})


if __name__ == "__main__":
    main()
