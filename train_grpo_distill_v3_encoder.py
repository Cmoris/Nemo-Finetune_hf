import argparse
import copy
import functools
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm
from transformers import set_seed

import train_grpo_distill_v3
from model.qformer_policy import DecoderQFormerPolicy, QFormerPolicyConfig
from utils.canary_batch import CanaryCollator, to_device, student_inputs, audio_inputs
from utils.model_loader import load_pair
from canary import STUDENT, TEACHER
from train_grpo_distill_v1 import cpu_snapshot, restore_rng, rng_state
from train_grpo_distill_v3 import (
    QFormerDistillationTrainer, asr_autocast, build_data_loader, evaluate_wer,
    frozen_models, sample_training_batches)
from utils.utils import add_arguments, print_arguments


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add = functools.partial(add_arguments, argparser=parser)
    for name, default in [
        ("train_data", "dataset/train.json"), ("test_data", "dataset/test.json"),
        ("teacher_model", TEACHER), ("teacher_adapter", None),
        ("student_model", STUDENT), ("output_dir", "output/grpo_distill_v3_encoder"),
        ("language", "en"), ("task", "transcribe"), ("target_language", "en"), ("augment_config_path", None),
        ("resume_from_checkpoint", None), ("qformer_model", None),
        ("device", "cuda" if torch.cuda.is_available() else "cpu"),
    ]:
        add(name, type=str, default=default, help=name)
    parser.add_argument("--reward_data", required=True, help="Disjoint policy reward split")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader CPU workers; 0 loads in the main process")
    add("pin_memory", type=bool, default=True, help="Pin DataLoader memory on CUDA")
    for name, default in [
        ("num_generations", 4), ("num_iterations", 1000), ("inner_steps", 1),
        ("policy_update_steps", 4),
        ("reward_batches", 1), ("per_device_train_batch_size", 4),
        ("per_device_eval_batch_size", 4), ("eval_steps", 100), ("save_steps", 100),
        ("max_new_tokens", 128), ("student_d_model", 256),
        ("student_encoder_layers", 6), ("student_decoder_layers", 4),
        ("student_attention_heads", 4), ("student_ffn_dim", 1024), ("seed", 42),
        ("qformer_hidden_size", 256), ("qformer_layers", 2),
        ("qformer_heads", 4), ("qformer_ffn_dim", 1024),
        ("encoder_pool_stride", 10),
    ]:
        add(name, type=int, default=default, help=name)
    for name, default in [
        ("learning_rate", 1e-4), ("policy_learning_rate", 1e-4),
        ("projection_learning_rate", 1e-3), ("encoder_kd_coef", 1.0),
        ("sampling_temperature", 1.0),
        ("beta", 0.04), ("epsilon", 0.2), ("entropy_coef", 0.01),
        ("weight_decay", 0.0), ("max_grad_norm", 1.0),
        ("min_audio_len", 0.5), ("max_audio_len", 30.0), ("student_dropout", 0.1),
    ]:
        add(name, type=float, default=default, help=name)
    add("local_files_only", type=bool, default=False, help="Only load local ASR models")
    add("bf16", type=bool, default=False,
        help="bf16 frozen teacher encoder + bf16 autocast for Canary forwards/generation, "
             "TF32 matmul; FP32 master weights, losses, projection loss and Q-Former policy")
    parser.add_argument("--qformer_init_weight", type=float, default=0.5,
                        help="Initial Beta mean in (0,1), calibrated at sampling_temperature; "
                             "only used for a NEW policy, ignored when loading a checkpoint")
    args = parser.parse_args(argv)
    if not math.isfinite(args.qformer_init_weight) or not 0 < args.qformer_init_weight < 1:
        parser.error("qformer_init_weight must be finite and strictly between 0 and 1")
    if not math.isfinite(args.encoder_kd_coef) or args.encoder_kd_coef <= 0:
        parser.error("encoder_kd_coef must be finite and positive")
    positive_ints = (
        "num_iterations", "inner_steps", "policy_update_steps", "reward_batches",
        "per_device_train_batch_size", "per_device_eval_batch_size", "eval_steps",
        "save_steps", "max_new_tokens", "student_d_model", "student_encoder_layers",
        "student_decoder_layers", "student_attention_heads", "student_ffn_dim",
        "qformer_hidden_size", "qformer_layers", "qformer_heads", "qformer_ffn_dim",
        "encoder_pool_stride",
    )
    for name in positive_ints:
        if getattr(args, name) < 1:
            parser.error(f"{name} must be a positive integer")
    if args.num_generations < 2:
        parser.error("num_generations must be >= 2 for group-relative rewards")
    if args.num_workers < 0:
        parser.error("num_workers must be nonnegative")
    if args.qformer_hidden_size % args.qformer_heads:
        parser.error("qformer_hidden_size must be divisible by qformer_heads")
    if not 0 < args.epsilon < 1 or not 0 <= args.student_dropout < 1:
        parser.error("Require 0 < epsilon < 1 and 0 <= student_dropout < 1")
    if args.task not in ("transcribe", "translate"):
        parser.error("Flash supports transcription or speech translation")
    if args.qformer_model and args.resume_from_checkpoint:
        parser.error("Use qformer_model for initialization OR resume_from_checkpoint for resuming")
    paths = [Path(path).resolve() for path in
             (args.train_data, args.reward_data, args.test_data)]
    for index, path in enumerate(paths):
        for other in paths[index + 1:]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                parser.error("train_data, reward_data and test_data must be disjoint paths")
    return args


class EncoderKDStudent(nn.Module):
    """Canary student plus the trainable student->teacher encoder projection.

    Keeping both in one module lets deepcopy/state_dict/optimizer/frozen_models
    treat them as a single student in the look-ahead loop.
    """

    def __init__(self, model, teacher_dim):
        super().__init__()
        self.model = model
        student_dim = model.config.decoder_config.hidden_size
        self.projection = (nn.Linear(student_dim, teacher_dim)
                           if student_dim != teacher_dim else nn.Identity())


def pool_segments(hidden, stride):
    """[B, T, D] -> [B, T/stride, D] by non-overlapping average pooling."""
    return F.avg_pool1d(hidden.transpose(1, 2), stride, stride).transpose(1, 2)


def build_policy(args, student_config, teacher_config):
    frames = 30 * 100 // student_config.encoder_config.subsampling_factor + 1
    segments = math.ceil(frames / args.encoder_pool_stride)
    path = args.resume_from_checkpoint or args.qformer_model
    if path:
        policy = DecoderQFormerPolicy.from_pretrained(path)
        if (policy.config.student_dim != student_config.decoder_config.hidden_size
                or policy.config.teacher_dim != teacher_config.decoder_config.hidden_size):
            raise ValueError("Saved Q-Former widths do not match the ASR encoders")
        if policy.config.max_tokens != segments:
            raise ValueError("Saved Q-Former query count differs from encoder segments")
    else:
        policy = DecoderQFormerPolicy(QFormerPolicyConfig(
            student_dim=student_config.decoder_config.hidden_size, teacher_dim=teacher_config.decoder_config.hidden_size,
            max_tokens=segments,
            hidden_size=args.qformer_hidden_size, num_layers=args.qformer_layers,
            num_heads=args.qformer_heads, ffn_dim=args.qformer_ffn_dim,
        ))
        policy.initialize_output(args.qformer_init_weight, args.sampling_temperature)
    # Persist the effective architecture, not ignored CLI defaults when loading.
    args.qformer_hidden_size = policy.config.hidden_size
    args.qformer_layers = policy.config.num_layers
    args.qformer_heads = policy.config.num_heads
    args.qformer_ffn_dim = policy.config.ffn_dim
    return policy.to(args.device)


@torch.no_grad()
def collect_encoder_contexts(student, teacher_encoder, batches, stride):
    """Cache pooled encoder states on CPU and full teacher encoder targets on device.

    The teacher is frozen and the batches are fixed for the whole iteration,
    so its encoder output is computed ONCE and reused by every candidate.
    """
    contexts, teacher_targets = [], []
    device = next(student.parameters()).device
    with frozen_models(student, teacher_encoder):
        for batch in batches:
            audio = to_device(audio_inputs(batch), device)
            with asr_autocast(device):
                encoded = student.model.model.encoder(**audio)
                target = teacher_encoder(**audio)
            student_hidden = encoded.last_hidden_state
            teacher_hidden = target.last_hidden_state
            if student_hidden.shape[:2] != teacher_hidden.shape[:2]:
                raise ValueError("Student and teacher encoder time axes must match")
            mask = encoded.attention_mask.bool() & target.attention_mask.bool()
            lengths = mask.sum(-1)
            if (lengths == 0).any():
                raise ValueError("Empty encoder output")
            def pool(hidden):
                valid = mask.unsqueeze(-1)
                padding = (-mask.size(1)) % stride
                x = F.pad(hidden.float() * valid, (0, 0, 0, padding))
                count = F.pad(valid.float(), (0, 0, 0, padding)).unflatten(1, (-1, stride)).sum(2)
                return (x.unflatten(1, (-1, stride)).sum(2) / count.clamp_min(1)).cpu()
            contexts.append({"mask": mask[:, ::stride].cpu(), "student_hidden": pool(student_hidden),
                             "teacher_hidden": pool(teacher_hidden)})
            teacher_targets.append((teacher_hidden.float(), mask))
    return contexts, teacher_targets


def encoder_distillation_loss(logits, labels, student_hidden, projection, teacher_hidden,
                              weights, stride, coef):
    """CE + coef * mean_segments(w_s * MSE_s); returns (loss, ce, weighted_kd)."""
    batch_size, frames = student_hidden.shape[:2]
    if isinstance(teacher_hidden, tuple):
        teacher_hidden, valid = teacher_hidden
    else:
        valid = torch.ones_like(student_hidden[:, :, 0], dtype=torch.bool)
    if teacher_hidden.shape[:2] != (batch_size, frames):
        raise ValueError("Teacher encoder targets must be frame-aligned with the student")
    if weights.shape != (batch_size, math.ceil(frames / stride)):
        raise ValueError("KD strengths must have shape [batch, segments]")
    weights = weights.detach().float()
    if not torch.isfinite(weights).all() or ((weights < 0) | (weights > 1)).any():
        raise ValueError("KD strengths must be finite and in [0,1]")
    ce = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)
    distance = (projection(student_hidden.float()) - teacher_hidden.detach()).pow(2).mean(-1)
    frame_weights = weights.repeat_interleave(stride, 1)[:, :frames]
    kd = (frame_weights * distance)[valid].mean()
    return ce + coef * kd, ce.detach(), kd.detach()


def encoder_distill_steps(student, optimizer, batches, teacher_targets, weights,
                          stride, coef, max_grad_norm):
    if not batches or not len(batches) == len(weights) == len(teacher_targets):
        raise ValueError("Require one teacher target and weight tensor per training batch")
    student.train()
    device = next(student.parameters()).device
    stats = []
    for batch, targets, strengths in zip(batches, teacher_targets, weights):
        inputs = to_device(student_inputs(batch), device)
        optimizer.zero_grad(set_to_none=True)
        with asr_autocast(device):
            outputs = student.model(**inputs, use_cache=False, return_dict=True)
        loss, ce, kd = encoder_distillation_loss(
            outputs.logits, inputs["labels"], outputs.encoder_last_hidden_state,
            student.projection, targets, strengths.to(device), stride, coef)
        loss.backward()
        # error_if_nonfinite also rejects a non-finite loss, without a host sync per step.
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        stats.append(torch.stack([loss.detach(), ce, kd]))
    optimizer.zero_grad(set_to_none=True)
    loss, ce, kd = torch.stack(stats).mean(0).tolist()
    return loss, ce, kd


class EncoderQFormerDistillationTrainer(QFormerDistillationTrainer):
    """Reuses v3 sampling / GRPO policy update; swaps the KD target to the encoder."""

    def _student_optimizer(self, model):
        groups = [
            {"params": [p for p in model.model.parameters() if p.requires_grad],
             "lr": self.args.learning_rate},
            {"params": [p for p in model.projection.parameters() if p.requires_grad],
             "lr": self.args.projection_learning_rate},
        ]
        return torch.optim.AdamW([group for group in groups if group["params"]],
                                 weight_decay=self.args.weight_decay)

    def step(self, train_batches, score):
        """Look-ahead -> policy steps -> new policy means -> student encoder KD."""
        if not train_batches:
            raise ValueError("At least one training batch is required")
        cfg = self.args
        stride = cfg.encoder_pool_stride
        # The main student/optimizer are not mutated during look-ahead, so their
        # live on-device state is the baseline (no CPU round trip per iteration).
        baseline = self.student.state_dict()
        optimizer_baseline = self.optimizer.state_dict()

        trial = copy.deepcopy(self.student)
        trial_optimizer = self._student_optimizer(trial)
        with frozen_models(self.student, self.teacher):
            with torch.no_grad():
                before = float(score(self.student))
            if not math.isfinite(before):
                raise FloatingPointError("Non-finite baseline WER")
            contexts, teacher_targets = collect_encoder_contexts(
                self.student, self.teacher, train_batches, stride)
            actions, old_logps = self.sample_actions(contexts)
            trial_rng = rng_state()
            after_values, losses = [], []
            for index in range(cfg.num_generations):
                trial.load_state_dict(baseline)
                # deepcopy is required: load_state_dict would alias same-device tensors.
                trial_optimizer.load_state_dict(copy.deepcopy(optimizer_baseline))
                restore_rng(trial_rng)
                losses.append(encoder_distill_steps(
                    trial, trial_optimizer, train_batches, teacher_targets,
                    [weights[index] for weights in actions], stride,
                    cfg.encoder_kd_coef, cfg.max_grad_norm)[0])
                with torch.no_grad():
                    after = float(score(trial))
                if not math.isfinite(after):
                    raise FloatingPointError("Non-finite virtual student WER")
                after_values.append(after)
            del trial_optimizer, trial
            restore_rng(trial_rng)
            rewards = torch.tensor([value - before for value in after_values], dtype=torch.float32)
            # Identical rewards give zero advantage: skip KL/entropy-only drift.
            policy_skipped = bool(rewards.max() == rewards.min())
            policy_losses = [] if policy_skipped else [
                self.update_policy(contexts, actions, old_logps, rewards)
                for _ in range(cfg.policy_update_steps)]
            updated_weights = self.student_weights(contexts)
        best_index = min(range(cfg.num_generations), key=after_values.__getitem__)
        restore_rng(trial_rng)
        with frozen_models(self.policy):
            student_loss, student_ce, student_kd = encoder_distill_steps(
                self.student, self.optimizer, train_batches, teacher_targets,
                updated_weights, stride, cfg.encoder_kd_coef, cfg.max_grad_norm)
        del teacher_targets

        restore_rng(trial_rng)
        self.iteration += 1
        count = sum(context["mask"].sum().item() for context in contexts)
        mean_weights = [sum(weights[index][context["mask"]].sum().item()
                            for context, weights in zip(contexts, actions)) / count
                        for index in range(cfg.num_generations)]
        student_mean_weight = sum(weights[context["mask"]].sum().item()
                                  for context, weights in zip(contexts, updated_weights)) / count
        return dict(
            iteration=self.iteration, wer_before=before, wer_after=after_values,
            rewards=rewards.tolist(), best_lookahead_index=best_index,
            best_lookahead_wer=after_values[best_index],
            policy_loss=sum(policy_losses) / len(policy_losses) if policy_losses else None,
            policy_losses=policy_losses, policy_update_steps=len(policy_losses),
            policy_skipped=policy_skipped,
            distillation_losses=losses, student_loss=student_loss,
            student_ce=student_ce, student_encoder_kd=student_kd,
            sampled_mean_kd_weights=mean_weights, student_mean_kd_weight=student_mean_weight,
            student_weight_source="updated_policy_mean",
            student_update_weights=[weights.tolist() for weights in updated_weights],
            valid_policy_segments=count,
        )

    def save_checkpoint(self, directory, tokenizer):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.student.model.save_pretrained(directory)
        tokenizer.save_pretrained(directory)
        self.policy.save_pretrained(directory)
        torch.save(cpu_snapshot(self.student.projection.state_dict()),
                   directory / "encoder_kd_projection.pt")
        torch.save(dict(
            format_version=3, iteration=self.iteration, best_eval_wer=self.best_eval_wer,
            args=vars(self.args), policy_config=asdict(self.policy.config),
            reference_policy=cpu_snapshot(self.reference_policy.state_dict()),
            student_optimizer=cpu_snapshot(self.optimizer.state_dict()),
            policy_optimizer=cpu_snapshot(self.policy_optimizer.state_dict()),
            rng=rng_state(), data_rng=self.data_rng.get_state(),
        ), directory / "qformer_training_state.pt")

    def load_checkpoint(self, directory):
        # Canary weights come from build_student; args check rejects decoder-KD runs.
        super().load_checkpoint(directory)
        self.student.projection.load_state_dict(torch.load(
            Path(directory) / "encoder_kd_projection.pt", map_location="cpu", weights_only=True))


def main(argv=None):
    args = parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Q-Former strategy trials support single-process training only")
    train_grpo_distill_v3.BF16 = args.bf16  # asr_autocast/evaluate_wer read this flag.
    if args.bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)
    from utils.reader import CustomDataset
    flash_student, teacher, tokenizer, processor = load_pair(args)
    teacher_config = teacher.config
    # Only the encoder is a KD target: drop the teacher decoder before moving to device.
    teacher_encoder = teacher.model.encoder
    del teacher
    teacher_encoder.to(args.device)
    if args.bf16:
        teacher_encoder.to(torch.bfloat16)
    teacher_encoder.eval().requires_grad_(False)
    student = EncoderKDStudent(flash_student, teacher_config.decoder_config.hidden_size).to(args.device)
    policy = build_policy(args, flash_student.config, teacher_config)
    print_arguments(args)
    collator = CanaryCollator(tokenizer, target_language=args.target_language if args.task == "translate" else None)
    datasets = []
    for path, augment in ((args.train_data, args.augment_config_path),
                          (args.reward_data, None), (args.test_data, None)):
        dataset = CustomDataset(
            data_list_path=path, language=args.language,
            min_duration=args.min_audio_len, max_duration=args.max_audio_len,
            augment_config_path=augment)
        if not len(dataset):
            raise ValueError(f"Empty dataset after duration filtering: {path}")
        datasets.append(dataset)
    train_data, reward_data, eval_data = datasets
    trainer = EncoderQFormerDistillationTrainer(student, teacher_encoder, policy, args)
    if args.resume_from_checkpoint:
        trainer.load_checkpoint(args.resume_from_checkpoint)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loader_options = dict(num_workers=args.num_workers,
                          pin_memory=args.pin_memory and torch.device(args.device).type == "cuda")
    validation_loader = build_data_loader(
        eval_data, collator, batch_size=args.per_device_eval_batch_size,
        generator=torch.Generator().manual_seed(args.seed), **loader_options)

    print(f"Q-Former config: {asdict(policy.config)}")
    print(f"Encoder segments: {policy.config.max_tokens} x {args.encoder_pool_stride} frames")
    print(f"KD strength w in [0,1]: CE + {args.encoder_kd_coef}*mean(w*MSE(proj(s_enc), t_enc)); "
          "reward = WER_after - WER_before (minimize)")
    print(f"DataLoader workers: {args.num_workers}; pin_memory: {loader_options['pin_memory']}")
    with tqdm(total=args.num_iterations, initial=trainer.iteration,
              desc="GRPO encoder distillation", unit="iter", dynamic_ncols=True) as progress:
        for _ in range(trainer.iteration, args.num_iterations):
            train_batches = sample_training_batches(
                train_data, collator, trainer.data_rng, args.inner_steps,
                args.per_device_train_batch_size, **loader_options)
            probes = sample_training_batches(
                reward_data, collator, trainer.data_rng, args.reward_batches,
                args.per_device_eval_batch_size, **loader_options)
            metrics = trainer.step(train_batches, lambda model: evaluate_wer(
                model.model, probes, tokenizer, args.max_new_tokens, None))
            if trainer.iteration % args.eval_steps == 0 or trainer.iteration == args.num_iterations:
                metrics["eval_wer"] = evaluate_wer(
                    student.model, validation_loader, tokenizer, args.max_new_tokens,
                    None)
                if metrics["eval_wer"] < trainer.best_eval_wer:
                    trainer.best_eval_wer = metrics["eval_wer"]
                    trainer.save_checkpoint(output / "checkpoint-best", tokenizer)
            with (output / "qformer_metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            if trainer.iteration % args.save_steps == 0:
                trainer.save_checkpoint(output / f"checkpoint-{trainer.iteration}", tokenizer)
            postfix = dict(
                ce=f"{metrics['student_ce']:.4f}",
                enc_kd=f"{metrics['student_encoder_kd']:.4f}",
                policy=("skip" if metrics["policy_loss"] is None
                        else f"{metrics['policy_loss']:.4f}"),
                lookahead_wer=f"{metrics['wer_before']:.4f}->{metrics['best_lookahead_wer']:.4f}",
                kd_weight=f"{metrics['student_mean_kd_weight']:.3f}",
            )
            if math.isfinite(trainer.best_eval_wer):
                postfix["best_eval_wer"] = f"{trainer.best_eval_wer:.4f}"
            progress.set_postfix(postfix, refresh=False)
            progress.update(1)
    trainer.save_checkpoint(output / "checkpoint-final", tokenizer)


if __name__ == "__main__":
    main()
