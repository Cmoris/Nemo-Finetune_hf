import argparse
import copy
from contextlib import contextmanager
from dataclasses import asdict
import functools
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributions import kl_divergence
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm
from transformers import set_seed
from utils.canary_batch import CanaryCollator, align_teacher, student_inputs, to_device, teacher_difficulty

from model.qformer_policy import DecoderQFormerPolicy, QFormerPolicyConfig
from train_distil import TextBridge
from utils.model_loader import load_pair
from canary import STUDENT, TEACHER
from train_grpo_distill_v1 import transcripts, corpus_wer, cpu_snapshot, restore_rng, rng_state
from utils.utils import add_arguments, print_arguments


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add = functools.partial(add_arguments, argparser=parser)
    for name, default in [
        ("train_data", "dataset/train.json"), ("test_data", "dataset/test.json"),
        ("teacher_model", TEACHER), ("teacher_adapter", None),
        ("student_model", STUDENT), ("output_dir", "output/grpo_distill_v3"),
        ("language", "en"), ("task", "transcribe"), ("target_language", "en"), ("augment_config_path", None),
        ("resume_from_checkpoint", None), ("qformer_model", None),
        ("device", "cuda" if torch.cuda.is_available() else "cpu"),
    ]:
        add(name, type=str, default=default, help=name)
    parser.add_argument("--reward_data", required=True, help="Disjoint policy reward split")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader CPU workers; 0 loads in the main process")
    add("pin_memory", type=bool, default=True, help="Pin DataLoader memory on CUDA")
    parser.add_argument("--max_tokens", "--max_token", type=int, default=None,
                        help="Q-Former query count; default: shared decoder capacity")
    for name, default in [
        ("num_generations", 4), ("num_iterations", 1000), ("inner_steps", 1),
        ("policy_update_steps", 4),
        ("reward_batches", 1), ("per_device_train_batch_size", 4),
        ("per_device_eval_batch_size", 4), ("eval_steps", 100), ("save_steps", 100),
        ("max_new_tokens", 128), ("student_d_model", 256),
        ("student_encoder_layers", 6), ("student_decoder_layers", 4),
        ("student_attention_heads", 4), ("student_ffn_dim", 1024), ("seed", 42),
        ("qformer_hidden_size", 256), ("qformer_layers", 2),
        ("qformer_heads", 4), ("qformer_ffn_dim", 1024), ("warmup_steps", 50),
    ]:
        add(name, type=int, default=default, help=name)
    for name, default in [
        ("learning_rate", 1e-4), ("policy_learning_rate", 1e-4),
        ("temperature", 1.5), ("sampling_temperature", 1.0),
        ("beta", 0.04), ("epsilon", 0.2), ("entropy_coef", 0.01),
        ("weight_decay", 0.0), ("max_grad_norm", 1.0),
        ("min_audio_len", 0.5), ("max_audio_len", 30.0), ("student_dropout", 0.1),
    ]:
        add(name, type=float, default=default, help=name)
    add("local_files_only", type=bool, default=False, help="Only load local ASR models")
    add("bf16", type=bool, default=False,
        help="bf16 frozen teacher + bf16 autocast for ASR forwards/generation, TF32 matmul; "
             "FP32 master weights, losses and Q-Former policy")
    parser.add_argument("--qformer_init_weight", type=float, default=0.5,
                        help="Initial Beta mean in (0,1), calibrated at sampling_temperature; "
                             "only used for a NEW policy, ignored when loading a checkpoint")
    args = parser.parse_args(argv)
    if not math.isfinite(args.qformer_init_weight) or not 0 < args.qformer_init_weight < 1:
        parser.error("qformer_init_weight must be finite and strictly between 0 and 1")
    positive_ints = (
        "num_iterations", "inner_steps", "policy_update_steps", "reward_batches", "per_device_train_batch_size",
        "per_device_eval_batch_size", "eval_steps", "save_steps", "max_new_tokens",
        "student_d_model", "student_encoder_layers", "student_decoder_layers",
        "student_attention_heads", "student_ffn_dim", "qformer_hidden_size",
        "qformer_layers", "qformer_heads", "qformer_ffn_dim",
    )
    for name in positive_ints:
        if getattr(args, name) < 1:
            parser.error(f"{name} must be a positive integer")
    if args.num_generations < 2:
        parser.error("num_generations must be >= 2 for group-relative rewards")
    if args.num_workers < 0:
        parser.error("num_workers must be nonnegative")
    if args.warmup_steps < 0:
        parser.error("warmup_steps must be nonnegative")
    if args.max_tokens is not None and args.max_tokens <= 0:
        parser.error("max_tokens must be positive")
    values = (args.beta, args.epsilon, args.entropy_coef, args.temperature, args.sampling_temperature,
              args.learning_rate, args.policy_learning_rate, args.weight_decay, args.max_grad_norm)
    if not all(math.isfinite(v) for v in values) or min(args.temperature, args.sampling_temperature) <= 0:
        parser.error("Learning and sampling settings must be finite with positive temperatures")
    if args.qformer_hidden_size % args.qformer_heads:
        parser.error("qformer_hidden_size must be divisible by qformer_heads")
    if not 0 < args.epsilon < 1 or not 0 <= args.student_dropout < 1:
        parser.error("Require 0 < epsilon < 1 and 0 <= student_dropout < 1")
    if args.task not in ("transcribe", "translate"):
        parser.error("Unknown speech task")
    if args.qformer_model and args.resume_from_checkpoint:
        parser.error("Use qformer_model for initialization OR resume_from_checkpoint for resuming")
    paths = [Path(path).resolve() for path in
             (args.train_data, args.reward_data, args.test_data)]
    for index, path in enumerate(paths):
        for other in paths[index + 1:]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                parser.error("train_data, reward_data and test_data must be disjoint paths")
    return args


BF16 = False  # Set from --bf16 in main().


def asr_autocast(device):
    """bf16 autocast for Canary forwards only; never wraps losses or the policy."""
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=BF16)


def dist_info():
    """(rank, world_size); (0, 1) without an initialized process group."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def all_reduce_sum(values, device):
    """Sum a list of Python numbers over ranks."""
    if dist_info()[1] == 1:
        return [float(value) for value in values]
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor)
    return tensor.tolist()


def all_reduce_gradients(parameters, bucket_numel=1 << 24):
    """Sum gradients over ranks in flat buckets; replicas get identical grads."""
    if dist_info()[1] == 1:
        return
    grads = [p.grad for p in parameters if p.grad is not None]
    start = 0
    while start < len(grads):
        end, size = start, 0
        while end < len(grads) and (end == start or size + grads[end].numel() <= bucket_numel):
            size += grads[end].numel()
            end += 1
        bucket = grads[start:end]
        flat = torch.cat([grad.reshape(-1) for grad in bucket])
        dist.all_reduce(flat)
        offset = 0
        for grad in bucket:
            grad.copy_(flat[offset:offset + grad.numel()].view_as(grad))
            offset += grad.numel()
        start = end


def broadcast_module(module):
    """Copy rank 0 parameters/buffers to all ranks."""
    if dist_info()[1] > 1:
        for tensor in module.state_dict().values():
            dist.broadcast(tensor, 0)


def build_data_loader(dataset, collator, *, batch_size=1, batch_sampler=None,
                      num_workers=0, pin_memory=False, generator=None,
                      persistent_workers=False):
    """Use spawn because the parent may already have initialized CUDA.

    A dedicated generator keeps DataLoader base seeds out of model/dropout RNG.
    """
    options = dict(
        collate_fn=collator, num_workers=num_workers, pin_memory=pin_memory,
        generator=generator if generator is not None else torch.Generator().manual_seed(0),
    )
    if num_workers:
        options["multiprocessing_context"] = "spawn"
        options["persistent_workers"] = persistent_workers
    if batch_sampler is not None:
        options["batch_sampler"] = batch_sampler
    else:
        options["batch_size"] = batch_size
    return DataLoader(dataset, **options)


def sample_training_batches(dataset, collator, generator, count, batch_size,
                            *, num_workers=0, pin_memory=False, rank=0, world_size=1):
    """Load fixed replacement-sampled batches for look-ahead and real KD.

    Precompute indices with the saved data RNG, preserving the original sampling
    sequence. Clone its state for worker seeds so loading cannot advance either
    the sampler RNG or the model RNG. Collation pads each full batch.
    This helper is also used for reward batches. Every rank draws the same
    batch_size*world_size global indices and keeps its rank::world_size shard.
    """
    if min(count, batch_size) < 1:
        raise ValueError("Batch count and batch size must be positive")
    if not len(dataset):
        raise ValueError("Cannot sample an empty training dataset")
    worker_generator = torch.Generator().set_state(generator.get_state())
    batch_indices = []
    for _ in range(count):
        batch_indices.append(torch.randint(
            len(dataset), (batch_size * world_size,), generator=generator
        )[rank::world_size].tolist())
    return list(build_data_loader(
        dataset, collator, batch_sampler=batch_indices, num_workers=num_workers,
        pin_memory=pin_memory, generator=worker_generator))


def draw_iteration_indices(generator, specs, rank=0, world_size=1):
    """One iteration's batch indices per (dataset_len, count, batch_size) spec,
    drawn in spec order: the same sequence as sample_training_batches."""
    return [[torch.randint(size, (batch_size * world_size,), generator=generator)
             [rank::world_size].tolist() for _ in range(count)]
            for size, count, batch_size in specs]


class ReplayBatchSampler:
    """Infinite batch sampler replaying the shared data RNG from a saved state.

    Every loader replays ALL specs per iteration and yields only its own part,
    so indices depend only on the start state, not on prefetch order. The main
    loop advances the real data RNG by one iteration per step, keeping the
    checkpointed state exact; resume rebuilds the loaders from that state.
    """

    def __init__(self, generator, specs, part, rank=0, world_size=1):
        self.state = generator.get_state()
        self.specs, self.part, self.rank, self.world_size = specs, part, rank, world_size

    def __iter__(self):
        generator = torch.Generator().set_state(self.state)
        while True:
            yield from draw_iteration_indices(
                generator, self.specs, self.rank, self.world_size)[self.part]


def build_policy(args, student_config, teacher_config, policy_class=None, policy_config=None):
    policy_class = policy_class or DecoderQFormerPolicy
    policy_config = policy_config or QFormerPolicyConfig
    path = args.resume_from_checkpoint or args.qformer_model
    capacity = min(student_config.decoder_config.max_position_embeddings, teacher_config.decoder_config.max_position_embeddings)
    if path:
        policy = policy_class.from_pretrained(path)
        if (policy.config.student_dim != student_config.decoder_config.hidden_size
                or policy.config.teacher_dim != teacher_config.decoder_config.hidden_size):
            raise ValueError("Saved Q-Former decoder widths do not match the ASR models")
        if args.max_tokens is not None and args.max_tokens != policy.config.max_tokens:
            raise ValueError("max_tokens differs from saved Q-Former query count")
    else:
        policy = policy_class(policy_config(
            student_dim=student_config.decoder_config.hidden_size, teacher_dim=teacher_config.decoder_config.hidden_size,
            max_tokens=capacity if args.max_tokens is None else args.max_tokens,
            hidden_size=args.qformer_hidden_size, num_layers=args.qformer_layers,
            num_heads=args.qformer_heads, ffn_dim=args.qformer_ffn_dim,
        ))
        policy.initialize_output(args.qformer_init_weight, args.sampling_temperature)
    if policy.config.max_tokens > capacity:
        raise ValueError("Q-Former max_tokens exceeds ASR decoder capacity")
    args.max_tokens = policy.config.max_tokens
    # Persist the effective architecture, not ignored CLI defaults when loading.
    args.qformer_hidden_size = policy.config.hidden_size
    args.qformer_layers = policy.config.num_layers
    args.qformer_heads = policy.config.num_heads
    args.qformer_ffn_dim = policy.config.ffn_dim
    return policy.to(args.device)


@torch.no_grad()
def evaluate_wer(student, batches, processor, max_new_tokens, prefix_tokens=None):
    references, hypotheses = [], []
    with frozen_models(student), asr_autocast(next(student.parameters()).device):
        for batch in batches:
            refs, hyps = transcripts(student, batch, processor, max_new_tokens)
            references.extend(refs)
            hypotheses.extend(hyps)
    if dist_info()[1] > 1:
        gathered = [None] * dist_info()[1]
        dist.all_gather_object(gathered, (references, hypotheses))
        references = [text for refs, _ in gathered for text in refs]
        hypotheses = [text for _, hyps in gathered for text in hyps]
    return corpus_wer(references, hypotheses)


@contextmanager
def frozen_models(*models):
    """Temporarily freeze parameters/eval mode, retaining intentional freezes."""
    states = [(model.training, [p.requires_grad for p in model.parameters()]) for model in models]
    try:
        for model in models:
            model.eval().requires_grad_(False)
        yield
    finally:
        for model, (training, flags) in zip(models, states):
            model.train(training)
            for parameter, flag in zip(model.parameters(), flags):
                parameter.requires_grad_(flag)


def decoder_forward(model, inputs):
    with asr_autocast(model.device):
        output = model(**inputs, use_cache=False, output_hidden_states=True)
    return output.decoder_hidden_states[-1], output.logits


@torch.no_grad()
def collect_policy_contexts(student, teacher, batches, max_tokens, temperature, *, difficulty=False):
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    contexts, teacher_targets = [], []
    device = next(student.parameters()).device
    with frozen_models(student, teacher):
        for batch in batches:
            inputs = to_device(batch, device)
            labels = inputs["labels"]
            if not 0 < labels.size(1) <= max_tokens:
                raise ValueError("Increase --max_tokens to fit the longest Canary decoder sequence")
            mask = labels.ne(-100)
            alignment = inputs["positions"]
            valid = torch.zeros_like(mask)
            valid[alignment[:, 0], alignment[:, 1]] = True
            sh, _ = decoder_forward(student, student_inputs(inputs))
            del _
            with asr_autocast(device):
                output = teacher(**inputs["teacher"], output_hidden_states=True, use_cache=False)
            th = align_teacher(output.decoder_hidden_states[-1], inputs)
            context = dict(mask=valid.cpu(), student_hidden=sh.float().cpu(), teacher_hidden=th.float().cpu())
            if difficulty:
                context["teacher_loss"] = teacher_difficulty(output, inputs).cpu()
            bridge = teacher.text_bridge
            targets = bridge.project(output.logits[alignment[:, 0], alignment[:, 2]], bridge.teacher, temperature)
            teacher_targets.append((targets, alignment, bridge))
            contexts.append(context)
            del output, th, sh
    return contexts, teacher_targets


def token_distillation_loss(student_logits, teacher_targets, labels, weights, temperature):
    """(1-w)*CE + w * forward KL on valid tokens.

    teacher_targets are precomputed softmax(teacher_logits[mask]/T), [valid, V].
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if student_logits.shape[:2] != labels.shape:
        raise ValueError("Student logits and labels must be token-aligned")
    if weights.shape not in (labels.shape, (labels.size(0), 1)):
        raise ValueError("KD strengths must have the same shape as labels")
    mask = labels.ne(-100)
    if not mask.any():
        raise ValueError("A distillation batch has no supervised tokens")
    if not torch.isfinite(weights).all() or ((weights < 0) | (weights > 1)).any():
        raise ValueError("KD strengths must be finite and in [0,1]")
    if weights.shape[1] == 1:
        weights = weights.expand_as(labels)
    if torch.is_tensor(teacher_targets) and teacher_targets.ndim == 3:
        if teacher_targets.shape != student_logits.shape:
            raise ValueError("For different vocabularies provide a Canary TextBridge target")
        teacher_targets = F.softmax(teacher_targets[mask].detach().float() / temperature, dim=-1)
    student = student_logits[mask].float()
    ce = F.cross_entropy(student, labels[mask], reduction="none")
    if isinstance(teacher_targets, tuple):
        targets, positions, bridge = teacher_targets
        rows, ids, _ = positions.unbind(1)
        grouped = bridge.project(student_logits[rows, ids], bridge.student, temperature)
        kl = F.kl_div(grouped.clamp_min(1e-30).log(), targets, reduction="none").sum(-1) * temperature ** 2
        # Keep full CE supervision between common segment boundaries.
        loss = ce.new_zeros(labels.shape)
        loss[mask] = ce
        w = weights.detach()[rows, ids].float()
        loss[rows, ids] = (1 - w) * loss[rows, ids] + w * kl
        return loss[mask].mean()
    if teacher_targets.shape != student.shape:
        raise ValueError("Expected aligned teacher probabilities")
    kd = F.kl_div(F.log_softmax(student / temperature, dim=-1), teacher_targets.detach(),
                  reduction="none").sum(-1) * temperature ** 2
    return ((1 - weights.detach()[mask]) * ce + weights.detach()[mask] * kd).mean()


def token_distill_steps(student, optimizer, batches, teacher_targets, weights,
                        temperature, max_grad_norm):
    if not batches or not len(batches) == len(weights) == len(teacher_targets):
        raise ValueError("Require one teacher target and token-weight tensor per training batch")
    student.train()
    device = next(student.parameters()).device
    parameters = [p for p in student.parameters() if p.requires_grad]
    losses = []
    for batch, targets, strengths in zip(batches, teacher_targets, weights):
        inputs = to_device(student_inputs(batch), device)
        optimizer.zero_grad(set_to_none=True)
        with asr_autocast(device):
            logits = student(**inputs, use_cache=False, return_dict=True).logits
        loss = token_distillation_loss(
            logits, targets, inputs["labels"], strengths.to(device), temperature)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite token distillation loss")
        # Local token mean * local/global tokens, summed over ranks = global mean.
        local_tokens = inputs["labels"].ne(-100).sum().item()
        scale = local_tokens / all_reduce_sum([local_tokens], device)[0]
        (loss * scale).backward()
        all_reduce_gradients(parameters)
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        losses.append(all_reduce_sum([loss.detach().item() * scale], device)[0])
    optimizer.zero_grad(set_to_none=True)
    return sum(losses) / len(losses)


def token_grpo_loss(distribution, actions, old_logps, rewards, reference, mask,
                    beta=0.04, epsilon=0.2, entropy_coef=0.01):
    """Factorized token ratios [G,B,L], shared WER advantage per complete trial.

    Reduce over valid tokens, NOT a product of hundreds of token densities.
    Padding has no policy gradient. Reference KL is exact Beta KL on the same
    baseline context, to the frozen initial (possibly pretrained) Q-Former.
    """
    if actions.ndim == 3 and actions.shape[2] == 1 and mask.shape[1] != 1:
        mask = mask.any(1, keepdim=True)
    if actions.ndim != 3 or actions.shape[1:] != mask.shape or actions.shape != old_logps.shape:
        raise ValueError("actions/old_logps must have shape [generations, batch, tokens]")
    if rewards.shape != (actions.shape[0],) or actions.shape[0] < 2 or not mask.any():
        raise ValueError("Need >=2 rewards and at least one valid token")
    advantages = (rewards.mean() - rewards) / (rewards.std(unbiased=False) + 1e-4)
    ratio = (distribution.log_prob(actions.detach()) - old_logps.detach()).exp()
    advantage = advantages.detach()[:, None, None]
    objective = torch.minimum(ratio * advantage,
                              ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
    policy_loss = -objective[:, mask].mean()
    kl = kl_divergence(distribution, reference)[mask].mean()
    entropy = distribution.entropy()[mask].mean()
    return policy_loss + beta * kl - entropy_coef * entropy


class QFormerDistillationTrainer:
    def __init__(self, student, teacher, policy, args):
        self.student = student
        self.teacher = teacher.eval().requires_grad_(False)
        self.policy = policy
        self.reference_policy = copy.deepcopy(policy).eval().requires_grad_(False)
        self.args = args
        self.optimizer = self._student_optimizer(student)
        self.policy_optimizer = torch.optim.AdamW(
            policy.parameters(), lr=args.policy_learning_rate, weight_decay=0.0)
        self.iteration = 0
        self.best_eval_wer = float("inf")
        self.data_rng = torch.Generator().manual_seed(args.seed)

    def _student_optimizer(self, model):
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=self.args.learning_rate, weight_decay=self.args.weight_decay)

    def apply_lr_schedule(self):
        """Student LR for this iteration: HF-style linear warmup then linear decay
        to 0 at num_iterations. Derived from the iteration alone, so resume needs
        no scheduler state. Virtual students copy it via the optimizer state_dict.
        The policy learning rate stays constant."""
        step, total, warmup = self.iteration, self.args.num_iterations, self.args.warmup_steps
        if step < warmup:
            factor = step / warmup
        else:
            factor = max(0.0, (total - step) / max(1, total - warmup))
        lr = self.args.learning_rate * factor
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _distribution(self, policy, context):
        device = next(policy.parameters()).device
        return policy(**{key: value.to(device) for key, value in context.items()},
                      sampling_temperature=self.args.sampling_temperature)

    @torch.no_grad()
    def sample_actions(self, contexts):
        self.policy.eval()  # Deterministic policy features for old/new log densities.
        actions, old_logps = [], []
        for context in contexts:

            distribution = self._distribution(self.policy, context)
            # Clamp only for floating-point safety; all sampled actions are
            # detached, and the exact same values are used for KD/log-density.
            weights = distribution.sample((self.args.num_generations,)).clamp(1e-6, 1 - 1e-6)
            actions.append(weights.cpu())
            old_logps.append(distribution.log_prob(weights).cpu())
        return actions, old_logps

    @torch.no_grad()
    def student_weights(self, contexts):
        """Fresh post-update policy means, detached from actual student KD.

        The main student is still at the baseline, so cached contexts remain
        valid. Only look-ahead explores sampled actions; real KD uses the mean.
        """
        self.policy.eval()
        return [self._distribution(self.policy, context).mean.detach().cpu()
                for context in contexts]

    def action_mask(self, context):
        return context["mask"]

    def update_policy(self, contexts, actions, old_logps, rewards):
        """One optimizer step; callers keep rollout log densities fixed."""
        self.policy.eval()  # eval() does not disable gradients.
        self.policy_optimizer.zero_grad(set_to_none=True)
        device = next(self.policy.parameters()).device
        rewards = rewards.to(device)
        token_count = all_reduce_sum(
            [sum(self.action_mask(context).sum().item() for context in contexts)], device)[0]
        total_loss = 0.0
        # Recompute one context at a time, retaining no ASR or all-batch graph.
        for context, weights, old in zip(contexts, actions, old_logps):
            distribution = self._distribution(self.policy, context)
            with torch.no_grad():
                reference = self._distribution(self.reference_policy, context)
            mask = self.action_mask(context).to(device)
            loss = token_grpo_loss(
                distribution, weights.to(device), old.to(device), rewards, reference, mask,
                self.args.beta, self.args.epsilon, self.args.entropy_coef,
            ) * (mask.sum().item() / token_count)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Q-Former GRPO loss")
            loss.backward()
            total_loss += loss.detach().item()
        all_reduce_gradients(list(self.policy.parameters()))
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.args.max_grad_norm,
                                       error_if_nonfinite=True)
        self.policy_optimizer.step()
        self.policy_optimizer.zero_grad(set_to_none=True)
        return all_reduce_sum([total_loss], device)[0]

    def collect(self, batches):
        return collect_policy_contexts(self.student, self.teacher, batches, self.policy.config.max_tokens,
                                       self.args.temperature)

    def choose_update(self, contexts, actions, winner):
        return self.student_weights(contexts)

    def update_student(self, batches, targets, weights):
        with frozen_models(self.policy):
            return token_distill_steps(self.student, self.optimizer, batches, targets, weights,
                                      self.args.temperature, self.args.max_grad_norm)

    def step(self, train_batches, score):
        # Roll back the trainable policy and all RNGs on any failed virtual trial.
        state = cpu_snapshot(self.policy.state_dict())
        optimizer = cpu_snapshot(self.policy_optimizer.state_dict())
        rng = rng_state()
        try:
            return self._lookahead(train_batches, score)
        except Exception:
            self.policy.load_state_dict(state)
            self.policy_optimizer.load_state_dict(optimizer)
            self.policy_optimizer.zero_grad(set_to_none=True)
            restore_rng(rng)
            raise

    def _lookahead(self, train_batches, score):
        """Look-ahead -> multiple policy steps -> new policy means -> student KD."""
        if not train_batches:
            raise ValueError("At least one training batch is required")
        cfg = self.args
        learning_rate = self.apply_lr_schedule()
        # The main student/optimizer are not mutated during look-ahead, so their live
        # (on-device) state is the baseline: no CPU round trip, no extra copy.
        # Each candidate copies it in on device (load_state_dict / deepcopy).
        baseline = self.student.state_dict()
        optimizer_baseline = self.optimizer.state_dict()
        trial_rng = None

        # Copy before freezing: the virtual student's original trainable
        # flags must match the main optimizer (including fixed positions).
        trial = copy.deepcopy(self.student)
        trial_optimizer = self._student_optimizer(trial)
        with frozen_models(self.student, self.teacher):
            with torch.no_grad():
                before = float(score(self.student))
            if not math.isfinite(before):
                raise FloatingPointError("Non-finite baseline WER")
            contexts, teacher_targets = self.collect(train_batches)
            actions, old_logps = self.sample_actions(contexts)
            trial_rng = rng_state()
            after_values, losses = [], []
            for index in range(cfg.num_generations):
                trial.load_state_dict(baseline)
                trial_optimizer.load_state_dict(copy.deepcopy(optimizer_baseline))
                restore_rng(trial_rng)
                losses.append(token_distill_steps(
                    trial, trial_optimizer, train_batches, teacher_targets,
                    [weights[index] for weights in actions], cfg.temperature, cfg.max_grad_norm))
                with torch.no_grad():
                    after = float(score(trial))
                if not math.isfinite(after):
                    raise FloatingPointError("Non-finite virtual student WER")
                after_values.append(after)
            # Release the sole virtual student BEFORE policy backprop and
            # actual KD. The main student has never been mutated here.
            del trial_optimizer, trial
            restore_rng(trial_rng)
            rewards = torch.tensor([value - before for value in after_values], dtype=torch.float32)
            # Identical rewards give zero advantage: the update would only follow
            # KL/entropy (plus AdamW momentum), drifting without any WER signal.
            policy_skipped = bool(rewards.max() == rewards.min())
            # Collect once, optimize K times. Never replace old_logps with the
            # updated policy's densities: clipping needs the rollout policy.
            policy_losses = [] if policy_skipped else [
                self.update_policy(contexts, actions, old_logps, rewards)
                for _ in range(cfg.policy_update_steps)]
            updated_weights = self.choose_update(contexts, actions, min(range(cfg.num_generations), key=after_values.__getitem__))
        best_index = min(range(cfg.num_generations), key=after_values.__getitem__)
        restore_rng(trial_rng)
        student_loss = self.update_student(train_batches, teacher_targets, updated_weights)
        del teacher_targets

        # Candidate count/order and dropout must not affect subsequent data RNG.
        restore_rng(trial_rng)
        self.iteration += 1
        count, mean_weights, student_mean_weight = self.weight_stats(
            contexts, actions, updated_weights)
        return dict(
            iteration=self.iteration, wer_before=before, wer_after=after_values,
            rewards=rewards.tolist(), best_lookahead_index=best_index,
            best_lookahead_wer=after_values[best_index],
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

    def weight_stats(self, contexts, actions, updated_weights):
        """Global (all ranks) valid-token count and mean sampled/student weights."""
        generations = self.args.num_generations
        sums = all_reduce_sum(
            [sum(weights[index].expand_as(context["mask"])[context["mask"]].sum().item()
                 for context, weights in zip(contexts, actions))
             for index in range(generations)]
            + [sum(weights.expand_as(context["mask"])[context["mask"]].sum().item()
                   for context, weights in zip(contexts, updated_weights)),
               sum(context["mask"].sum().item() for context in contexts)],
            next(self.student.parameters()).device)
        count = sums[-1]
        return count, [value / count for value in sums[:generations]], sums[generations] / count

    def save_checkpoint(self, directory, processor):
        """Collective: call on ALL ranks; rank 0 writes."""
        rank, world_size = dist_info()
        rank_rngs = [rng_state()]
        if world_size > 1:
            rank_rngs = [None] * world_size
            dist.all_gather_object(rank_rngs, rng_state())
        if rank == 0:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            self.student.save_pretrained(directory)
            processor.save_pretrained(directory)
            self.policy.save_pretrained(directory)
            torch.save(dict(
                format_version=3, iteration=self.iteration, best_eval_wer=self.best_eval_wer,
                args=vars(self.args), policy_config=asdict(self.policy.config),
                reference_policy=cpu_snapshot(self.reference_policy.state_dict()),
                student_optimizer=cpu_snapshot(self.optimizer.state_dict()),
                policy_optimizer=cpu_snapshot(self.policy_optimizer.state_dict()),
                rng=rank_rngs[0], rank_rngs=rank_rngs, world_size=world_size,
                data_rng=self.data_rng.get_state(),
            ), directory / "qformer_training_state.pt")
        if world_size > 1:
            dist.barrier()

    def load_checkpoint(self, directory):
        # build_student restores the student weights/config/processor first.
        state = torch.load(Path(directory) / "qformer_training_state.pt",
                           map_location="cpu", weights_only=True)
        if state.get("format_version") != 3:
            raise ValueError("Full resume requires a v3 look-ahead training checkpoint; "
                             "use --qformer_model and --student_model to initialize "
                             "a new run from older checkpoints")
        rank, world_size = dist_info()
        if state.get("world_size", 1) != world_size:
            raise ValueError("Resume requires the same number of GPUs as the checkpoint")
        mutable = {"num_iterations", "output_dir", "resume_from_checkpoint", "student_model",
                   "qformer_model", "device", "local_files_only", "eval_steps", "save_steps",
                   "bf16", "warmup_steps", "reward_batches"}
        saved_args = dict(state["args"])
        # Migrate the removed multiplier to the actual forward batch size.
        saved_args["per_device_train_batch_size"] *= saved_args.pop("batches_per_forward", 1)
        defaults = {"num_workers": 0, "pin_memory": True, "qformer_init_weight": 0.5}
        for name, value in vars(self.args).items():
            saved_value = saved_args.get(name, defaults.get(name))
            if name not in mutable and saved_value != value:
                raise ValueError(f"Resume argument differs from checkpoint: {name} "
                                 f"(checkpoint {saved_value!r}, now {value!r})")
        if state["policy_config"] != asdict(self.policy.config):
            raise ValueError("Cannot change Q-Former architecture on resume")
        policy = type(self.policy).from_pretrained(directory)
        self.policy.load_state_dict(policy.state_dict())
        self.reference_policy.load_state_dict(state["reference_policy"])
        self.optimizer.load_state_dict(state["student_optimizer"])
        self.policy_optimizer.load_state_dict(state["policy_optimizer"])
        self.iteration = state["iteration"]
        self.best_eval_wer = state["best_eval_wer"]
        self.data_rng.set_state(state["data_rng"])
        restore_rng(state.get("rank_rngs", [state["rng"]])[rank])


def main(argv=None, *, args=None, trainer_class=None, policy_class=None, policy_config=None):
    args = args or parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.device(args.device).type == "cuda":
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
        dist.init_process_group("nccl" if torch.device(args.device).type == "cuda" else "gloo")
    rank, world_size = dist_info()
    log = print if rank == 0 else (lambda *_, **__: None)
    global BF16
    BF16 = args.bf16
    if args.bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # Same seed everywhere: identical model init (also broadcast below).
    set_seed(args.seed)
    from utils.reader import CustomDataset
    student, teacher, tokenizer, processor = load_pair(args)
    if args.max_new_tokens + 9 > student.config.decoder_config.max_position_embeddings:
        raise ValueError("max_new_tokens exceeds Flash decoder capacity")
    teacher.config.use_cache = False
    # Frozen, forward-only: bf16 weights are safe and halve its memory.
    teacher.to(args.device)
    if args.bf16:
        teacher.to(torch.bfloat16)
    teacher.eval().requires_grad_(False)
    student.to(args.device)
    if trainer_class and hasattr(trainer_class, "create_policy"):
        policy = trainer_class.create_policy(args, student.config, teacher.config)
    else:
        policy = build_policy(args, student.config, teacher.config, policy_class, policy_config)
    broadcast_module(student)
    broadcast_module(policy)
    if rank == 0:
        print_arguments(args)
    collator = CanaryCollator(tokenizer, processor, target_language=args.target_language if args.task == "translate" else None)
    teacher.text_bridge = TextBridge(tokenizer, processor.tokenizer, teacher.config.vocab_size, args.device)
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
    trainer = (trainer_class or QFormerDistillationTrainer)(student, teacher, policy, args)
    # Per-rank dropout/policy-sampling RNG; data_rng stays shared.
    set_seed(args.seed + rank)
    if args.resume_from_checkpoint:
        trainer.load_checkpoint(args.resume_from_checkpoint)
    output = Path(args.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)

    loader_options = dict(num_workers=args.num_workers,
                          pin_memory=args.pin_memory and torch.device(args.device).type == "cuda")
    validation_loader = build_data_loader(
        Subset(eval_data, range(rank, len(eval_data), world_size)), collator,
        batch_size=args.per_device_eval_batch_size,
        generator=torch.Generator().manual_seed(args.seed), **loader_options)
    shard = dict(rank=rank, world_size=world_size)

    log(f"Q-Former config: {asdict(policy.config)}")
    log(f"GPUs: {world_size}; training forward batch: {args.per_device_train_batch_size} "
        f"samples per GPU ({args.per_device_train_batch_size * world_size} global); "
        f"{args.inner_steps} virtual updates per candidate and real student updates")
    log("KD strength w in [0,1]: (1-w)*CE + w*T^2*KL; "
        "reward = WER_after - WER_before (minimize)")
    log(f"Look-ahead with frozen main ASR -> {args.policy_update_steps} policy updates "
        "on fixed rewards -> new policy mean weights -> main student KD.")
    log(f"DataLoader workers: {args.num_workers}; pin_memory: {loader_options['pin_memory']}")
    # Persistent workers + infinite replay samplers: no per-iteration worker spawn,
    # and workers prefetch the next iteration's audio while the GPU is busy.
    specs = [(len(train_data), args.inner_steps, args.per_device_train_batch_size),
             (len(reward_data), args.reward_batches, args.per_device_eval_batch_size)]
    train_iter, reward_iter = (
        iter(build_data_loader(
            dataset, collator,
            batch_sampler=ReplayBatchSampler(trainer.data_rng, specs, part, **shard),
            generator=torch.Generator().set_state(trainer.data_rng.get_state()),
            persistent_workers=True, **loader_options))
        for part, dataset in enumerate((train_data, reward_data)))
    with tqdm(total=args.num_iterations, initial=trainer.iteration, disable=rank != 0,
              desc="GRPO distillation", unit="iter", dynamic_ncols=True) as progress:
        for _ in range(trainer.iteration, args.num_iterations):
            # Advance the checkpointed data RNG exactly as the samplers do.
            draw_iteration_indices(trainer.data_rng, specs, **shard)
            train_batches = [next(train_iter) for _ in range(args.inner_steps)]
            probes = [next(reward_iter) for _ in range(args.reward_batches)]
            metrics = trainer.step(train_batches, lambda model: evaluate_wer(
                model, probes, tokenizer, args.max_new_tokens))
            if trainer.iteration % args.eval_steps == 0 or trainer.iteration == args.num_iterations:
                if hasattr(trainer, "evaluate_policy"):
                    metrics["eval_wer"] = trainer.evaluate_policy(train_batches, lambda candidate: evaluate_wer(
                        candidate, validation_loader, tokenizer, args.max_new_tokens))["mean_lookahead_wer"]
                else:
                    metrics["eval_wer"] = evaluate_wer(student, validation_loader, tokenizer, args.max_new_tokens)
                if metrics["eval_wer"] < trainer.best_eval_wer:
                    trainer.best_eval_wer = metrics["eval_wer"]
                    trainer.save_checkpoint(output / "checkpoint-best", tokenizer)
            # Keep full token weights in JSONL, not in the terminal progress display.
            if rank == 0:
                with (output / getattr(trainer, "metric_file", "qformer_metrics.jsonl")).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            if trainer.iteration % args.save_steps == 0:
                trainer.save_checkpoint(output / f"checkpoint-{trainer.iteration}", tokenizer)
            postfix = dict(
                **({"loss": f"{metrics['student_loss']:.4f}"} if "student_loss" in metrics else {}),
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
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
