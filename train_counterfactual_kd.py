"""Counterfactual RL KD（RL_KD_ASR_Research_Plan.md 第 4 节）：batch 级线性策略选择 KD 权重。

记 w 为 KD 权重（注意与 train_distil.py 的 lambda=CE 权重相反）：
    L(w) = (1 - w) * CE + w * T^2 * KL(teacher || student)

每个反事实步（--cf_interval 个 micro-batch 一次）：
  1. 在训练 batch 上求 g_ce、g_kd（真实前向复用，教师 logits 只算一次），反缩放 fp16
     loss scale，并在多卡间取平均（与 DDP 真实梯度一致）；
  2. 对候选 w_k 模拟一次与真实更新相同的优化器步：g = (1-w_k) g_ce + w_k g_kd，
     按 max_grad_norm 全局裁剪，再用 Trainer AdamW 当前的 lr / betas / eps / weight_decay
     与 exp_avg / exp_avg_sq / step 状态（只读，不修改）得到 θ'_k；
     --virtual_update sgd 时改用最初方案的一阶 SGD：θ'_k = θ - cf_lr * g（不裁剪）；
  3. 在独立 reward batch 上评估 θ'_k，随后恢复 θ：
       wer（默认）：贪心解码，多卡汇总的 corpus WER，R_k = -WER_k；
       ce        ：teacher-forcing CE，R_k = -CE_k；
  4. 更新线性策略 π(w | s)：
       enumerate：枚举全部动作，full-information bandit
                  L = -Σ_k π_k A_k - β H(π)
       sample   ：从 π 采样 K 个动作（可重复），REINFORCE / GRPO-style
                  L = -1/K Σ_k log π(a_k) A_k - β H(π)
     A_k = R_k - baseline，baseline 为固定 KD 权重（--advantage fixed，默认 0.5）
     或组均值（--advantage group）；--normalize_reward 时再除以组内 std。
  5. 用更新后的策略对同一状态选 w（采样或贪心），做真实 Student 更新。
多卡时 sample 模式的候选动作与真实动作由 rank 0 决定并广播，保证各卡模拟同一组 θ'_k、
真实更新使用同一个 w（与单个模拟步一一对应）；奖励在各卡上相同。
要求 gradient_accumulation_steps=1，使一个 micro-batch 恰好对应一次优化器步。

策略输入由 --policy_input 选择（均 detach）：
  stats ：batch 级师生统计量（CE/KL/熵/GT 概率的 token 均值与标准差、top-1 一致率、
          师生准确率、log 平均 token 数、训练进度），EMA 标准化后接单层 LinearPolicy；
  A/B/C/D/D-topk：RL_KD_ASR_Research_Plan_v2.md §3.4 的 KDPolicy，逐 token 编码后
          先句内平均、再句间平均（§3.5 batch 级）。C/D 额外读取两个 decoder 最后一层 hidden。

Reward 数据默认从训练集留出 --reward_holdout 条（不参与训练、无数据增强）；
也可用 --reward_data 指定独立数据，但不要用测试集或做模型选择的验证集。
验证 eval_loss 仍按 train_distil 的固定 --lambda（CE 权重）计算，便于与基线比较。
策略参数与优化器状态保存在每个检查点的 policy.pt，断点续训时自动加载。
"""

from utils.canary_batch import student_inputs, to_device, align_teacher, decode_rows, audio_inputs
import argparse
import copy
import math
import os
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.linear_policy import POLICY_INPUTS, KDPolicy, LinearPolicy
from train_distil import DistillationTrainer, distillation_loss
from train_grpo_distill_v1 import corpus_wer
from train_distil import main as train_main, parse_args as parse_distil_args
from utils.reader import load_data_list
from utils.utils import add_arguments

POLICY_FILE = "policy.pt"
TOKEN_FEATURES = ("teacher_ce", "student_ce", "kl", "teacher_entropy",
                  "student_entropy", "teacher_gt_prob", "student_gt_prob")
STATE_DIM = 2 * len(TOKEN_FEATURES) + 5


class CounterfactualKDTrainer(DistillationTrainer):
    def __init__(self, *args, actions, policy_mode="enumerate", num_sampled_actions=3,
                 advantage="fixed", baseline_weight=0.5, normalize_reward=True,
                 cf_interval=1, policy_lr=1e-3, entropy_coef=0.01,
                 real_action="sample", reward_data=None, reward_holdout=2000,
                 reward_batch_size=16, reward_num_workers=2, policy_checkpoint=None,
                 policy_input="stats", policy_topk=16, reward_metric="wer",
                 reward_max_new_tokens=128, virtual_update="adamw", cf_lr=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.actions = list(actions)
        self.policy_mode = policy_mode
        self.num_sampled_actions = num_sampled_actions
        self.advantage = advantage
        self.base_idx = self.actions.index(baseline_weight) if advantage == "fixed" else None
        self.normalize_reward = normalize_reward
        self.reward_metric = reward_metric
        self.reward_max_new_tokens = reward_max_new_tokens
        self.virtual_update = virtual_update
        self.cf_lr = cf_lr
        self.tokenizer = self.data_collator.tokenizer
        self.cf_interval = cf_interval
        self.entropy_coef = entropy_coef
        self.real_action = real_action
        self._micro_step = 0
        self._log_buffer = {}

        self.policy_input = policy_input
        if policy_input == "stats":
            self.policy = LinearPolicy(STATE_DIM, len(self.actions))
        else:
            self.policy = KDPolicy(
                policy_input, len(self.actions), k=policy_topk,
                teacher_dim=self.teacher_model.config.decoder_config.hidden_size,
                student_dim=self.model.config.decoder_config.hidden_size)
        self.policy.to(self.args.device)
        self.need_hidden = getattr(self.policy, "use_hidden", False)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=policy_lr)
        if policy_checkpoint and os.path.isfile(os.path.join(policy_checkpoint, POLICY_FILE)):
            ckpt = torch.load(os.path.join(policy_checkpoint, POLICY_FILE),
                              map_location=self.args.device)
            if ckpt.get("policy_input", "stats") != policy_input:
                raise ValueError(f"检查点的 policy_input={ckpt.get('policy_input', 'stats')}，"
                                 f"与当前 {policy_input} 不一致")
            self.policy.load_state_dict(ckpt["policy"])
            self.policy_optimizer.load_state_dict(ckpt["optimizer"])
            self._micro_step = ckpt.get("micro_step", 0)
        self._build_reward_loader(reward_data, reward_holdout, reward_batch_size,
                                  reward_num_workers)

    # ------------------------------------------------------------------ data
    def _build_reward_loader(self, reward_data, holdout, batch_size, num_workers):
        train_ds = self.train_dataset
        reward_ds = copy.copy(train_ds)
        reward_ds.augment_configs = None
        if reward_data:
            reward_ds.data_list = load_data_list(
                reward_data, train_ds.min_duration, train_ds.max_duration,
                train_ds.min_sentence, train_ds.max_sentence)
        else:
            if not 0 < holdout < len(train_ds):
                raise ValueError("reward_holdout 必须在 (0, 训练集大小) 内")
            # 所有进程使用同一 seed，留出集合一致；训练集同步删去这些样本。
            held = set(random.Random(self.args.seed).sample(range(len(train_ds)), holdout))
            reward_ds.data_list = [train_ds.data_list[i] for i in sorted(held)]
            train_ds.data_list = [d for i, d in enumerate(train_ds.data_list) if i not in held]
        if len(reward_ds) < batch_size:
            raise ValueError("reward 数据少于 reward_batch_size")
        if self.is_world_process_zero():
            print(f"Reward 数据：{len(reward_ds)}，训练数据（留出后）：{len(train_ds)}")
        generator = torch.Generator().manual_seed(self.args.seed + 1000 + self.args.process_index)
        self.reward_loader = DataLoader(
            reward_ds, batch_size=batch_size, shuffle=True, drop_last=True,
            collate_fn=self.data_collator, num_workers=num_workers,
            persistent_workers=num_workers > 0, generator=generator)
        self._reward_iter = iter(self.reward_loader)

    def _next_reward_batch(self):
        try:
            batch = next(self._reward_iter)
        except StopIteration:
            self._reward_iter = iter(self.reward_loader)
            batch = next(self._reward_iter)
        return to_device(batch, self.args.device)

    # ----------------------------------------------------------------- state
    @torch.no_grad()
    def _batch_state(self, student_logits, teacher_logits, labels, mask):
        s = student_logits[mask].float()
        t = teacher_logits[mask].float()
        y = labels[mask].unsqueeze(-1)
        s_logp, t_logp = F.log_softmax(s, -1), F.log_softmax(t, -1)
        s_ce, t_ce = -s_logp.gather(-1, y).squeeze(-1), -t_logp.gather(-1, y).squeeze(-1)
        tau = self.temperature
        s_logp_t, t_logp_t = F.log_softmax(s / tau, -1), F.log_softmax(t / tau, -1)
        kl = (t_logp_t.exp() * (t_logp_t - s_logp_t)).sum(-1) * tau ** 2
        token = torch.stack([
            t_ce, s_ce, kl,
            -(t_logp.exp() * t_logp).sum(-1), -(s_logp.exp() * s_logp).sum(-1),
            (-t_ce).exp(), (-s_ce).exp(),
        ])
        std = token.std(-1, unbiased=False)
        s_pred, t_pred = s.argmax(-1), t.argmax(-1)
        progress = self.state.global_step / max(self.state.max_steps, 1)
        extra = torch.stack([
            s_pred.eq(t_pred).float().mean(),
            t_pred.eq(y.squeeze(-1)).float().mean(),
            s_pred.eq(y.squeeze(-1)).float().mean(),
            torch.log(mask.sum(-1).float().mean()),
            torch.tensor(progress, device=s.device),
        ])
        return torch.cat([token.mean(-1), std, extra])

    @staticmethod
    def _world_size():
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

    def _sync_mean(self, tensor):
        if self._world_size() > 1:
            tensor = tensor.clone()
            dist.all_reduce(tensor)
            tensor /= dist.get_world_size()
        return tensor

    def _broadcast(self, obj):
        """Use rank 0's value on every rank (sampled actions must agree across ranks)."""
        if self._world_size() > 1:
            box = [obj]
            dist.broadcast_object_list(box, src=0)
            obj = box[0]
        return obj

    # ---------------------------------------------------------- counterfactual
    def _inner_optimizer(self):
        # accelerate wraps the torch optimizer; its state/param_groups are shared.
        return getattr(self.optimizer, "optimizer", self.optimizer)

    @torch.no_grad()
    def _apply_virtual_step(self, params, theta0, g_ce, g_kd, w, norms):
        """θ'_w: one AdamW step identical to Trainer's (clip -> AdamW), state read-only."""
        if self.virtual_update == "sgd":
            for p, p0, a, b in zip(params, theta0, g_ce, g_kd):
                p.data.copy_(p0).add_(a, alpha=-self.cf_lr * (1 - w)).add_(b, alpha=-self.cf_lr * w)
            return
        opt = self._inner_optimizer()
        aa, bb, ab = norms
        norm = math.sqrt(max((1 - w) ** 2 * aa + 2 * w * (1 - w) * ab + w ** 2 * bb, 0.0))
        max_norm = self.args.max_grad_norm
        coef = min(1.0, max_norm / (norm + 1e-6)) if max_norm and max_norm > 0 else 1.0
        i = 0
        for group in opt.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p is not params[i]:
                    raise RuntimeError("optimizer 参数顺序与虚拟更新参数不一致")
                g = g_ce[i].mul((1 - w) * coef).add_(g_kd[i], alpha=w * coef)
                state = opt.state.get(p, {})
                step = float(state["step"]) + 1 if "step" in state else 1.0
                m = g.mul(1 - beta1)
                v = g.mul_(g).mul_(1 - beta2)
                if "exp_avg" in state:
                    m.add_(state["exp_avg"], alpha=beta1)
                    v.add_(state["exp_avg_sq"], alpha=beta2)
                denom = v.sqrt_().div_(math.sqrt(1 - beta2 ** step)).add_(eps)
                # .data 不改变参数版本号，真实前向图在恢复参数后仍可正常反传。
                p.data.copy_(theta0[i]).mul_(1 - lr * wd)
                p.data.addcdiv_(m, denom, value=-lr / (1 - beta1 ** step))
                i += 1

    @torch.no_grad()
    def _reward_score(self, model, batch, references):
        """Lower is better; identical on every rank."""
        labels = batch["labels"]
        if self.reward_metric == "ce":
            with self.accelerator.autocast():
                logits = model(**student_inputs(batch), use_cache=False).logits
            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=-100)
            return self._sync_mean(ce).item()
        model = model.get_base_model() if hasattr(model, "get_base_model") else model
        prefix = batch["prompt"]
        with self.accelerator.autocast():
            sequences = model.generate(**audio_inputs(batch), decoder_input_ids=prefix,
                                       max_new_tokens=self.reward_max_new_tokens, synced_gpus=False)
        hypotheses = decode_rows(self.tokenizer, sequences[:, prefix.size(1):], prefix)
        if self._world_size() > 1:
            gathered = [None] * self._world_size()
            dist.all_gather_object(gathered, (references, hypotheses))
            references = [t for refs, _ in gathered for t in refs]
            hypotheses = [t for _, hyps in gathered for t in hyps]
        return corpus_wer(references, hypotheses)

    def _virtual_scores(self, model, params, g_ce, g_kd, norms, indices, reward_batch):
        """Reward-batch score after one virtual optimizer step per action index."""
        unwrapped = self.accelerator.unwrap_model(model)
        was_training = unwrapped.training
        unwrapped.eval()
        theta0 = [p.detach().clone() for p in params]
        references = decode_rows(self.tokenizer, reward_batch["labels"], reward_batch["prompt"])
        results = {}
        try:
            for idx in indices:
                self._apply_virtual_step(params, theta0, g_ce, g_kd, self.actions[idx], norms)
                # 避免 autocast 复用旧参数的低精度缓存。
                torch.clear_autocast_cache()
                results[idx] = self._reward_score(unwrapped, reward_batch, references)
        finally:
            with torch.no_grad():
                for p, p0 in zip(params, theta0):
                    p.data.copy_(p0)
            torch.clear_autocast_cache()
            unwrapped.train(was_training)
        return results

    def _counterfactual_step(self, model, ce, kd, policy_inputs):
        params = [p for g in self._inner_optimizer().param_groups for p in g["params"]]
        scaler = getattr(self.accelerator, "scaler", None)
        scale = float(scaler.get_scale()) if scaler is not None else 1.0
        world = self._world_size()

        def grads(loss):
            out = torch.autograd.grad(loss * scale, params, retain_graph=True, allow_unused=True)
            out = [torch.zeros_like(p) if g is None else g for g, p in zip(out, params)]
            for g in out:
                # 与真实更新一致：反缩放 loss scale，DDP 跨卡平均。
                g.div_(scale)
                if world > 1:
                    dist.all_reduce(g)
                    g.div_(world)
            return out

        g_ce, g_kd = grads(ce), grads(kd)
        # 梯度已跨卡平均，非有限值在各卡一致，跳过判断不会分叉。
        finite = bool(torch.stack([torch.isfinite(g).all() for g in g_ce + g_kd]).all())
        norms = [sum(float((a * b).sum(dtype=torch.float64)) for a, b in zip(x, y))
                 for x, y in ((g_ce, g_ce), (g_kd, g_kd), (g_ce, g_kd))]

        with torch.autocast(self.args.device.type, enabled=False):
            policy_dist = self.policy(policy_inputs)
            if self.policy_mode == "enumerate":
                sampled = list(range(len(self.actions)))
            else:
                sampled = self._broadcast(
                    policy_dist.sample((self.num_sampled_actions,)).tolist())
            score = {}
            if finite:
                needed = set(sampled) | ({self.base_idx} if self.base_idx is not None else set())
                score = self._virtual_scores(model, params, g_ce, g_kd, norms,
                                             sorted(needed), self._next_reward_batch())
            del g_ce, g_kd

            device = self.args.device
            adv = torch.zeros(len(sampled), device=device)
            if score:
                rewards = torch.tensor([-score[i] for i in sampled], device=device)
                baseline = (-score[self.base_idx] if self.base_idx is not None
                            else rewards.mean())
                adv = rewards - baseline
                if self.normalize_reward:
                    std = rewards.std(unbiased=False) if len(sampled) > 1 else rewards.new_zeros(())
                    adv = adv / (std + 1e-8) if std > 1e-8 else torch.zeros_like(adv)

            # 不论是否跳过都执行更新与 all_reduce，避免多卡死锁（跳过时优势为 0）。
            if self.policy_mode == "enumerate":
                objective = (policy_dist.probs * adv).sum()
            else:
                index = torch.tensor(sampled, device=device)
                objective = (policy_dist.log_prob(index) * adv).mean()
            entropy = policy_dist.entropy()
            policy_loss = -objective - self.entropy_coef * entropy
            self.policy_optimizer.zero_grad(set_to_none=False)
            policy_loss.backward()
            for p in self.policy.parameters():
                p.grad.copy_(self._sync_mean(p.grad))
            self.policy_optimizer.step()

        self._record("policy_loss", policy_loss.item())
        self._record("policy_entropy", entropy.item())
        self._record("cf_skipped", float(not score))
        for i, prob in enumerate(policy_dist.probs.tolist()):
            self._record(f"policy_prob_w{self.actions[i]:g}", prob)
        for i, value in score.items():
            self._record(f"cf_{self.reward_metric}_w{self.actions[i]:g}", value)
        if score:
            self._record("cf_best_w", self.actions[min(score, key=score.get)])
            self._record("cf_all_tied", float(len(set(score.values())) == 1))

    # ------------------------------------------------------------------ loss
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training:
            with self.accelerator.autocast():
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        labels = inputs["labels"]
        mask = labels.ne(-100)
        outputs, teacher_outputs, teacher_logits = self.aligned_outputs(model, inputs, self.need_hidden)
        ce = F.cross_entropy(outputs.logits.float().reshape(-1, outputs.logits.size(-1)),
                             labels.reshape(-1), ignore_index=-100)
        kd = self.bridge.loss(outputs.logits, teacher_outputs.logits, inputs["positions"], self.temperature)

        with torch.autocast(self.args.device.type, enabled=False):
            if self.policy_input == "stats":
                state = self._batch_state(outputs.logits, teacher_logits, labels, mask)
                self.policy.update_stats(self._sync_mean(state))
                policy_inputs = self.policy.normalize(state)
            else:
                policy_inputs = self.policy.prepare(
                    labels, teacher_logits, outputs.logits,
                    align_teacher(teacher_outputs.decoder_hidden_states[-1], inputs) if self.need_hidden else None,
                    outputs.decoder_hidden_states[-1] if self.need_hidden else None)
        del teacher_outputs
        if self._micro_step % self.cf_interval == 0:
            self._counterfactual_step(model, ce, kd, policy_inputs)
        self._micro_step += 1

        with torch.no_grad(), torch.autocast(self.args.device.type, enabled=False):
            policy_dist = self.policy(policy_inputs)
            idx = (policy_dist.sample() if self.real_action == "sample"
                   else policy_dist.probs.argmax()).item()
        w = self.actions[self._broadcast(idx)]
        # 逐步记录真实更新所用的 w（rank 0 的策略概率），随检查点写入 trainer_state.json 的 log_history。
        self.state.log_history.append({
            "step": self.state.global_step + 1, "kd_choice": w,
            "kd_probs": [round(p, 4) for p in policy_dist.probs.tolist()]})
        self._record("kd_weight", w)
        self._record("train_ce", ce.item())
        self._record("train_kd", kd.item())
        loss = (1 - w) * ce + w * kd
        return (loss, outputs) if return_outputs else loss

    # ------------------------------------------------------------- logging/IO
    def _record(self, key, value):
        self._log_buffer.setdefault(key, []).append(value)

    def log(self, logs, *args, **kwargs):
        if "loss" in logs and self._log_buffer:
            for key, values in self._log_buffer.items():
                logs[key] = sum(values) / len(values)
            self._log_buffer = {}
        super().log(logs, *args, **kwargs)

    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir, _internal_call)
        output_dir = output_dir or self.args.output_dir
        if self.args.should_save:
            os.makedirs(output_dir, exist_ok=True)
            torch.save({"policy": self.policy.state_dict(),
                        "optimizer": self.policy_optimizer.state_dict(),
                        "micro_step": self._micro_step,
                        "actions": self.actions,
                        "policy_input": self.policy_input},
                       os.path.join(output_dir, POLICY_FILE))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add = lambda name, type, default, help: add_arguments(name, type, default, help, parser)
    add("actions", str, "0,0.25,0.5,0.75,1", "候选 KD 权重 w（L=(1-w)CE+wKD）")
    parser.add_argument("--policy_mode", choices=["enumerate", "sample"], default="enumerate",
                        help="enumerate：枚举全部动作；sample：采样多个动作做 REINFORCE")
    add("num_sampled_actions", int, 3, "sample 模式每步采样的动作数 K")
    parser.add_argument("--policy_input", choices=POLICY_INPUTS, default="stats",
                        help="策略输入：stats 为原统计量单层线性；A/B/C/D/D-topk 见研究方案 v2 §3.4")
    add("policy_topk", int, 16, "B/D-topk 每个模型取的 Top-K 候选数")
    parser.add_argument("--advantage", choices=["fixed", "group"], default="fixed",
                        help="fixed：减去固定 KD 权重的奖励；group：减去组均值")
    add("baseline_weight", float, 0.5, "advantage=fixed 时的基线 KD 权重")
    add("normalize_reward", bool, True, "优势是否除以组内奖励 std")
    parser.add_argument("--reward_metric", choices=["wer", "ce"], default="wer",
                        help="reward batch 上的评估指标：wer 为贪心解码 corpus WER，ce 为 teacher-forcing CE")
    add("reward_max_new_tokens", int, 128, "reward WER 贪心解码的最大新 token 数")
    parser.add_argument("--virtual_update", choices=["adamw", "sgd"], default="adamw",
                        help="adamw：与真实优化器步一致；sgd：最初方案的一阶 SGD（学习率 cf_lr）")
    add("cf_lr", float, 1e-4, "virtual_update=sgd 时的虚拟 SGD 学习率")
    add("cf_interval", int, 1, "每隔多少个 micro-batch 做一次反事实策略更新")
    add("policy_lr", float, 1e-3, "策略 Adam 学习率")
    add("entropy_coef", float, 0.01, "策略熵正则系数 β")
    parser.add_argument("--real_action", choices=["sample", "greedy"], default="sample",
                        help="真实更新时从策略采样或取最大概率动作")
    add("reward_data", str, None, "独立 reward 数据；None 表示从训练集留出")
    add("reward_holdout", int, 2000, "从训练集留出作 reward 数据的样本数")
    add("reward_batch_size", int, 16, "reward batch 大小（每卡）")
    add("reward_num_workers", int, 2, "reward DataLoader 进程数")
    args = parse_distil_args(argv, parser=parser)
    args.actions = sorted(float(x) for x in args.actions.split(","))
    if len(args.actions) < 2 or not all(0 <= w <= 1 for w in args.actions):
        parser.error("actions 需至少 2 个 [0, 1] 内的权重")
    if args.advantage == "fixed" and args.baseline_weight not in args.actions:
        parser.error("baseline_weight 必须在 actions 中")
    if args.num_sampled_actions < 1 or args.cf_interval < 1 or args.reward_max_new_tokens < 1:
        parser.error("要求 num_sampled_actions >= 1、cf_interval >= 1、reward_max_new_tokens >= 1")
    if args.gradient_accumulation_steps != 1:
        parser.error("虚拟更新需与真实优化器步一一对应，要求 gradient_accumulation_steps=1")
    if args.policy_mode == "sample" and args.advantage == "group" and args.num_sampled_actions < 2:
        parser.error("group 优势需要 num_sampled_actions >= 2")
    return args


def main(argv=None):
    args = parse_args(argv)
    train_main(args=args, trainer_class=CounterfactualKDTrainer, trainer_kwargs={
        "actions": args.actions,
        "policy_mode": args.policy_mode,
        "num_sampled_actions": args.num_sampled_actions,
        "advantage": args.advantage,
        "baseline_weight": args.baseline_weight,
        "normalize_reward": args.normalize_reward,
        "reward_metric": args.reward_metric,
        "reward_max_new_tokens": args.reward_max_new_tokens,
        "virtual_update": args.virtual_update,
        "cf_lr": args.cf_lr,
        "cf_interval": args.cf_interval,
        "policy_lr": args.policy_lr,
        "entropy_coef": args.entropy_coef,
        "real_action": args.real_action,
        "reward_data": args.reward_data,
        "reward_holdout": args.reward_holdout,
        "reward_batch_size": args.reward_batch_size,
        "reward_num_workers": args.reward_num_workers,
        "policy_checkpoint": args.resume_from_checkpoint,
        "policy_input": args.policy_input,
        "policy_topk": args.policy_topk,
    })


if __name__ == "__main__":
    main()
