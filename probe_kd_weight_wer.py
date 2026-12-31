"""探究：同一小批训练数据，用不同蒸馏强度 lambda 训练后 WER 是否不同；最优 lambda 是否随数据变化。

loss 与学习参数与 train_distil.py / scripts/train_distill.sh 对齐：
  loss = lambda * CE + (1 - lambda) * T^2 * KL(teacher || student)（直接复用 train_distil.distillation_loss）
  AdamW（HF adamw_torch 的 decay/no-decay 参数分组）、线性 warmup + 线性衰减、
  max_grad_norm 裁剪、--fp16 时 FP16 autocast + GradScaler（FP32 主权重），教师 FP32 权重。
  --start_step 把学习率调度快进到该步（默认 = warmup_steps，即峰值学习率）。
  --resume_from_checkpoint 传 train_distil 的 HF 检查点时，学生权重与 optimizer/scheduler/scaler
  状态全部从检查点恢复（此时忽略 --student_model 与 --start_step）。

每个 trial：
  1. 不放回抽 steps * per_device_train_batch_size 条训练样本（同一 trial 内所有 lambda 共用、顺序相同）；
  2. 每个 lambda 从同一个学生/优化器/调度器/scaler 状态出发训练 steps 步；
  3. 在两份固定、互不相交的验证探针 A、B 上贪心解码测 corpus WER，记 ΔWER = WER_after - WER_before。
  canary 系列 dropout 为 0，同一 lambda 重跑结果基本确定，因此用 A/B 两份探针作为重复测量。

summary.json：
  mean_delta_wer_by_lambda    所有 trial 平均的 ΔWER(lambda)，即最佳统一 lambda
  lambda_effect               去掉 trial 均值后 A、B 的 ΔWER(lambda) 曲线相关性与置换 p 值：
                              显著为正说明 lambda 确实影响 WER（而非探针噪声）
  heterogeneity               再去掉全局平均曲线，只剩"trial × lambda 交互"，A、B 交互项的相关性与置换 p 值：
                              显著为正才说明"不同数据需要不同 lambda"；同时给出 A 选 B 评（及反向）的
                              逐 trial 选 lambda / 按教师 CE 分箱选 lambda 相对统一 lambda 的收益 headroom
  teacher_ce_bins_curve       各教师 CE 分箱的平均 ΔWER(lambda) 曲线
  feature_spearman            trial 最佳 lambda 与 batch 教师 CE、学生 CE、二者差的相关性
"""

import argparse
import copy
import functools
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import (Trainer,
                          get_linear_schedule_with_warmup, set_seed)

from train_distil import TextBridge
from utils.model_loader import load_pair
from utils.canary_batch import CanaryCollator, to_device, student_inputs
from train_grpo_distill_v3 import evaluate_wer
from utils.utils import add_arguments, print_arguments


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add = functools.partial(add_arguments, argparser=parser)
    for name, default in [
        ("train_data", "dataset/trainset/LibriSpeech"),
        ("probe_data", "dataset/devset/LibriSpeech/dev-clean.json"),
        ("teacher_model", "nvidia/canary-1b-v2"), ("teacher_adapter", None),
        ("student_model", "nvidia/canary-180m-flash"), ("resume_from_checkpoint", None),
        ("output_dir", "results/kd_weight_probe/librispeech_wer"),
        ("language", "en"), ("task", "transcribe"),
        ("lambdas", "0,0.1,0.3,0.5,0.7,1"),
    ]:
        add(name, type=str, default=default, help=name)
    for name, default in [
        ("num_trials", 20), ("steps", 20), ("per_device_train_batch_size", 20),
        ("per_device_eval_batch_size", 16), ("probe_size", 128), ("warmup_steps", 50),
        ("max_steps", 10314), ("start_step", 50), ("max_new_tokens", 128),
        ("num_bins", 3), ("num_workers", 4), ("seed", 42),
    ]:
        add(name, type=int, default=default, help=name)
    for name, default in [
        ("learning_rate", 1e-4), ("weight_decay", 0.0), ("max_grad_norm", 1.0),
        ("temperature", 1.5), ("min_audio_len", 0.5), ("max_audio_len", 30.0),
    ]:
        add(name, type=float, default=default, help=name)
    add("fp16", type=bool, default=True, help="与 train_distil --fp16 相同")
    add("local_files_only", type=bool, default=False, help="只加载本地模型")
    args = parser.parse_args(argv)
    args.lambdas = sorted(float(x) for x in args.lambdas.split(","))
    if len(args.lambdas) < 2 or not all(0 <= x <= 1 for x in args.lambdas):
        parser.error("lambdas 需至少 2 个 [0,1] 内的值")
    if args.language.lower() == "none":
        args.language = None
    return args


def build_optimizer(student, args):
    """与 HF Trainer(optim=adamw_torch) 相同的参数分组、调度器和 fp16 scaler。"""
    decay = {n for n, p in student.named_parameters() if p.ndim >= 2}
    named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in named if n in decay], "weight_decay": args.weight_decay},
        {"params": [p for n, p in named if n not in decay], "weight_decay": 0.0},
    ], lr=args.learning_rate)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    if args.resume_from_checkpoint:
        ckpt = Path(args.resume_from_checkpoint)
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu",
                                             weights_only=True))
        scheduler.load_state_dict(torch.load(ckpt / "scheduler.pt", weights_only=True))
        if args.fp16 and (ckpt / "scaler.pt").exists():
            scaler.load_state_dict(torch.load(ckpt / "scaler.pt", weights_only=True))
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 快进调度器时的 "step() before optimizer.step()" 警告
            for _ in range(args.start_step):
                scheduler.step()
    return optimizer, scheduler, scaler


def train_steps(student, optimizer, scheduler, scaler, batches, teacher_logits, lam, args):
    """train_distil.DistillationTrainer.compute_loss + HF fp16 训练步。返回 (平均 loss, 跳过步数)。"""
    student.train()
    params = [p for p in student.parameters() if p.requires_grad]
    losses, skipped = [], 0
    for batch, t_logits in zip(batches, teacher_logits):
        labels = batch["labels"]
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
            logits = student(**student_inputs(batch), use_cache=False, return_dict=True).logits
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                             ignore_index=-100)
        kl = t_logits[1].loss(logits, t_logits[0], batch["positions"], args.temperature)
        loss = lam * ce + (1 - lam) * kl
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)  # fp16 溢出时该步被跳过
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return float(np.mean(losses)), skipped


def centered(x):
    return x - x.mean(-1, keepdims=True)


def corr(a, b):
    a, b = np.ravel(a), np.ravel(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def perm_p(a, b, shuffle, rng, num_perm=2000):
    observed = corr(a, b)
    if not np.isfinite(observed):
        return observed, float("nan")
    hits = sum(corr(a, shuffle(b, rng)) >= observed for _ in range(num_perm))
    return observed, (hits + 1) / (num_perm + 1)


def rankdata(x):
    x = np.asarray(x, dtype=float)
    ranks = np.empty(len(x))
    ranks[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, ranks) / np.bincount(inv))[inv]


def heldout(sel, ev, lambdas, bins, num_bins):
    """sel/ev [N, L]：在 sel 上选 lambda，在 ev 上评估平均 ΔWER（越小越好）。"""
    g = int(sel.mean(0).argmin())
    res = {"global_best_lambda": lambdas[g], "global_best": float(ev[:, g].mean()),
           "per_trial_best": float(ev[np.arange(len(ev)), sel.argmin(1)].mean())}
    total, bin_lambda = 0.0, []
    for b in range(num_bins):
        m = bins == b
        j = int(sel[m].mean(0).argmin()) if m.any() else g
        bin_lambda.append(lambdas[j])
        total += float(ev[m, j].sum())
    res["teacher_ce_bins"] = total / len(ev)
    res["teacher_ce_bins_lambda"] = bin_lambda
    res["oracle"] = float(ev.min(1).mean())
    res["headroom_per_trial_vs_global"] = res["global_best"] - res["per_trial_best"]
    res["headroom_bins_vs_global"] = res["global_best"] - res["teacher_ce_bins"]
    return res


def summarize(records, lambdas, num_bins, seed=0):
    rng = np.random.default_rng(seed)
    da = np.array([r["delta_wer_a"] for r in records])  # [N, L]
    db = np.array([r["delta_wer_b"] for r in records])
    both = (da + db) / 2
    ca, cb = centered(da), centered(db)        # 去掉 trial 主效应
    ia, ib = ca - ca.mean(0), cb - cb.mean(0)  # 再去掉 lambda 主效应，只剩交互
    within_trial = lambda x, r: np.stack([r.permutation(row) for row in x])
    across_trial = lambda x, r: x[r.permutation(len(x))]
    main_corr, main_p = perm_p(ca, cb, within_trial, rng)
    inter_corr, inter_p = perm_p(ia, ib, across_trial, rng)
    tce = np.array([r["batch_teacher_ce"] for r in records])
    edges = np.quantile(tce, np.linspace(0, 1, num_bins + 1)[1:-1])
    bins = np.searchsorted(edges, tce, side="right")
    best = np.array(lambdas)[both.argmin(1)]
    hist = lambda m: np.bincount(m.argmin(1), minlength=len(lambdas)) / len(m)
    spread = both.max(1) - both.min(1)
    return {
        "num_trials": len(records), "lambdas": lambdas,
        "note": "lambda 为 CE 权重（KD 权重 = 1 - lambda）；ΔWER = WER_after - WER_before，越小越好",
        "mean_delta_wer_by_lambda": {"A": da.mean(0).tolist(), "B": db.mean(0).tolist(),
                                     "A+B": both.mean(0).tolist()},
        "lambda_effect": {
            "curve_corr_A_vs_B": main_corr, "perm_p": main_p,
            "mean_range_across_lambda": float(spread.mean()),
            "mean_abs_A_minus_B": float(np.abs(ca - cb).mean()),
            "frac_trials_all_tied": float((spread == 0).mean()),
        },
        "heterogeneity": {
            "interaction_corr_A_vs_B": inter_corr, "perm_p": inter_p,
            "best_lambda_agree_A_vs_B": float((da.argmin(1) == db.argmin(1)).mean()),
            "best_lambda_agree_chance": float(hist(da) @ hist(db)),
            "best_lambda_histogram": {f"{x:g}": int((best == x).sum()) for x in lambdas},
            "select_A_eval_B": heldout(da, db, lambdas, bins, num_bins),
            "select_B_eval_A": heldout(db, da, lambdas, bins, num_bins),
        },
        "teacher_ce_bin_edges": edges.tolist(),
        "teacher_ce_bins_curve": [
            {"bin": b, "n": int((bins == b).sum()), "teacher_ce_mean": float(tce[bins == b].mean()),
             "mean_delta_wer_by_lambda": both[bins == b].mean(0).tolist()}
            for b in range(num_bins) if (bins == b).any()],
        "feature_spearman_vs_best_lambda": {
            k: corr(rankdata([r[k] for r in records]), rankdata(best))
            for k in ("batch_teacher_ce", "batch_student_ce", "batch_ce_gap")},
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from utils.reader import CustomDataset

    if device.type == "cpu":
        args.fp16 = False
    student, teacher, tokenizer, processor = load_pair(args)
    teacher.to(device).eval().requires_grad_(False)
    student.to(device).eval()
    bridge = TextBridge(tokenizer, processor.tokenizer, teacher.config.vocab_size, device)
    print_arguments(args)

    optimizer, scheduler, scaler = build_optimizer(student, args)
    print(f"起始学习率 {scheduler.get_last_lr()[0]:.3e}（调度步 {scheduler.last_epoch}）")
    baseline = copy.deepcopy(student.state_dict())
    states = [copy.deepcopy(x.state_dict()) for x in (optimizer, scheduler, scaler)]

    collator = CanaryCollator(tokenizer, processor)
    make = lambda path: CustomDataset(data_list_path=path, language=args.language,
                                      min_duration=args.min_audio_len, max_duration=args.max_audio_len)
    train_data, probe_data = make(args.train_data), make(args.probe_data)
    if len(probe_data) < 2 * args.probe_size:
        raise ValueError("probe_data 不足以划分两份探针集")
    data_rng = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(probe_data), generator=data_rng).tolist()
    probes = [list(DataLoader(Subset(probe_data, perm[k * args.probe_size:(k + 1) * args.probe_size]),
                              batch_size=args.per_device_eval_batch_size, collate_fn=collator,
                              num_workers=args.num_workers))
              for k in range(2)]
    score = lambda model, k: evaluate_wer(model, probes[k], tokenizer, args.max_new_tokens)

    before = [score(student, 0), score(student, 1)]
    print(f"基线 WER：A={before[0]:.4f}  B={before[1]:.4f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_train = args.steps * args.per_device_train_batch_size
    records = []
    with (out_dir / "trials.jsonl").open("w", encoding="utf-8") as fout:
        for t in tqdm(range(args.num_trials), desc="Trials"):
            idx = torch.randperm(len(train_data), generator=data_rng)[:n_train].tolist()
            sampler = [idx[i:i + args.per_device_train_batch_size]
                       for i in range(0, n_train, args.per_device_train_batch_size)]
            batches = [to_device(b, device) for b in DataLoader(
                train_data, batch_sampler=sampler, collate_fn=collator, num_workers=args.num_workers)]
            # 教师冻结且无 dropout：每个 trial 只前向一次，所有 lambda 共用。
            teacher_logits, t_ce, s_ce = [], [], []
            student.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
                for batch in batches:
                    labels, mask = batch["labels"], batch["labels"].ne(-100)
                    t_logits = teacher(**batch["teacher"], use_cache=False).logits
                    s_logits = student(**student_inputs(batch), use_cache=False).logits
                    teacher_logits.append((t_logits, bridge))
                    for logits, out in ((t_logits, t_ce), (s_logits, s_ce)):
                        labels = batch["teacher"]["labels"] if out is t_ce else batch["labels"]
                        mask = labels.ne(-100)
                        ce = F.cross_entropy(logits.float().transpose(1, 2), labels,
                                             ignore_index=-100, reduction="none").sum(1) / mask.sum(1)
                        out.extend(ce.tolist())
            delta_a, delta_b, losses, skipped = [], [], [], []
            for lam in args.lambdas:
                student.load_state_dict(baseline)
                for obj, state in zip((optimizer, scheduler, scaler), states):
                    obj.load_state_dict(copy.deepcopy(state))
                loss, skip = train_steps(student, optimizer, scheduler, scaler, batches,
                                         teacher_logits, lam, args)
                losses.append(loss)
                skipped.append(skip)
                delta_a.append(score(student, 0) - before[0])
                delta_b.append(score(student, 1) - before[1])
            student.load_state_dict(baseline)
            record = {
                "trial": t, "train_indices": idx,
                "batch_teacher_ce": float(np.mean(t_ce)), "batch_student_ce": float(np.mean(s_ce)),
                "batch_ce_gap": float(np.mean(s_ce) - np.mean(t_ce)),
                "train_loss": losses, "skipped_steps": skipped,
                "delta_wer_a": delta_a, "delta_wer_b": delta_b,
            }
            records.append(record)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            del batches, teacher_logits
    summary = {"args": vars(args), "wer_before": before,
               **summarize(records, args.lambdas, args.num_bins, args.seed)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("mean_delta_wer_by_lambda", "lambda_effect")},
                     ensure_ascii=False, indent=2))
    print(f"已保存：{out_dir}")


if __name__ == "__main__":
    main()
