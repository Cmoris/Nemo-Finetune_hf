"""探究：不同训练样本是否真的需要不同的蒸馏强度 w。

记 w 为 KD 权重：L_i(w) = (1 - w) * CE_i + w * KL_i（对应 train_distil.py 的 lambda = 1 - w）。

方法（单步前瞻 / 逐样本 oracle）：
  1. 固定学生参数 θ0，对每个训练样本 i 分别求 g_ce、g_kd 两个梯度；
  2. 对网格中每个 w 做一步 SGD：θ' = θ0 - lr * ((1-w) g_ce + w g_kd)，
     在两份互不相交的验证子集 A/B 上测 ΔL = CE_dev(θ') - CE_dev(θ0)；
  3. 用 A 选出每个样本的最优 w*_i，在 B 上评估（反之亦然），避免选择偏差。

判断依据（summary.json）：
  - split_half：w*_A 与 w*_B 的 Spearman。接近 0 说明逐样本最优 w 只是噪声；
    明显为正说明样本间偏好是稳定的真实差异。
  - policies：在留出半区上比较
        fixed_w=*       全体使用同一 w
        global_best     A 上选的最佳统一 w
        per_sample      A 上选的逐样本 w*
        teacher_ce_bins 按教师 CE 分箱、每箱一个 w（Ada-KD 类方法的上限）
    per_sample / 分箱策略相对 global_best 的增益（headroom）才是"需要不同 w"的证据。
  - feature_spearman：w* 与教师 CE、学生 CE、KL、梯度夹角等特征的相关性，
    用于判断哪些可观测特征能解释差异。
  - teacher_ce_bins_curve：各教师 CE 分箱在每个 w 上的平均 ΔL_B，最小点是否随箱移动。

注意：逐样本单步效应近似可加，只是训练动态的局部近似；验证指标用 CE 而非 WER。
建议在多个学生检查点（初始、训练中期）分别运行，观察结论是否随训练阶段变化。
精度与 train_grpo_distill_v3*（--bf16 True）一致：教师 BF16；学生 FP32 主权重 + BF16 autocast 前向；
TF32 matmul；损失与参数更新为 FP32。lr 需调到 |ΔL| 明显大于 BF16 数值噪声。
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


from train_distil import TextBridge
from utils.model_loader import load_pair
from utils.canary_batch import CanaryCollator, to_device, student_inputs
from utils.reader import CustomDataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher_model", default="nvidia/canary-1b-v2")
    parser.add_argument("--teacher_adapter", default=None)
    parser.add_argument("--student_model", default="nvidia/canary-180m-flash", help="HF ID 或完整学生检查点目录")
    parser.add_argument("--train_data", default="dataset/trainset/LibriSpeech")
    parser.add_argument("--dev_data", default="dataset/devset/LibriSpeech")
    parser.add_argument("--output_dir", default="results/kd_weight_probe/librispeech")
    parser.add_argument("--language", default="en")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--num_train_samples", type=int, default=300)
    parser.add_argument("--num_dev_samples", type=int, default=64, help="每个验证半区的样本数")
    parser.add_argument("--dev_batch_size", type=int, default=16)
    parser.add_argument("--weights", default="0,0.25,0.5,0.75,1", help="KD 权重网格，至少 3 个点")
    parser.add_argument("--lr", type=float, default=1e-4, help="单步 SGD 学习率")
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--num_bins", type=int, default=5, help="教师 CE 分位数分箱数")
    parser.add_argument("--min_audio_len", type=float, default=0.5)
    parser.add_argument("--max_audio_len", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    args.weights = sorted(float(x) for x in args.weights.split(","))
    if len(args.weights) < 3 or not all(0 <= w <= 1 for w in args.weights):
        parser.error("weights 需至少 3 个 [0, 1] 内的点")
    if args.language.lower() == "none":
        args.language = None
    return args


def asr_autocast():
    """与 train_grpo_distill_v3.asr_autocast 相同：仅包 Canary 前向，不包损失。"""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available())


def token_ce(logits, labels, reduction="mean"):
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                           ignore_index=-100, reduction=reduction)


def rankdata(x):
    x = np.asarray(x, dtype=float)
    ranks = np.empty(len(x))
    ranks[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, ranks) / np.bincount(inv))[inv]


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def soft_argmin(weights, deltas):
    """对 ΔL(w) 做二次拟合，返回 [0,1] 内的连续最优 w。"""
    a, b, _ = np.polyfit(weights, deltas, 2)
    if a > 0:
        return float(np.clip(-b / (2 * a), 0.0, 1.0))
    return float(weights[int(np.argmin([deltas[0], deltas[-1]])) * (len(weights) - 1)])


def evaluate_policies(sel, ev, weights, bins, num_bins):
    """sel/ev: [N, W] 的 ΔL；在 sel 上选择，在 ev 上评估（越负越好）。"""
    res = {f"fixed_w={w:g}": float(ev[:, j].sum()) for j, w in enumerate(weights)}
    g = int(sel.sum(0).argmin())
    res["global_best"] = float(ev[:, g].sum())
    res["global_best_w"] = weights[g]
    res["per_sample"] = float(ev[np.arange(len(ev)), sel.argmin(1)].sum())
    total, bin_w = 0.0, []
    for b in range(num_bins):
        m = bins == b
        if not m.any():
            bin_w.append(None)
            continue
        j = int(sel[m].sum(0).argmin())
        bin_w.append(weights[j])
        total += float(ev[m, j].sum())
    res["teacher_ce_bins"] = total
    res["teacher_ce_bins_w"] = bin_w
    res["in_sample_oracle_upper_bound"] = float(ev.min(1).sum())
    base = res["global_best"]
    res["headroom_per_sample_vs_global"] = base - res["per_sample"]
    res["headroom_bins_vs_global"] = base - res["teacher_ce_bins"]
    return res


def summarize(records, weights, num_bins):
    da = np.array([r["delta_dev_a"] for r in records])
    db = np.array([r["delta_dev_b"] for r in records])
    w_a = np.array([soft_argmin(weights, d) for d in da])
    w_b = np.array([soft_argmin(weights, d) for d in db])
    tce = np.array([r["teacher_ce"] for r in records])
    edges = np.quantile(tce, np.linspace(0, 1, num_bins + 1)[1:-1])
    bins = np.searchsorted(edges, tce, side="right")
    hard_a = np.array(weights)[da.argmin(1)]
    adv_a, adv_b = da[:, -1] - da[:, 0], db[:, -1] - db[:, 0]
    features = ["teacher_ce", "student_ce", "kd_loss", "teacher_acc", "student_acc",
                "teacher_student_agree", "duration", "num_tokens",
                "grad_norm_ce", "grad_norm_kd", "grad_cos_ce_kd"]
    w_mean = (w_a + w_b) / 2
    return {
        "num_samples": len(records),
        "weights": weights,
        "baseline_note": "ΔL 为验证 CE 变化之和，越负越好；headroom > 0 表示差异化 w 有收益",
        "split_half": {
            "spearman_soft_w_star_A_vs_B": spearman(w_a, w_b),
            "spearman_kd_advantage_A_vs_B": spearman(adv_a, adv_b),
            "hard_w_star_A_agree_B": float(np.mean(da.argmin(1) == db.argmin(1))),
        },
        "w_star_A_histogram": {f"{w:g}": int((hard_a == w).sum()) for w in weights},
        "soft_w_star_stats": {"mean": float(w_mean.mean()), "std": float(w_mean.std()),
                              "q10": float(np.quantile(w_mean, 0.1)),
                              "q50": float(np.quantile(w_mean, 0.5)),
                              "q90": float(np.quantile(w_mean, 0.9))},
        "policies_select_A_eval_B": evaluate_policies(da, db, weights, bins, num_bins),
        "policies_select_B_eval_A": evaluate_policies(db, da, weights, bins, num_bins),
        "feature_spearman_vs_soft_w_star": {
            f: spearman([r[f] for r in records], w_mean) for f in features},
        "teacher_ce_bin_edges": edges.tolist(),
        "teacher_ce_bins_curve_mean_delta_B": [
            {"bin": b, "n": int((bins == b).sum()),
             "teacher_ce_mean": float(tce[bins == b].mean()),
             "mean_delta_by_w": db[bins == b].mean(0).tolist()}
            for b in range(num_bins) if (bins == b).any()],
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    student, teacher, tokenizer, processor = load_pair(args)
    if device.type == "cpu":
        args.fp16 = False
    teacher.to(device).eval().requires_grad_(False)
    student.to(device).eval()
    bridge = TextBridge(tokenizer, processor.tokenizer, teacher.config.vocab_size, device)
    params = [p for p in student.parameters() if p.requires_grad]
    theta0 = [p.detach().clone() for p in params]

    collate = CanaryCollator(tokenizer, processor)

    def load(path):
        return CustomDataset(data_list_path=path, language=args.language, min_duration=args.min_audio_len,
                             max_duration=args.max_audio_len)

    rng = random.Random(args.seed)
    train_ds, dev_ds = load(args.train_data), load(args.dev_data)
    train_idx = rng.sample(range(len(train_ds)), min(args.num_train_samples, len(train_ds)))
    dev_idx = rng.sample(range(len(dev_ds)), 2 * args.num_dev_samples)

    def batch_to_device(batch):
        return to_device(batch, device)

    def make_batches(indices):
        return [batch_to_device(collate([dev_ds[i] for i in indices[s:s + args.dev_batch_size]]))
                for s in range(0, len(indices), args.dev_batch_size)]

    dev_a = make_batches(dev_idx[:args.num_dev_samples])
    dev_b = make_batches(dev_idx[args.num_dev_samples:])

    @torch.no_grad()
    def dev_loss(batches):
        total, count = 0.0, 0
        for batch in batches:
            with asr_autocast():
                logits = student(**student_inputs(batch), use_cache=False).logits
            total += token_ce(logits, batch["labels"], reduction="sum").item()
            count += batch["labels"].ne(-100).sum().item()
        return total / count

    base_a, base_b = dev_loss(dev_a), dev_loss(dev_b)
    print(f"基线验证 CE：A={base_a:.5f}  B={base_b:.5f}")

    records = []
    samples_path = out_dir / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as fout:
        for n, idx in enumerate(tqdm(train_idx, desc="Probe")):
            batch = batch_to_device(collate([train_ds[idx]]))
            labels = batch["labels"]
            mask = labels.ne(-100)
            with torch.no_grad():
                with asr_autocast():
                    t_logits = teacher(**batch["teacher"], use_cache=False).logits.float()
            with asr_autocast():
                s_logits = student(**student_inputs(batch), use_cache=False).logits
            ce = token_ce(s_logits, labels)
            kd = bridge.loss(s_logits, t_logits, batch["positions"], args.temperature)
            g_ce = torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True)
            g_kd = torch.autograd.grad(kd, params, allow_unused=True)
            g_ce = [torch.zeros_like(p) if g is None else g for g, p in zip(g_ce, params)]
            g_kd = [torch.zeros_like(p) if g is None else g for g, p in zip(g_kd, params)]
            dot = sum((a * b).sum() for a, b in zip(g_ce, g_kd)).item()
            n_ce = math.sqrt(sum(a.pow(2).sum().item() for a in g_ce))
            n_kd = math.sqrt(sum(b.pow(2).sum().item() for b in g_kd))

            delta_a, delta_b = [], []
            for w in args.weights:
                with torch.no_grad():
                    for p, p0, a, b in zip(params, theta0, g_ce, g_kd):
                        p.copy_(p0 - args.lr * ((1 - w) * a + w * b))
                delta_a.append(dev_loss(dev_a) - base_a)
                delta_b.append(dev_loss(dev_b) - base_b)
            with torch.no_grad():
                for p, p0 in zip(params, theta0):
                    p.copy_(p0)

            with torch.no_grad():
                rows, s_idx, t_idx = batch["positions"].unbind(1)
                aligned = bridge.lift(s_logits, t_logits, batch["positions"], 1.0)
                t_pred = aligned[rows, s_idx].argmax(-1)
                s_pred, tgt = s_logits[rows, s_idx].argmax(-1), labels[rows, s_idx]
                record = {
                    "index": idx,
                    "audio": train_ds.data_list[idx]["audio"]["path"],
                    "duration": float(train_ds.data_list[idx]["duration"]),
                    "num_tokens": int(mask.sum().item()),
                    "teacher_ce": token_ce(t_logits, batch["teacher"]["labels"]).item(),
                    "student_ce": ce.item(),
                    "kd_loss": kd.item(),
                    "teacher_acc": t_pred.eq(tgt).float().mean().item(),
                    "student_acc": s_pred.eq(tgt).float().mean().item(),
                    "teacher_student_agree": t_pred.eq(s_pred).float().mean().item(),
                    "grad_norm_ce": n_ce,
                    "grad_norm_kd": n_kd,
                    "grad_cos_ce_kd": dot / max(n_ce * n_kd, 1e-12),
                    "delta_dev_a": delta_a,
                    "delta_dev_b": delta_b,
                }
            records.append(record)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            if n == 0:
                print(f"首个样本 ΔL_A={['%.2e' % d for d in delta_a]}（过小则调大 --lr，过大则调小）")
            del g_ce, g_kd, s_logits, t_logits

    summary = {"args": vars(args), "base_dev_ce_a": base_a, "base_dev_ce_b": base_b,
               **summarize(records, args.weights, args.num_bins)}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["split_half", "soft_w_star_stats",
                                              "policies_select_A_eval_B"]},
                     ensure_ascii=False, indent=2))
    print(f"已保存：{samples_path} 与 {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
