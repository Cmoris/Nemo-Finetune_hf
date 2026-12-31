"""AdaKD (arXiv:2405.08019), using reference-conditioned teacher/student logits.

x_i is the frozen teacher's mean CE over valid tokens of example i.
df_i = exp(-k * (x_i-t)); alpha_i = exp(-1/sqrt(df_i)) is the KD weight.
Training loss = (1-alpha_i)*CE_i + alpha_i*T^2*KL(teacher || student).
k decreases linearly from k_start to k_end over optimizer updates; the schedule
resumes through Trainer state. Alpha is detached and computed per example.

teacher_loss_threshold is the paper's fixed hyperparameter t. Its default 1.0
is only a starting value: set it to the mean per-example teacher CE measured on
your training set (nats/token), or tune it. No dataset-wide prepass is performed.
Unlike paper experiments, losses here retain train_distil's valid-token mean.
--lambda/--alpha only sets the fixed CE weight for validation, not training.
"""

import argparse
import math

import torch
import torch.nn.functional as F

from train_distil import DistillationTrainer
from train_distil import main as train_main, parse_args as parse_distil_args


class AdaDistillationTrainer(DistillationTrainer):
    def __init__(self, *args, teacher_loss_threshold=1.0, k_start=8.0, k_end=-8.0, **kwargs):
        if not (math.isfinite(teacher_loss_threshold) and teacher_loss_threshold >= 0
                and math.isfinite(k_start) and math.isfinite(k_end) and k_end <= 0 <= k_start):
            raise ValueError("Require finite teacher_loss_threshold >= 0 and k_end <= 0 <= k_start")
        super().__init__(*args, **kwargs)
        self.teacher_loss_threshold = teacher_loss_threshold
        self.k_start = k_start
        self.k_end = k_end

    def curriculum_alpha(self, teacher_loss):
        """Paper Eq. (3)-(4): detached per-example KD weights, not CE weights."""
        progress = min(max(self.state.global_step / max(self.state.max_steps - 1, 1), 0.0), 1.0)
        k = (1 - progress) * self.k_start + progress * self.k_end
        # Algebraically exp(-1/sqrt(df)) = exp(-exp(k*(x-t)/2)).
        # Avoid df underflow and exp overflow; saturation still yields alpha ~0/1.
        z = 0.5 * k * (teacher_loss.detach().float() - self.teacher_loss_threshold)
        return torch.exp(-torch.exp(z.clamp(-80, 80)))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Fixed reference-conditioned validation gives comparable eval_loss values.
        # The frozen FP32 teacher is not wrapped by accelerate; run it under the
        # Trainer's mixed precision so large teachers do not dominate step time.
        if not model.training:
            with self.accelerator.autocast():
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        from utils.canary_batch import teacher_difficulty
        outputs, teacher, _ = self.aligned_outputs(model, inputs)
        labels = inputs["labels"]
        alpha = self.curriculum_alpha(teacher_difficulty(teacher, inputs))
        rows, s, t = inputs["positions"].unbind(1)
        ps = self.bridge.project(outputs.logits[rows, s], self.bridge.student, self.temperature)
        pt = self.bridge.project(teacher.logits[rows, t], self.bridge.teacher, self.temperature)
        kl = F.kl_div(ps.clamp_min(1e-30).log(), pt, reduction="none").sum(-1) * self.temperature ** 2
        ce = F.cross_entropy(outputs.logits.float().transpose(1, 2), labels, reduction="none")
        losses = ce.clone()
        losses[rows, s] = (1 - alpha[rows]) * ce[rows, s] + alpha[rows] * kl
        loss = losses[labels.ne(-100)].mean()
        return (loss, outputs) if return_outputs else loss


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher_loss_threshold", type=float, default=1.0,
                        help="论文的固定阈值 t；建议填训练集逐样本教师平均 CE 的均值，默认 1.0 仅为初值")
    parser.add_argument("--k_start", type=float, default=8.0,
                        help="初始 k（>=0），优先蒸馏简单样本；应按教师 loss 分布调节")
    parser.add_argument("--k_end", type=float, default=-8.0,
                        help="最终 k（<=0），线性下降以转向困难样本")
    args = parse_distil_args(argv, parser=parser)
    if not (math.isfinite(args.teacher_loss_threshold) and args.teacher_loss_threshold >= 0
            and math.isfinite(args.k_start) and math.isfinite(args.k_end)
            and args.k_end <= 0 <= args.k_start):
        parser.error("要求有限的 teacher_loss_threshold >= 0 且 k_end <= 0 <= k_start")
    return args


def main(argv=None):
    args = parse_args(argv)
    train_main(args=args, trainer_class=AdaDistillationTrainer, trainer_kwargs={
        "teacher_loss_threshold": args.teacher_loss_threshold,
        "k_start": args.k_start,
        "k_end": args.k_end,
    })


if __name__ == "__main__":
    main()
