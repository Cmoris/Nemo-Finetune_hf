import math

import torch
from torch import nn
from torch.distributions import Categorical

# "stats" is the original hand-crafted batch state; A/B/C/D/D-topk follow
# RL_KD_ASR_Research_Plan_v2.md §3.4.
POLICY_INPUTS = ("stats", "A", "B", "C", "D", "D-topk")


class LinearPolicy(nn.Module):
    """Batch-level categorical policy over discrete KD weights: one linear layer.

    Input states are standardized with running (EMA) statistics stored as
    buffers, so they are saved/restored with ``state_dict``.
    """

    def __init__(self, state_dim, num_actions, momentum=0.01, clip=5.0):
        super().__init__()
        self.linear = nn.Linear(state_dim, num_actions)
        # Zero init -> uniform policy at the start of training.
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.momentum = momentum
        self.clip = clip
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self.register_buffer("mean", torch.zeros(state_dim))
        self.register_buffer("var", torch.ones(state_dim))

    @torch.no_grad()
    def update_stats(self, state):
        self.count += 1
        # Cumulative average early on, EMA once 1/count < momentum.
        m = max(self.momentum, 1.0 / self.count.item())
        delta = state - self.mean
        self.mean += m * delta
        self.var.copy_((1 - m) * (self.var + m * delta.pow(2)))

    def normalize(self, state):
        return ((state - self.mean) / (self.var + 1e-6).sqrt()).clamp(-self.clip, self.clip)

    def forward(self, state):
        return Categorical(logits=self.linear(state))


def mlp(d, h, out=128):
    return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, out))


@torch.no_grad()
def prediction_features(zt, zs, labels, topk=False, k=16, chunk=256):
    """Per-token features from teacher/student logits of valid tokens.

    zt, zs: [N, V] logits; labels: [N]. Processed in chunks along N with the
    full vocabulary kept. Returns A: ([N, 10], None) or B: ([N, C, 6], keep[N, C]).
    Entropies/log-probs are divided by log V and KLs passed through log1p so
    all features have comparable O(1) scales.
    """
    log_v = math.log(zt.size(-1))
    feats, keeps = [], []
    for i in range(0, zt.size(0), chunk):
        a = zt[i:i + chunk].float().log_softmax(-1)
        b = zs[i:i + chunk].float().log_softmax(-1)
        y = labels[i:i + chunk].unsqueeze(-1)
        if topk:
            kk = min(k, a.size(-1))
            # Align candidates by token ID: union of both Top-K plus the GT.
            ids = torch.cat([a.topk(kk).indices, b.topk(kk).indices, y], -1).sort(-1).values
            keep = torch.ones_like(ids, dtype=torch.bool)
            keep[:, 1:] = ids[:, 1:] != ids[:, :-1]
            la, lb = a.gather(-1, ids), b.gather(-1, ids)
            p, q = la.exp(), lb.exp()
            feats.append(torch.stack([
                p, q, p - q,
                la.clamp_min(-3 * log_v) / log_v, lb.clamp_min(-3 * log_v) / log_v,
                ids.eq(y).float(),
            ], -1))
            keeps.append(keep)
        else:
            p, q = a.exp(), b.exp()
            pt, it = p.max(-1)
            ps, js = q.max(-1)
            gt = p.gather(-1, y).squeeze(-1)
            gs = q.gather(-1, y).squeeze(-1)
            feats.append(torch.stack([
                -(p * a).sum(-1) / log_v, -(q * b).sum(-1) / log_v,
                pt, ps, gt, gs,
                torch.log1p((p * (a - b)).sum(-1).clamp_min(0)),
                torch.log1p((q * (b - a)).sum(-1).clamp_min(0)),
                it.eq(js).float(), gt - gs,
            ], -1))
    return torch.cat(feats), (torch.cat(keeps) if topk else None)


class KDPolicy(nn.Module):
    """Batch-level policy with the §3.4 input schemes A, B, C, D (C+A), D-topk (C+B).

    Usage: ``inputs = policy.prepare(...)`` once per batch (no grad), then
    ``policy(inputs)`` returns a Categorical over KD weights. Token features are
    pooled per utterance first, then averaged over utterances (§3.5 batch level).
    """

    def __init__(self, mode, num_actions, teacher_dim=None, student_dim=None, k=16, width=128):
        super().__init__()
        if mode not in POLICY_INPUTS[1:]:
            raise ValueError(f"unknown policy input: {mode}")
        self.mode, self.k = mode, k
        self.topk = mode in ("B", "D-topk")
        self.use_pred = mode != "C"
        self.use_hidden = mode in ("C", "D", "D-topk")
        if self.use_pred:
            self.pred = mlp(6 if self.topk else 10, 64, width)
        if self.use_hidden:
            if not teacher_dim or not student_dim:
                raise ValueError("C/D 输入需要 teacher_dim 与 student_dim")

            def proj(d):
                return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width), nn.GELU())
            self.t, self.s = proj(teacher_dim), proj(student_dim)
            self.hidden = nn.Sequential(nn.Linear(4 * width, width), nn.GELU())
        if self.use_pred and self.use_hidden:
            self.fuse = mlp(2 * width, width, width)
        self.head = mlp(width, 64, num_actions)
        # Zero init -> uniform policy at the start of training.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def prepare(self, labels, teacher_logits, student_logits,
                teacher_hidden=None, student_hidden=None):
        """Detached valid-token inputs. Logits/hidden: [B, L, *] aligned with labels [B, L]."""
        mask = labels.ne(-100)
        inputs = {"utt": mask.nonzero(as_tuple=True)[0], "num_utt": labels.size(0)}
        if self.use_pred:
            if teacher_logits.shape != student_logits.shape:
                raise ValueError("Teacher/student logits must share sequence length and vocabulary")
            inputs["pred"], inputs["keep"] = prediction_features(
                teacher_logits[mask], student_logits[mask], labels[mask], self.topk, self.k)
        if self.use_hidden:
            if teacher_hidden is None or student_hidden is None:
                raise ValueError("C/D 输入需要两个 decoder 的最后一层 hidden states")
            inputs["ht"] = teacher_hidden[mask].detach().float()
            inputs["hs"] = student_hidden[mask].detach().float()
        return inputs

    def encode(self, inputs):
        """[N, width] fused feature per valid token."""
        parts = []
        if self.use_pred:
            x = self.pred(inputs["pred"])
            if inputs["keep"] is not None:
                keep = inputs["keep"].unsqueeze(-1)
                x = x.masked_fill(~keep, 0).sum(1) / keep.sum(1).clamp_min(1)
            parts.append(x)
        if self.use_hidden:
            u, v = self.t(inputs["ht"]), self.s(inputs["hs"])
            parts.append(self.hidden(torch.cat([u, v, (u - v).abs(), u * v], -1)))
        return parts[0] if len(parts) == 1 else self.fuse(torch.cat(parts, -1))

    def forward(self, inputs):
        x = self.encode(inputs)
        utt, n = inputs["utt"], inputs["num_utt"]
        sums = x.new_zeros(n, x.size(-1)).index_add_(0, utt, x)
        counts = torch.bincount(utt, minlength=n).to(x.dtype)
        has = counts > 0
        pooled = (sums[has] / counts[has, None]).mean(0)
        return Categorical(logits=self.head(pooled))
