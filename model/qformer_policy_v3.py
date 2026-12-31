"""Decoder-conditioned Q-Former policy for continuous, token-wise KD strength.

The learned query bank has exactly max_tokens entries. Query t controls the KD
loss at target position t (labels/logits are already aligned by the ASR model).
Memory fuses the two decoders by cross-attention: projected student states are
queries, projected teacher states are keys/values (pre-norm, residual on the
student). Only this module, including both projections, receives policy gradients.

v2 action distribution: logit-normal, w = sigmoid(z), z ~ Normal(loc, std).
Unlike Beta with alpha,beta > 1, the width is not tied to the mean, so even a
mean near 0.1 can still explore up to ~0.5 per token (logit std 1.5).
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, SigmoidTransform, TransformedDistribution, register_kl
import torch.nn.functional as F

MIN_LOGIT_STD = 1e-3
# Probabilists' Gauss-Hermite rule: E[f(Z)], Z ~ N(0,1), for mean/entropy.
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(32)
_GH_NODES = torch.from_numpy(_GH_NODES)
_GH_WEIGHTS = torch.from_numpy(_GH_WEIGHTS / _GH_WEIGHTS.sum())


def _expect(loc, scale, fn):
    nodes = _GH_NODES.to(loc)
    weights = _GH_WEIGHTS.to(loc)
    return (fn(loc.unsqueeze(-1) + scale.unsqueeze(-1) * nodes) * weights).sum(-1)


class LogitNormal(TransformedDistribution):
    """sigmoid(Normal(loc, scale)) with differentiable mean and entropy."""

    def __init__(self, loc, scale, validate_args=None):
        super().__init__(Normal(loc, scale, validate_args=validate_args),
                         SigmoidTransform(), validate_args=validate_args)

    @property
    def loc(self):
        return self.base_dist.loc

    @property
    def scale(self):
        return self.base_dist.scale

    @property
    def mean(self):
        return _expect(self.loc, self.scale, torch.sigmoid)

    def entropy(self):
        # H[w] = H[z] + E[log sigmoid'(z)].
        return self.base_dist.entropy() + _expect(
            self.loc, self.scale, lambda z: F.logsigmoid(z) + F.logsigmoid(-z))


@register_kl(LogitNormal, LogitNormal)
def _kl_logit_normal(p, q):
    # KL is invariant under the shared sigmoid bijection.
    return torch.distributions.kl_divergence(p.base_dist, q.base_dist)


def _inverse_softplus(value):
    return value + math.log(-math.expm1(-value))


@dataclass
class QFormerPolicyConfig:
    student_dim: int
    teacher_dim: int
    max_tokens: int
    hidden_size: int = 256
    num_layers: int = 2
    num_heads: int = 4
    ffn_dim: int = 1024

    def __post_init__(self):
        if any(not isinstance(value, int) or value < 1 for value in asdict(self).values()):
            raise ValueError("All Q-Former dimensions/counts must be positive integers")
        if self.hidden_size % self.num_heads:
            raise ValueError("Q-Former hidden_size must be divisible by num_heads")


class DecoderQFormerPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.student_projection = nn.Linear(config.student_dim, config.hidden_size)
        self.teacher_projection = nn.Linear(config.teacher_dim, config.hidden_size)
        self.student_norm = nn.LayerNorm(config.hidden_size)
        self.teacher_norm = nn.LayerNorm(config.hidden_size)
        self.fusion_attention = nn.MultiheadAttention(
            config.hidden_size, config.num_heads, dropout=0.0, batch_first=True)
        self.memory_norm = nn.LayerNorm(config.hidden_size)
        self.queries = nn.Parameter(torch.empty(config.max_tokens, config.hidden_size))
        self.memory_positions = nn.Parameter(torch.empty(config.max_tokens, config.hidden_size))
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.memory_positions, std=0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_size, nhead=config.num_heads,
            dim_feedforward=config.ffn_dim, dropout=0.0, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.qformer = nn.TransformerDecoder(
            layer, num_layers=config.num_layers, norm=nn.LayerNorm(config.hidden_size))
        # Outputs (logit loc, raw logit std): each token has a sampled action
        # and a differentiable action log-density.
        self.policy_head = nn.Linear(config.hidden_size, 2)
        # Start every token at loc=0, std=1.5 when sampling_temperature=1:
        # mean=0.5, std(w)~=0.27, roughly flat over (0,1).
        nn.init.zeros_(self.policy_head.weight)
        with torch.no_grad():
            self.policy_head.bias.copy_(torch.tensor(
                [0.0, _inverse_softplus(1.5 - MIN_LOGIT_STD)]))
        # The first backward updates only the head; after its weights change,
        # gradients can reach the Q-Former/projections. from_pretrained loads
        # the saved state AFTER construction, so existing policies are preserved.

    @torch.no_grad()
    def initialize_output(self, mean=0.5, sampling_temperature=1.0, logit_std=1.5):
        """Set a fresh head's mean and logit std at the runtime temperature.

        The width is independent of the mean. logit_std=1.5 with mean 0.1
        gives a 95% per-token range of about [0.003, 0.50]; 2.0 is wider.
        Saved head parameters preserve initialization without changing config.
        """
        if not math.isfinite(mean) or not 0 < mean < 1:
            raise ValueError("Initial KD weight must be finite and strictly between 0 and 1")
        if not math.isfinite(sampling_temperature) or sampling_temperature <= 0:
            raise ValueError("sampling_temperature must be finite and positive")
        base_std = logit_std / sampling_temperature - MIN_LOGIT_STD
        if not math.isfinite(logit_std) or base_std <= 0:
            raise ValueError("logit_std must be finite and exceed MIN_LOGIT_STD * temperature")
        # Solve E[sigmoid(loc + std * Z)] = mean by bisection (monotone in loc).
        scale = torch.tensor(logit_std, dtype=torch.float64)
        low, high = torch.tensor(-30.0, dtype=torch.float64), torch.tensor(30.0, dtype=torch.float64)
        for _ in range(100):
            loc = (low + high) / 2
            if _expect(loc, scale, torch.sigmoid) < mean:
                low = loc
            else:
                high = loc
        nn.init.zeros_(self.policy_head.weight)
        self.policy_head.bias.copy_(self.policy_head.bias.new_tensor(
            [float((low + high) / 2), _inverse_softplus(base_std)]))

    def forward(self, student_hidden, teacher_hidden, mask, sampling_temperature=1.0):
        if not 0 < sampling_temperature < float("inf"):
            raise ValueError("sampling_temperature must be finite and positive")
        if student_hidden.ndim != 3 or teacher_hidden.ndim != 3:
            raise ValueError("Decoder hidden states must have shape [batch, tokens, width]")
        batch_size, length = student_hidden.shape[:2]
        if (teacher_hidden.shape[:2] != (batch_size, length)
                or student_hidden.shape[-1] != self.config.student_dim
                or teacher_hidden.shape[-1] != self.config.teacher_dim):
            raise ValueError("Decoder hidden-state shapes do not match the Q-Former config")
        if not 0 < length <= self.config.max_tokens:
            raise ValueError("Target length exceeds max_tokens; do not silently truncate labels")
        if mask.shape != (batch_size, length) or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean with shape [batch, tokens]")
        if not mask.any(dim=1).all():
            raise ValueError("Every example must have at least one supervised token")
        # Detach ASR activations, NOT the learned projections.
        positions = self.memory_positions[:length]
        student = self.student_projection(student_hidden.detach()) + positions
        teacher = self.teacher_norm(self.teacher_projection(teacher_hidden.detach()) + positions)
        # Padded teacher tokens are never attended; padded student rows still
        # see valid keys (no NaN) and are masked as memory below.
        fused, _ = self.fusion_attention(
            self.student_norm(student), teacher, teacher,
            key_padding_mask=~mask, need_weights=False)
        memory = self.memory_norm(student + fused)
        queries = self.queries.unsqueeze(0).expand(batch_size, -1, -1)
        query_padding = torch.ones(
            batch_size, self.config.max_tokens, dtype=torch.bool, device=mask.device)
        query_padding[:, :length] = ~mask
        hidden = self.qformer(
            queries, memory, tgt_key_padding_mask=query_padding,
            memory_key_padding_mask=~mask,
        )[:, :length]
        # Larger sampling temperature widens the logit std (more mass near 0/1).
        output = self.policy_head(hidden).float()
        scale = (F.softplus(output[..., 1]) + MIN_LOGIT_STD) * sampling_temperature
        return LogitNormal(output[..., 0], scale)

    def save_pretrained(self, path):
        """Save config + Q-Former + fusion/projections + head as one portable .pt file."""
        path = Path(path)
        if path.suffix != ".pt":
            path = path / "qformer_policy.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": 3, "distribution": "logit_normal",
            "fusion": "cross_attention", "config": asdict(self.config),
            "state_dict": {key: value.detach().cpu().clone()
                           for key, value in self.state_dict().items()},
        }, path)

    @classmethod
    def from_pretrained(cls, path):
        path = Path(path)
        if path.is_dir():
            path = path / "qformer_policy.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state.get("format_version") != 3 or state.get("distribution") != "logit_normal"
                or state.get("fusion") != "cross_attention"):
            # v1/v2 concatenate features; their projection weights do not apply.
            raise ValueError("Unsupported Q-Former checkpoint format "
                             "(expected v3 logit-normal cross-attention)")
        model = cls(QFormerPolicyConfig(**state["config"]))
        model.load_state_dict(state["state_dict"], strict=True)
        return model
