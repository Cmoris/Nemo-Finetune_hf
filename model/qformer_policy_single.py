"""Q-Former policy producing ONE Beta KD strength per example, shape [B,1].

A learned 1x1 Conv2d pools max_tokens query channels into one hidden vector.
Invalid query positions are zeroed before pooling. The trainer samples one
action per example and broadcasts it to tokens ONLY for the student KD loss.
ASR hidden states are detached; policy projections remain trainable.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F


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
        self.student_projection = (
            nn.Linear(config.student_dim, config.teacher_dim)
            if config.student_dim != config.teacher_dim else nn.Identity()
        )
        self.memory_projection = nn.Linear(2 * config.teacher_dim, config.hidden_size)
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

        self.downsample_head = nn.Conv2d(config.max_tokens, 1, 1)
        # Two positive Beta parameters per example, not per token.
        self.policy_head = nn.Linear(config.hidden_size, 2)
        # Start every example at Beta(20,20) when sampling_temperature=1:
        # mean=0.5, std~=0.078, independent of random Q-Former features.
        # forward uses 1 + softplus(bias), hence inverse_softplus(20 - 1).
        nn.init.zeros_(self.policy_head.weight)
        nn.init.constant_(self.policy_head.bias, math.log(math.expm1(19.0)))
        # The first backward updates only the head; after its weights change,
        # gradients can reach the Q-Former/projections. from_pretrained loads
        # the saved state AFTER construction, so existing policies are preserved.

    @torch.no_grad()
    def initialize_output(self, mean=0.5, sampling_temperature=1.0):
        """Set a fresh head's mean at the specified runtime temperature.

        Retain the original total concentration (2 + 38 / temperature) where
        possible; increase it near endpoints to keep both parameters above 1.
        Saved head parameters preserve initialization without changing config.
        """
        if not math.isfinite(mean) or not 0 < mean < 1:
            raise ValueError("Initial KD weight must be finite and strictly between 0 and 1")
        if not math.isfinite(sampling_temperature) or sampling_temperature <= 0:
            raise ValueError("sampling_temperature must be finite and positive")
        total = max(2 + 38 / sampling_temperature,
                    (1 + 1 / sampling_temperature) / min(mean, 1 - mean))
        targets = self.policy_head.bias.new_tensor([mean * total, (1 - mean) * total])
        positive = sampling_temperature * (targets - 1)
        # Stable inverse softplus, including large values near the endpoints.
        biases = positive + torch.log(-torch.expm1(-positive))
        nn.init.zeros_(self.policy_head.weight)
        self.policy_head.bias.copy_(biases)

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
        # Detach ASR activations, NOT the learned student projection.
        student = self.student_projection(student_hidden.detach())
        memory = torch.cat((teacher_hidden.detach(), student), dim=-1)
        memory = self.memory_norm(self.memory_projection(memory) + self.memory_positions[:length])
        queries = self.queries.unsqueeze(0).expand(batch_size, -1, -1)
        query_padding = torch.ones(
            batch_size, self.config.max_tokens, dtype=torch.bool, device=mask.device)
        query_padding[:, :length] = ~mask
        hidden = self.qformer(
            queries, memory, tgt_key_padding_mask=query_padding,
            memory_key_padding_mask=~mask,
        )
        # key_padding_mask masks keys, NOT query outputs. Keep Q=max_tokens
        # channels for the convolution, and explicitly remove invalid outputs.
        # [B,Q,H] -> [B,Q,H,1] -> [B,1,H,1] -> [B,1,H].
        hidden = hidden.masked_fill(query_padding.unsqueeze(-1), 0.0)
        hidden = self.downsample_head(hidden.unsqueeze(-1)).squeeze(-1)
        # alpha,beta > 1 avoids singular endpoint densities; larger sampling
        # temperature moves toward Uniform(0,1), encouraging exploration.
        concentrations = 1.0 + F.softplus(self.policy_head(hidden).float()) / sampling_temperature
        return Beta(concentrations[..., 0], concentrations[..., 1])

    def save_pretrained(self, path):
        """Save config + Q-Former + projections + head as one portable .pt file."""
        path = Path(path)
        if path.suffix != ".pt":
            path = path / "qformer_policy.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": 1, "policy_type": "sentence_conv",
            "config": asdict(self.config),
            "state_dict": {key: value.detach().cpu().clone()
                           for key, value in self.state_dict().items()},
        }, path)

    @classmethod
    def from_pretrained(cls, path):
        path = Path(path)
        if path.is_dir():
            path = path / "qformer_policy.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1:
            raise ValueError("Unsupported Q-Former checkpoint format")
        if state.get("policy_type") != "sentence_conv":
            raise ValueError("Require a sentence_conv policy checkpoint, not a token-level policy")
        model = cls(QFormerPolicyConfig(**state["config"]))
        model.load_state_dict(state["state_dict"], strict=True)
        return model
