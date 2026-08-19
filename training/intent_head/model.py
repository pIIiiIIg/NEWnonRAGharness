"""Frozen Qwen encoder with independently trainable hierarchical heads."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class HierarchicalIntentHead(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int, label_sizes: dict[str, int]):
        super().__init__()
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.heads = nn.ModuleDict(
            {level: nn.Linear(hidden_size, size) for level, size in label_sizes.items()}
        )

    def train(self, mode: bool = True) -> "HierarchicalIntentHead":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            output: Any = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                return_dict=True,
            )
        hidden = output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return {level: head(pooled) for level, head in self.heads.items()}
