"""策略网络与集中式 Critic（PyTorch）。"""
from __future__ import annotations

import torch
import torch.nn as nn

F_OWN = 13
F_NB = 11


def encode_obs(own: torch.Tensor, neighbors: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
    """own (B,13), neighbors (B,K,11), neighbor_mask (B,K) -> (B, 13+K*11+K)。"""
    b = own.shape[0]
    k = neighbors.shape[1]
    mask_exp = (
        neighbor_mask.reshape(b, k, 1).to(neighbors.dtype).expand(b, k, F_NB).reshape(b, k * F_NB)
    )
    nb = neighbors.reshape(b, k * F_NB) * mask_exp
    return torch.cat([own, nb, neighbor_mask.to(own.dtype)], dim=1)


class ActorNetwork(nn.Module):
    """参数共享 Actor：输出三个维度的 logits；IPPO 可附带局部价值头。"""

    def __init__(
        self,
        k: int = 5,
        hidden: list[int] | None = None,
        n_actions: tuple[int, int, int] = (5, 3, 3),
        value_head: bool = True,
    ) -> None:
        super().__init__()
        self.k = int(k)
        self.hidden = list(hidden or [128, 128])
        self.n_actions = tuple(n_actions)
        self.value_head = bool(value_head)
        input_dim = F_OWN + self.k * F_NB + self.k
        layers: list[nn.Module] = []
        dim = input_dim
        for h in self.hidden:
            layers += [nn.Linear(dim, h), nn.Tanh()]
            dim = h
        self.backbone = nn.Sequential(*layers)
        self.head_hdg = nn.Linear(dim, self.n_actions[0])
        self.head_spd = nn.Linear(dim, self.n_actions[1])
        self.head_vs = nn.Linear(dim, self.n_actions[2])
        self.value = nn.Linear(dim, 1) if self.value_head else None

    def forward(
        self, x: torch.Tensor, masks: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None]:
        h = self.backbone(x)
        logits = (self.head_hdg(h), self.head_spd(h), self.head_vs(h))
        masked = []
        for logit, mask in zip(logits, masks, strict=False):
            m = mask.to(logit.dtype)
            masked.append(logit.masked_fill(m <= 0.0, -1e9))
        value = self.value(h).squeeze(-1) if self.value is not None else None
        return (masked[0], masked[1], masked[2]), value


class CentralizedCritic(nn.Module):
    """MAPPO 集中式 Critic：输入 env.state()。"""

    def __init__(self, state_dim: int, hidden: list[int] | None = None) -> None:
        super().__init__()
        self.hidden = list(hidden or [128, 128])
        layers: list[nn.Module] = []
        dim = int(state_dim)
        for h in self.hidden:
            layers += [nn.Linear(dim, h), nn.Tanh()]
            dim = h
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)
