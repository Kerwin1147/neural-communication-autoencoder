"""每个用户独立的神经网络发射机和接收机。"""

import math

import torch
from torch import Tensor, nn

from config import Experiment


class Encoder(nn.Module):
    def __init__(self, cfg: Experiment):
        super().__init__()
        self.cfg = cfg
        hidden = max(32, cfg.messages)
        self.network = nn.Sequential(
            nn.Embedding(cfg.messages, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * cfg.n),
        )
        self.register_buffer("labels", torch.arange(cfg.messages))

    def forward(self) -> Tensor:
        """一次生成全部码字，避免功率标尺受当前批次的消息频率影响。"""
        x = self.network(self.labels)
        energy = x.square().sum(dim=1, keepdim=True)
        if not self.cfg.fixed_energy:
            energy = energy.mean()
        return x * (math.sqrt(self.cfg.n) * energy.clamp_min(1e-12).rsqrt())


class Autoencoder(nn.Module):
    def __init__(self, cfg: Experiment):
        super().__init__()
        self.encoder = Encoder(cfg)
        hidden = max(64, 2 * cfg.messages)
        # 交叉熵直接接收 logits。最大概率判决与 logits.argmax 等价。
        self.decoder = nn.Sequential(
            nn.Linear(2 * cfg.n, hidden),
            nn.ReLU(),
            nn.Linear(hidden, cfg.messages),
        )


def build_models(cfg: Experiment, device: torch.device) -> nn.ModuleList:
    return nn.ModuleList(Autoencoder(cfg) for _ in range(cfg.users)).to(device)
