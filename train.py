"""端到端联合优化发射机与接收机。"""

import math

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from communication import awgn, interference_channel, noise_std
from config import Experiment


def train(models: nn.ModuleList, cfg: Experiment, device: torch.device) -> list[dict]:
    models.train()
    optimizer = torch.optim.Adam(models.parameters(), lr=cfg.learning_rate,
                                 fused=device.type == "cuda")
    std = noise_std(cfg.rate, cfg.train_db)
    weights = torch.full((cfg.users,), 1 / cfg.users, device=device)
    history = []
    interval = min(50, cfg.steps)
    totals = torch.zeros(2 * cfg.users + 1, device=device)
    count = 0

    for step in range(1, cfg.steps + 1):
        progress = (step - 1) / cfg.steps
        lr = cfg.learning_rate * (0.55 + 0.45 * math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = lr
        labels = torch.randint(cfg.messages, (cfg.users, cfg.batch_size), device=device)
        signals = [model.encoder()[s] for model, s in zip(models, labels)]
        if cfg.users == 1:
            received = [awgn(signals[0], std)]
        else:
            received = interference_channel(signals, std)

        losses = torch.stack([
            cross_entropy(model.decoder(y), s)
            for model, y, s in zip(models, received, labels)
        ])
        loss = (weights * losses).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            totals += torch.cat((loss.view(1), losses, weights))
            count += 1
            if cfg.users == 2:
                # 下一批给当前损失较大的用户更高权重，权重本身不参加反传。
                weights = (losses + 1e-8) / (losses.sum() + 2e-8)
            if step % interval == 0 or step == cfg.steps:
                values = (totals / count).tolist()
                row = {"step": step, "lr": lr, "loss": values[0]}
                for i in range(cfg.users):
                    row[f"loss_{i + 1}"] = values[1 + i]
                    row[f"weight_{i + 1}"] = values[1 + cfg.users + i]
                history.append(row)
                totals.zero_()
                count = 0
    return history
