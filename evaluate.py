"""按每个用户的原始消息统计块错误率。"""

import math

import torch
from torch import nn

from communication import (
    awgn, interference_channel, noise_std, qam_constellation, qam_decisions, time_sharing,
)
from config import Evaluation, Experiment


@torch.inference_mode()
def constellations(models: nn.ModuleList) -> list[dict]:
    rows = []
    for user, model in enumerate(models, start=1):
        codebook = model.encoder().reshape(len(model.encoder.labels), -1, 2).tolist()
        for message, symbols in enumerate(codebook):
            for slot, (i, q) in enumerate(symbols, start=1):
                rows.append(dict(user=user, message=message, slot=slot, i=i, q=q))
    return rows


@torch.inference_mode()
def evaluate(models: nn.ModuleList, cfg: Experiment, test: Evaluation,
             device: torch.device) -> list[dict]:
    """逐点统计误块。一个用户的一条消息计为一块，与码字包含的时隙数无关。"""
    models.eval()
    books = [model.encoder() for model in models]
    if cfg.users == 1:
        points = qam_constellation(cfg.messages, device)
    else:
        # 每用户只占一半时隙，活跃时隙能量加倍，平均功率和每比特能量不变。
        order = 2 ** (2 * cfg.k // cfg.n)
        points = math.sqrt(2) * qam_constellation(order, device)

    rows = []
    for db in range(test.start_db, test.stop_db + 1):
        std = noise_std(cfg.rate, db)
        # 每行对应一个用户，两列分别累计 AE 和传统基线的错误块数。
        errors = torch.zeros((cfg.users, 2), device=device, dtype=torch.long)
        blocks = 0
        while blocks < test.max_blocks:
            size = min(test.batch_size, test.max_blocks - blocks)
            labels = torch.randint(cfg.messages, (cfg.users, size), device=device)
            signals = [book[s] for book, s in zip(books, labels)]
            if cfg.users == 1:
                received = [awgn(signals[0], std)]
            else:
                received = interference_channel(signals, std)
            for i, (model, y, s) in enumerate(zip(models, received, labels)):
                predicted = model.decoder(y).argmax(dim=1)
                if cfg.users == 1:
                    baseline = qam_decisions(s, points, std)
                else:
                    baseline = time_sharing(s, points, std, cfg.k)
                errors[i, 0] += (predicted != s).sum()
                errors[i, 1] += (baseline != s).sum()
            blocks += size
            # 所有用户的两种方法都积累了足够错误时才提前结束，否则测到块数上限。
            if blocks >= test.min_blocks and errors.min().item() >= test.min_errors:
                break

        counts = errors.tolist()
        if cfg.users == 2:
            # mean 行合并双方的错误数与块数，不将两人的消息算作一个联合块。
            counts.append(errors.sum(dim=0).tolist())
        for user, (ae, ref) in enumerate(counts, start=1):
            pooled = user > cfg.users
            total = blocks * cfg.users if pooled else blocks
            rows.append(dict(ebn0_db=db, user="mean" if pooled else user, blocks=total,
                             ae_errors=ae, baseline_errors=ref,
                             ae_bler=ae / total, baseline_bler=ref / total))
    return rows
