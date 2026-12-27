"""复基带信道及传统基线。信号的最后一维按 I₁,Q₁,…,Iₙ,Qₙ 排列。"""

import math

import torch
from torch import Tensor


def noise_std(rate: float, ebn0_db: float) -> float:
    """复符号平均能量为 1 时，每个实分量的噪声标准差。"""
    return math.sqrt(1 / (2 * rate * 10 ** (ebn0_db / 10)))


def awgn(signal: Tensor, std: float) -> Tensor:
    return signal + std * torch.randn_like(signal)


def interference_channel(signals: list[Tensor], std: float) -> list[Tensor]:
    """两个接收端看到相同的叠加信号和各自独立的噪声。"""
    mixed = signals[0] + signals[1]
    return [awgn(mixed, std), awgn(mixed, std)]


def qam_constellation(order: int, device: torch.device) -> Tensor:
    """生成单位平均能量的方形 QAM 星座，行号为消息编号。"""
    side = math.isqrt(order)
    if order < 4 or side**2 != order:
        raise ValueError("QAM 阶数必须是至少为 4 的完全平方数")
    levels = torch.arange(side, device=device, dtype=torch.float32) * 2 - side + 1
    return torch.cartesian_prod(levels, levels) / math.sqrt(2 * (order - 1) / 3)


def qam_decisions(labels: Tensor, points: Tensor, std: float) -> Tensor:
    """发送 QAM 符号并逐轴寻找最近电平，等价于最小欧氏距离判决。"""
    side = math.isqrt(len(points))
    received = awgn(points[labels], std)
    spacing = points[1, 1] - points[0, 1]
    indices = ((received - points[0]) / spacing).round().clamp(0, side - 1).long()
    return indices[..., 0] * side + indices[..., 1]


def time_sharing(labels: Tensor, points: Tensor, std: float, k: int) -> Tensor:
    """每用户只在自己的时隙发射，points 为活跃时隙的星座。

    (1,1) 时两条 1 bit 消息合发一个 QPSK，判决后按原消息拆开。
    其他配置将每条消息拆为一个或多个 QAM 符号，再重组计算块错误。
    """
    if k == 1:
        pairs = labels.reshape(-1, 2)
        decoded = qam_decisions(2 * pairs[:, 0] + pairs[:, 1], points, std)
        return torch.stack((decoded // 2, decoded % 2), dim=1).flatten()

    bits = len(points).bit_length() - 1
    shifts = torch.arange(0, k, bits, device=labels.device)
    symbols = (labels[:, None] >> shifts) & (len(points) - 1)
    decoded = qam_decisions(symbols, points, std)
    return (decoded << shifts).sum(dim=1)
