"""复用双用户权重，检验 PCA 投影后的最近码字判决。"""

import math

import numpy as np
import torch

from communication import noise_std
from config import Evaluation, Experiment
from models import build_models
from plot import BLUE, GREEN, INK, RED, plt, save

BLOCKS = 262_144
BATCH = 16_384


def ts_bler(cfg: Experiment, std: float) -> float:
    """多时隙 TS 的精确 BLER。每用户有 n 个独立的实轴判决。"""
    order = 2 ** (2 * cfg.k // cfg.n)
    distance = math.sqrt(12 / (order - 1))  # 活跃时隙的复符号平均能量为 2
    axis_error = (1 - 1 / math.sqrt(order)) * math.erfc(distance / (2 * math.sqrt(2) * std))
    return -math.expm1(cfg.n * math.log1p(-axis_error))


def nearest(y, book):
    """展开平方距离，舍去对各候选码字相同的观测能量项。"""
    return (2 * (y @ book.T) - book.square().sum(dim=1)).argmax(dim=1)


@torch.inference_mode()
def compare(name, folder, cfg, seed, basis):
    """同一接收向量分别交给神经网络与投影判决，另用已知干扰计算理想参照。"""
    models = build_models(cfg, torch.device("cuda"))
    models.load_state_dict(torch.load(folder / "model.pt", weights_only=True, map_location="cuda"))
    models.eval()
    books = torch.stack([m.encoder() for m in models])
    rows = []
    axes = torch.as_tensor(basis, device="cuda", dtype=books.dtype).transpose(1, 2)
    means = books.mean(dim=1, keepdim=True)
    projected = (books - means) @ axes
    torch.manual_seed(seed + 20_000)
    for db in range(Evaluation.start_db, Evaluation.stop_db + 1):
        std = noise_std(cfg.rate, db)
        errors = torch.zeros((2, 4), dtype=torch.long, device="cuda")
        for start in range(0, BLOCKS, BATCH):
            size = min(BATCH, BLOCKS - start)
            labels = torch.randint(cfg.messages, (2, size), device="cuda")
            x = [books[i, labels[i]] for i in range(2)]
            for i, model in enumerate(models):
                # 三种判决共享同一条消息和同一份噪声。理想接收机已知并消除了干扰。
                noise = std * torch.randn_like(x[i])
                y = x[0] + x[1] + noise
                z = (y - means.sum(dim=0)) @ axes[i]
                decisions = torch.stack([model.decoder(y).argmax(dim=1),
                                         nearest(z, projected[i]),
                                         nearest(x[i] + noise, books[i])])
                wrong = decisions != labels[i]
                errors[i, :3] += wrong.sum(dim=1)
                # 在同一条消息上只有一方出错，才会改变两种接收机的 BLER 差值。
                errors[i, 3] += (wrong[0] & wrong[1]).sum()
        for user, (ae, pca, ideal, both) in enumerate(errors.tolist(), start=1):
            rows.append(dict(experiment=name, ebn0_db=db, user=user, blocks=BLOCKS,
                             ae_errors=ae, pca_errors=pca, ideal_errors=ideal,
                             ae_only_errors=ae - both, pca_only_errors=pca - both,
                             ts_theory_bler=ts_bler(cfg, std)))
    return rows


def plot_receivers(names, rows, output):
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 4.3), layout="constrained")
    for ax, name in zip(axes, names):
        data = [r for r in rows if r["experiment"] == name]
        db = [int(r["ebn0_db"]) for r in data[::2]]
        theory = [float(r["ts_theory_bler"]) for r in data[::2]]
        ax.semilogy(db, theory, "--", color=INK, label="TS theory")
        for field, label, style, color in [
            ("ae_errors", "Neural decoder", "o-", BLUE),
            ("pca_errors", "PCA + nearest", "x--", RED),
            ("ideal_errors", "Known interference + nearest", "+:", GREEN),
        ]:
            rates = [int(r[field]) / int(r["blocks"]) for r in data]
            bler = np.array(rates).reshape(-1, 2).mean(axis=1)
            ax.semilogy(db, np.where(bler > 0, bler, np.nan),
                        style, label=label, color=color, markersize=5)
        ax.set(title=name, xlabel=r"$E_b/N_0$ (dB)", ylim=(1e-6, 1))
    axes[0].set_ylabel("Mean BLER")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, output / "receivers.png")
