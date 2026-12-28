"""从 CSV 重绘星座、训练损失和误块率曲线，无需加载权重。"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from communication import qam_constellation
from config import Experiment

BLUE, RED, GREEN, INK = "#1761A0", "#D24B2B", "#008169", "#183348"
COLORS = [BLUE, RED, GREEN, "#7955A3"]
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.25,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6,
})


def read(folder: Path, file: str) -> np.ndarray:
    # BLER 的 user 列同时包含用户编号和 mean，显式保留为文本。
    dtype = "i4,U4,i8,i8,i8,f8,f8" if file == "bler.csv" else float
    return np.genfromtxt(folder / file, names=True, delimiter=",", dtype=dtype,
                         encoding="utf-8", ndmin=1)


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def title(cfg: Experiment) -> str:
    if cfg.users == 2:
        suffix = "   /   fixed energy" if cfg.fixed_energy else ""
        return f"Two users   (n, k) = ({cfg.n}, {cfg.k}){suffix}"
    power = "fixed energy" if cfg.fixed_energy else "average power"
    return f"{cfg.messages} messages   /   {power}"


def scatter(ax, data, cfg: Experiment, slot: int) -> None:
    data = data[data["slot"] == slot]
    if cfg.users == 1:
        ref = qam_constellation(cfg.messages, torch.device("cpu")).numpy()
        ax.scatter(*ref.T, marker="x", color=RED, s=45, label=f"{cfg.messages}-QAM")
    for i in range(cfg.users):
        part = data[data["user"] == i + 1]
        ax.scatter(part["i"], part["q"], color=COLORS[i], marker=["o", "x"][i],
                   s=14 if cfg.messages > 64 else 32, alpha=0.85,
                   label="AE" if cfg.users == 1 else f"User {i + 1}")
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="In-phase", ylabel="Quadrature")
    ax.axhline(0, color=INK, lw=0.6, alpha=0.5)
    ax.axvline(0, color=INK, lw=0.6, alpha=0.5)


def plot_constellation(folder, data, cfg):
    fig, axes = plt.subplots(1, cfg.n, figsize=(3.8 * cfg.n, 4.4), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    limit = max(1.45, 1.12 * max(abs(data["i"]).max(), abs(data["q"]).max()))
    for slot, ax in enumerate(axes.flat, start=1):
        scatter(ax, data, cfg, slot)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        if cfg.n > 1:
            ax.set_title(f"Symbol {slot}", fontsize=10)
    fig.suptitle(title(cfg) + ("\n" if cfg.n > 1 else ""), weight="bold", color=INK)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, folder / "constellation.png")


def curve(ax, data, field, label, color, style="-", marker="o"):
    # 未观测到错误时保留 CSV 中的零值，对数图只显示非零估计。
    values = data[field]
    ax.semilogy(data["ebn0_db"], np.where(values > 0, values, np.nan), style,
                label=label, marker=marker, color=color, markersize=4, markerfacecolor="white")


def finish_bler(fig, ax, path, heading):
    lower = min(0.002, ax.dataLim.ymin * 0.45)
    ax.set(xlabel=r"$E_b/N_0$ (dB)", ylabel="Block error rate", title=heading,
           ylim=(max(lower, 1e-8), 1.25))
    ax.legend(loc="lower left", ncol=2 if len(ax.lines) > 4 else 1)
    save(fig, path)


def plot_experiment(folder, cfg, data):
    plot_constellation(folder, read(folder, "constellation.csv"), cfg)
    hist = read(folder, "training.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
    for user in range(1, cfg.users + 1):
        ax.semilogy(hist["step"], hist[f"loss_{user}"], color=COLORS[user - 1], label=f"User {user}")
    if cfg.users == 2:
        ax.semilogy(hist["step"], hist["loss"], "--", color=INK, label="Weighted loss")
        ax.legend()
    ax.set(xlabel="Training step", ylabel="Cross-entropy", title=title(cfg))
    save(fig, folder / "loss.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
    if cfg.users == 2:
        for i in (1, 2):
            curve(ax, data[data["user"] == str(i)], "ae_bler", f"AE user {i}", COLORS[i - 1], ":", "x")
        data = data[data["user"] == "mean"]
    curve(ax, data, "ae_bler", "AE mean" if cfg.users == 2 else "AE", INK)
    curve(ax, data, "baseline_bler", "TS mean" if cfg.users == 2 else f"{cfg.messages}-QAM",
          GREEN, "--", "s")
    finish_bler(fig, ax, folder / "bler.png", title(cfg))


def plot_summary(root, group, experiments):
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    dual = group == "dual"
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    for color, (name, (cfg, data)) in zip(COLORS, experiments.items()):
        if dual:
            data = data[data["user"] == "mean"]
        suffix = f"({cfg.n}, {cfg.k})" if dual else f"{cfg.messages}"
        ref = f"TS {suffix}" if dual else f"{suffix}-QAM"
        curve(ax, data, "ae_bler", f"AE {suffix}", color)
        curve(ax, data, "baseline_bler", ref, color, "--", "s")
    fixed = next(iter(experiments.values()))[0].fixed_energy
    power = "fixed energy" if fixed else "average power"
    heading = "Two users   /   mean BLER" if dual else "Single user"
    finish_bler(fig, ax, folder / f"{group}_bler.png", f"{heading}   /   {power}")

    if dual:
        plot_dual_constellations(root, experiments, folder / "dual_constellations.png")
        return

    fig, axes = plt.subplots(2, 2, figsize=(8, 8), layout="constrained")
    for ax, (name, (cfg, _)) in zip(axes.flat, experiments.items()):
        scatter(ax, read(root / name, "constellation.csv"), cfg, 1)
        ax.set_title(title(cfg), fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.legends[0].get_texts()[0].set_text("QAM")
    save(fig, folder / "single_constellations.png")


def plot_dual_constellations(root, experiments, path):
    """首行展示 (1,1) 和 (2,2)，后两行分别展示两个四时隙配置。"""
    fig = plt.figure(figsize=(12, 9.6), layout="constrained")
    grid = fig.add_gridspec(3, 8)
    for (name, (cfg, _)), (row, start) in zip(experiments.items(), [(0, 1), (0, 3), (1, 0), (2, 0)]):
        data = read(root / name, "constellation.csv")
        limit = max(1.45, 1.12 * max(abs(data["i"]).max(), abs(data["q"]).max()))
        for j in range(cfg.n):
            col = start + 2 * j
            ax = fig.add_subplot(grid[row, col:col + 2])
            scatter(ax, data, cfg, j + 1)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="", ylabel="")
            ax.set_title(f"({cfg.n}, {cfg.k})    /    Symbol {j + 1}", fontsize=10)
    fig.supxlabel("In-phase", fontsize=11)
    fig.supylabel("Quadrature", fontsize=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save(fig, path)


def plot_results(root: Path, names: list[str]) -> None:
    for group in ("single", "dual"):
        experiments = {}
        for name in names:
            if not name.startswith(group):
                continue
            folder = root / name
            if not (folder / "config.json").exists():
                raise SystemExit(f"缺少 {name} 的数据，请先运行相应实验。")
            meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            cfg = Experiment(**meta["experiment"])
            data = read(folder, "bler.csv")
            plot_experiment(folder, cfg, data)
            experiments[name] = (cfg, data)
        if len(experiments) == 4:
            plot_summary(root, group, experiments)
