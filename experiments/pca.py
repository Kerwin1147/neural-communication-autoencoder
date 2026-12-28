"""完整码字的主子空间与可视化。码本依次按用户、消息、实数分量排列。"""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from config import EXPERIMENTS, Experiment
from main import ROOT, write_csv
from models import build_models
from plot import COLORS, INK, plt, read, save

from .receivers import compare, plot_receivers

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "experiments" / "pca"


def codeword_pca(books: np.ndarray):
    """对两个用户的完整码本分别做 PCA，共用同一套主轴定义进行绘图和判决。"""
    n = books.shape[-1] // 2
    centered = books - books.mean(axis=1, keepdims=True)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2 / (singular**2).sum(axis=1, keepdims=True)
    basis = axes[:, :n]
    # 最大方向余弦对应两个 n 维主子空间之间的最小夹角。
    cosine = np.linalg.svd(basis[0] @ basis[1].T, compute_uv=False)[0]
    angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    return centered, basis, variance, angle


def plot_pca(path: Path, data: np.ndarray, cfg: Experiment):
    """按用户拟合主轴，每个面板都用同一组轴投影双方的完整码字。"""
    data = np.sort(data, order=["user", "message", "slot"])
    books = np.column_stack((data["i"], data["q"])).reshape(2, cfg.messages, 2 * cfg.n)
    energy = np.square(books.reshape(2, -1, cfg.n, 2)).sum(axis=-1).mean(axis=1)
    centered, basis, variance, angle = codeword_pca(books)
    # 每行以一个用户的主轴为基底。同一面板中的点和叉使用相同坐标系。
    pairs = cfg.n // 2
    fig, grid = plt.subplots(2, pairs + 1, figsize=(4.2 * (pairs + 1), 8.2),
                             layout="constrained")
    fig.suptitle(f"Codeword PCA   /   (n, k) = ({cfg.n}, {cfg.k})",
                 color=INK, weight="bold", fontsize=15)
    for user in range(2):
        scores = centered @ basis[user].T
        for j in range(pairs):
            ax = grid[user, j]
            pc = 2 * j
            for i in range(2):
                xy = scores[i, :, pc:pc + 2]
                ax.scatter(*xy.T, s=20 if cfg.messages > 64 else 38, marker=["o", "x"][i],
                           color=COLORS[i], label=f"User {i + 1}", alpha=0.8)
            ax.axhline(0, color=INK, lw=0.6, alpha=0.5)
            ax.axvline(0, color=INK, lw=0.6, alpha=0.5)
            ax.set_aspect("equal", adjustable="box")
            limit = 1.12 * np.abs(scores[:, :, pc:pc + 2]).max()
            share = variance[user, pc:pc + 2].sum()
            ax.set(xlabel=f"PC {pc + 1}", ylabel=f"PC {pc + 2}",
                   xlim=(-limit, limit), ylim=(-limit, limit),
                   title=f"User {user + 1} axes   /   {share:.1%} variance")

    for ax, values, label, xname in [
        (grid[0, -1], variance[:, :cfg.n] * 100, "Explained variance (%)", "Principal component"),
        (grid[1, -1], energy, "Mean symbol energy", "Complex channel use"),
    ]:
        ids = np.arange(1, values.shape[1] + 1)
        for i in range(2):
            bars = ax.bar(ids + (i - 0.5) * 0.38, values[i], width=0.38, color=COLORS[i])
            if ax is grid[1, -1]:
                ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set(xticks=ids, xlabel=xname, title=label, ylim=(0, values.max() * 1.3))
        ax.grid(False, axis="x")

    captured = variance[:, :cfg.n].sum(axis=1)
    note = (f"Top {cfg.n} PCs   {captured[0]:.3%} / {captured[1]:.3%}"
            f"      |      Smallest principal angle   {angle:.2f}°")
    fig.supxlabel(note, fontsize=10, color=INK)
    grid[0, -1].legend(*grid[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2)
    save(fig, path)
    return centered, basis, variance, angle


def geometry_rows(name, centered, basis, variance, angle):
    """在接收机实际使用的投影空间中度量残余干扰与码字间距。"""
    geometry = []
    for i in range(2):
        signal = centered[i] @ basis[i].T
        interference = centered[1 - i] @ basis[i].T
        distances = np.linalg.norm(signal[:, None] - signal, axis=-1)
        np.fill_diagonal(distances, np.inf)
        # 若最坏干扰小于最近点距的一半，则无噪声时所有消息组合都能正确判决。
        radius = np.linalg.norm(interference, axis=1).max()
        leakage = np.square(interference).sum() / np.square(signal).sum()
        geometry.append(dict(experiment=name, user=i + 1, angle_deg=angle,
                             retained_variance=variance[i, :basis.shape[1]].sum(),
                             interference_to_signal_db=10 * np.log10(leakage),
                             min_distance=distances.min(), max_interference=radius,
                             radius_ratio=2 * radius / distances.min()))
    return geometry


@torch.inference_mode()
def checkpoint_angles(folder, cfg):
    """依次恢复编码器，使用与最终码本相同的主夹角定义。"""
    path = folder / "checkpoints.pt"
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}，请先训练对应的多时隙主实验。")
    states = torch.load(path, map_location="cpu", weights_only=True)
    models = build_models(cfg, torch.device("cuda"))
    models.eval()
    rows = []
    for step, state in sorted(states.items()):
        models.load_state_dict(state)
        books = torch.stack([m.encoder() for m in models]).cpu().double().numpy()
        _, _, variance, angle = codeword_pca(books)
        retained = variance[:, :cfg.n].sum(axis=1)
        rows.append(dict(experiment=folder.name, step=step, progress=step / cfg.steps,
                         angle_deg=angle, variance_1=retained[0], variance_2=retained[1]))
    return rows


def plot_angles(names, rows, output):
    """同时显示训练初期的绝对步数和完整过程的归一化进度。"""
    fig, (early, full) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for name, color, marker in zip(names, COLORS, "os^"):
        series = [r for r in rows if r["experiment"] == name]
        steps = np.array([int(r["step"]) for r in series])
        progress = np.array([float(r["progress"]) for r in series]) * 100
        angles = np.array([float(r["angle_deg"]) for r in series])
        style = dict(color=color, marker=marker, markersize=4, label=name)
        early.plot(steps[steps <= 100], angles[steps <= 100], **style)
        full.plot(progress, angles, **style)
    for ax, label, title in [(early, "Training step", "First 100 updates"),
                             (full, "Training progress (%)", "Complete training")]:
        ax.axhline(90, color=INK, ls="--", lw=1)
        ax.set(title=title, xlabel=label, ylabel="Smallest principal angle (degrees)",
               xlim=(-2, 102), ylim=(-2, 94), yticks=range(0, 91, 15))
    fig.legend(*full.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, output / "orthogonality.png")


def run_study(plot_only=False):
    """仅分析多时隙主实验的模型和检查点。"""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    names = [name for name, cfg in EXPERIMENTS.items() if cfg.users == 2 and cfg.n > 1]
    geometry, rows, angles = [], [], []
    for name in names:
        folder = RESULTS / name
        meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        cfg = Experiment(**meta["experiment"])
        points = read(folder, "constellation.csv")
        pca = plot_pca(OUTPUT / f"{name}_pca.png", points, cfg)
        geometry.extend(geometry_rows(name, *pca))
        if not plot_only:
            print(f"[pca] {name}", flush=True)
            angles.extend(checkpoint_angles(folder, cfg))
            rows.extend(compare(name, folder, cfg, meta["seed"], pca[1]))

    if plot_only:
        with (OUTPUT / "bler.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        with (OUTPUT / "orthogonality.csv").open(encoding="utf-8", newline="") as file:
            angles = list(csv.DictReader(file))
    else:
        write_csv(OUTPUT / "geometry.csv", geometry)
        write_csv(OUTPUT / "bler.csv", rows)
        write_csv(OUTPUT / "orthogonality.csv", angles)
    plot_angles(names, angles, OUTPUT)
    plot_receivers(names, rows, OUTPUT)
