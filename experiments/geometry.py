"""单用户星座的最近邻距离统计。双用户投影码本复用相同的距离定义。"""

import numpy as np

from config import EXPERIMENTS
from main import ROOT, write_csv
from plot import BLUE, RED, plt, read, save

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "experiments" / "geometry"
SINGLE = {name: cfg for name, cfg in EXPERIMENTS.items() if cfg.users == 1 and cfg.n == 1}


def nearest_distances(points: np.ndarray) -> np.ndarray:
    """每行是一条码字，按消息顺序返回它与最近其他码字的欧氏距离。"""
    distances = np.linalg.norm(points[:, None] - points, axis=-1)
    # 只排除码字自身。若不同消息映射到同一点，应保留零距离。
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def distance_stats(distances: np.ndarray, baseline: float) -> dict:
    """各消息等概率，改善比例只统计最近邻距离严格超过基线的消息。"""
    return dict(min_distance=distances.min(), mean_nearest_distance=distances.mean(),
                baseline_distance=baseline, improved_fraction=np.mean(distances > baseline))


def plot_cdf() -> None:
    """共用归一化横轴，保留不同星座间距离分布宽度的差异。"""
    data = np.genfromtxt(OUTPUT / "neighbors.csv", names=True, delimiter=",",
                         dtype=None, encoding="utf-8")
    ratios = data["normalized_distance"]
    low, high = min(1, ratios.min()) - 0.05, max(1, ratios.max()) + 0.05
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (name, cfg) in zip(axes.flat, SINGLE.items()):
        x = np.sort(ratios[data["experiment"] == name])
        # 经验分布右连续。规则 QAM 的所有码字在 1 处同时跳变。
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(np.r_[low, x, high], np.r_[0, y, 1], where="post", color=BLUE, label="AE")
        ax.step([low, 1, high], [0, 1, 1], where="post", color=RED, ls="--", label="QAM")
        ax.set(title=f"{cfg.messages} messages", xlim=(low, high), ylim=(-0.05, 1.05))
    for ax in axes[:, 0]:
        ax.set_ylabel("Empirical CDF")
    for ax in axes[-1]:
        ax.set_xlabel(r"Nearest-neighbor distance  $d_i / d_{\mathrm{QAM}}$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save(fig, OUTPUT / "neighbors_cdf.png")


def run_study(plot_only=False):
    """读取主实验星座，无需加载模型或生成噪声。重绘只读取逐消息统计。"""
    if not plot_only:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        geometry, neighbors = [], []
        for name, cfg in SINGLE.items():
            print(f"[geometry] {name}", flush=True)
            data = read(RESULTS / name, "constellation.csv")
            distances = nearest_distances(np.column_stack((data["i"], data["q"])))
            # 单用户方形 QAM 的平均符号能量为 1，所有点的最近邻间距相等。
            baseline = np.sqrt(6 / (cfg.messages - 1))
            geometry.append(dict(experiment=name, **distance_stats(distances, baseline)))
            for message, distance in zip(data["message"], distances):
                neighbors.append(dict(experiment=name, message=int(message),
                                      nearest_distance=distance,
                                      normalized_distance=distance / baseline))
        write_csv(OUTPUT / "geometry.csv", geometry)
        write_csv(OUTPUT / "neighbors.csv", neighbors)
    plot_cdf()
