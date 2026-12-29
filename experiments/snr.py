"""用相同的初始化、训练样本和测试噪声比较五种训练信噪比策略。"""

import csv
import math
from random import Random
from statistics import mean

import numpy as np
import torch

from config import EXPERIMENTS, Evaluation, Experiment, evaluation_for
from evaluate import evaluate
from main import ROOT, write_csv
from models import build_models
from plot import COLORS, INK, plt, save
from train import train

OUTPUT = ROOT / "results" / "experiments" / "snr"
SCHEDULES = ("fixed", "rise", "fall", "uniform", "triangular")
BLOCKS = 262_144


def study_range(cfg: Experiment) -> Evaluation:
    """训练采样、区间均值和相对 BLER 曲线共用的信噪比范围。"""
    return Evaluation(stop_db=22 if cfg.users == 1 and cfg.messages == 256 else 14)


def test_range(cfg: Experiment) -> Evaluation:
    # 额外的高信噪比点只用于门限插值，所有策略使用相同测试长度。
    stop = evaluation_for(cfg).stop_db + 2
    return Evaluation(stop_db=stop, min_blocks=BLOCKS, max_blocks=BLOCKS)


def comparisons():
    for name in EXPERIMENTS:
        seeds = (42, 123, 2026, 7, 314) if name == "dual_4_4" else (42, 123, 2026)
        for seed in seeds:
            yield name, seed


def training_db(cfg: Experiment, policy: str, seed: int):
    """每个批次共用一个信噪比。独立随机源避免改变 PyTorch 的消息及噪声序列。"""
    rng = Random(seed)
    bounds = study_range(cfg)
    for step in range(cfg.steps):
        if policy == "uniform":
            yield rng.uniform(bounds.start_db, bounds.stop_db)
        elif policy == "triangular":
            yield rng.triangular(bounds.start_db, bounds.stop_db, cfg.train_db)
        elif policy == "fixed" or cfg.steps == 1:
            yield cfg.train_db
        else:
            # 两种线性策略使用相同的信噪比集合，起点和终点相反。
            delta = {"rise": 3.0, "fall": -3.0}[policy]
            yield cfg.train_db + delta * (2 * step / (cfg.steps - 1) - 1)


def run_trial(name: str, seed: int, policy: str) -> list[dict]:
    """同一配置及种子的各策略使用相同初始化，并在测试前独立重置随机状态。"""
    print(f"{name}  seed={seed}  {policy}", flush=True)
    cfg = EXPERIMENTS[name]
    device = torch.device("cuda")
    schedule = training_db(cfg, policy, seed)
    torch.manual_seed(seed)
    models = build_models(cfg, device)
    train(models, cfg, device, schedule=schedule)
    torch.manual_seed(10_000 + seed)
    return [dict(experiment=name, seed=seed, schedule=policy, **row)
            for row in evaluate(models, cfg, test_range(cfg), device)]


def threshold(curve, target):
    """在相邻的有效 BLER 点间按对数插值，不向测试范围之外外推。"""
    for (x, a), (y, b) in zip(curve, curve[1:]):
        if a >= target >= b > 0 and a > b:
            return x + (y - x) * math.log(a / target) / math.log(a / b)
    return math.nan


def summarize(rows):
    curves = {}
    for r in rows:
        name = r["experiment"]
        if str(r["user"]) != ("mean" if EXPERIMENTS[name].users == 2 else "1"):
            continue
        key = (name, int(r["seed"]), r["schedule"])
        curves.setdefault(key, []).append((float(r["ebn0_db"]), float(r["ae_bler"])))

    summary = []
    for name, seed in comparisons():
        # 仅对采样区间内的整数 dB 点等权平均，扩展点仅供门限插值使用。
        limits = study_range(EXPERIMENTS[name])
        averages = {
            p: mean(b for x, b in curves[name, seed, p]
                    if limits.start_db <= x <= limits.stop_db)
            for p in SCHEDULES
        }
        for target in (0.01, 0.001):
            db = {p: threshold(curves[name, seed, p], target) for p in SCHEDULES}
            for p in SCHEDULES[1:]:
                summary.append(dict(experiment=name, seed=seed, target_bler=target,
                                    schedule=p, fixed_db=db["fixed"], scheduled_db=db[p],
                                    gain_db=db["fixed"] - db[p], fixed_mean_bler=averages["fixed"],
                                    scheduled_mean_bler=averages[p]))
    return summary, curves


def plot_ratios(curves):
    """先跨种子平均 BLER，再对固定训练取比值。低计数的基准点不展示。"""
    fig, axes = plt.subplots(2, 4, figsize=(13.7, 6.5), layout="constrained")
    for ax, (name, cfg) in zip(axes.flat, EXPERIMENTS.items()):
        seeds = [seed for experiment, seed in comparisons() if experiment == name]
        test = test_range(cfg)
        db = np.arange(test.start_db, test.stop_db + 1)
        bler = np.array([[curves[name, s, p] for s in seeds] for p in SCHEDULES])
        avg = bler[:, :, :, 1].mean(axis=1)
        errors = avg[0] * BLOCKS * cfg.users * len(seeds)
        valid = (db <= study_range(cfg).stop_db) & (errors >= 100)
        ax.axhline(1, ls="--", color=INK, lw=1, label="Fixed")
        for p, values, color in zip(SCHEDULES[1:], avg[1:], COLORS):
            ax.plot(db[valid], values[valid] / avg[0, valid], ".-", color=color, label=p.title())
        ax.set(title=name, xlabel=r"$E_b/N_0$ (dB)")
    for ax in axes[:, 0]:
        ax.set_ylabel("BLER / fixed BLER")
    fig.suptitle("Relative BLER by test Eb/N0   /   lower is better", color=INK, weight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    save(fig, OUTPUT / "relative_bler.png")


def plot_gains(summary):
    # 所有种子均达到目标才报告平均增益，避免只统计表现较好的试验。
    policies = SCHEDULES[1:]
    values = np.empty((3, len(EXPERIMENTS), len(policies)))
    for i, name in enumerate(EXPERIMENTS):
        for j, policy in enumerate(policies):
            rows = [r for r in summary if r["experiment"] == name and r["schedule"] == policy]
            for k, target in enumerate((0.01, 0.001)):
                values[k, i, j] = mean(r["gain_db"] for r in rows if r["target_bler"] == target)
            values[2, i, j] = 100 * mean(r["fixed_mean_bler"] - r["scheduled_mean_bler"]
                                         for r in rows if r["target_bler"] == 0.01)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5), layout="constrained", sharey=True)
    titles = ["1% BLER (dB)", "0.1% BLER (dB)", "Mean BLER reduction (pp)"]
    for ax, title, matrix in zip(axes, titles, values):
        ax.imshow(matrix, aspect="auto", cmap="RdBu", vmin=-0.2, vmax=0.2)
        ax.grid(False)
        ax.set_facecolor("#F2F4F7")
        ax.set_xticks(range(len(policies)), [p.title() for p in policies], fontsize=9)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(EXPERIMENTS)), list(EXPERIMENTS))
        ax.tick_params(length=0, pad=8)
        ax.set_title(title, pad=14)
        for (i, j), v in np.ndenumerate(matrix):
            label = f"{v:+.3f}" if np.isfinite(v) else "n/a"
            ax.text(j, i, label, ha="center", va="center", color="white" if abs(v) > 0.13 else INK)
    fig.suptitle("Training strategies vs. fixed Eb/N0   /   paired means", color=INK, weight="bold")
    fig.supxlabel("Positive = improvement    |    pp = percentage points    |    n/a = target not reached in every trial",
                  fontsize=10, color=INK)
    save(fig, OUTPUT / "gain.png")


def single_trial(name, seed, policy):
    folder = OUTPUT / "trials"
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / f"{name}_{policy}_{seed}.csv", run_trial(name, seed, policy))


def run_study(plot_only=False):
    data = OUTPUT / "bler.csv"
    if plot_only:
        with data.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        rows = []
        for name, seed in comparisons():
            for policy in SCHEDULES:
                rows.extend(run_trial(name, seed, policy))
        write_csv(data, rows)
    summary, curves = summarize(rows)
    write_csv(OUTPUT / "gain.csv", summary)
    plot_gains(summary)
    plot_ratios(curves)
