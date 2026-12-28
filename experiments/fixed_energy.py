"""逐码字固定能量对照。只改变归一化方式，其余超参数及训练种子与主实验相同。"""

import json
from dataclasses import asdict, replace

import torch

from config import EXPERIMENTS, evaluation_for
from main import ROOT, run, write_csv
from plot import BLUE, GREEN, RED, curve, plot_results, plt, read, save

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "experiments" / "fixed_energy"


def comparison():
    """按相同 Eb/N0 配对。两组独立自适应停止，不假定每点的测试块数相同。"""
    rows = []
    for group in ("single", "dual"):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), layout="constrained")
        names = [name for name in EXPERIMENTS if name.startswith(group)]
        for ax, name in zip(axes.flat, names):
            ref = read(RESULTS / name, "bler.csv")
            fixed = read(OUTPUT / name, "bler.csv")
            if group == "dual":
                ref = ref[ref["user"] == "mean"]
                fixed = fixed[fixed["user"] == "mean"]
            if ref["ebn0_db"].tolist() != fixed["ebn0_db"].tolist():
                raise ValueError(f"{name} 两组测试范围不同，请先恢复主实验的默认评估配置。")
            for a, b in zip(ref, fixed):
                rows.append(dict(experiment=name, ebn0_db=a["ebn0_db"],
                                 average_blocks=a["blocks"], fixed_blocks=b["blocks"],
                                 average_bler=a["ae_bler"], fixed_bler=b["ae_bler"],
                                 delta_bler=b["ae_bler"] - a["ae_bler"]))
            curve(ax, ref, "ae_bler", "Average power", BLUE)
            curve(ax, fixed, "ae_bler", "Fixed energy", RED, "--", "s")
            curve(ax, ref, "baseline_bler", "QAM" if group == "single" else "TS", GREEN, ":", "^")
            lower = min(0.002, ax.dataLim.ymin * 0.45)
            ax.set(title=name, xlabel=r"$E_b/N_0$ (dB)", ylabel="BLER",
                   ylim=(max(lower, 1e-8), 1.25))
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3)
        save(fig, OUTPUT / "figures" / f"{group}_comparison.png")
    write_csv(OUTPUT / "comparison.csv", rows)


def run_study(plot_only=False):
    for name, cfg in EXPERIMENTS.items():
        meta = json.loads((RESULTS / name / "config.json").read_text(encoding="utf-8"))
        if meta["experiment"] != asdict(cfg) or meta["evaluation"] != asdict(evaluation_for(cfg)):
            raise ValueError(f"{name} 主实验配置已变化，请使用当前预设重新生成主实验。")
        if not plot_only:
            run(name, OUTPUT / name, torch.device("cuda"), seed=meta["seed"], fixed_energy=True)
        other = json.loads((OUTPUT / name / "config.json").read_text(encoding="utf-8"))
        if other["experiment"] != asdict(replace(cfg, fixed_energy=True)) or other["seed"] != meta["seed"]:
            raise ValueError(f"{name} 对照模型与主实验不匹配，请重新运行 fixed_energy。")
    plot_results(OUTPUT, list(EXPERIMENTS))
    comparison()
