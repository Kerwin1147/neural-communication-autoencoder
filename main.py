"""训练、评估和绘图的命令行入口。"""

import argparse
import csv
import json
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from config import EXPERIMENTS, Evaluation, Experiment, evaluation_for
from evaluate import constellations, evaluate
from models import build_models
from train import train

ROOT = Path(__file__).resolve().parent


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(name: str, folder: Path, device: torch.device, *, mode="all", seed=42,
        quick=False, fixed_energy=False) -> None:
    """运行单组主实验或对应的固定能量对照，使用预设的固定训练信噪比。"""
    start = time.perf_counter()
    config_path = folder / "config.json"
    weights_path = folder / "model.pt"
    print(f"[{name}] {mode} on {device}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if mode == "evaluate":
        if not weights_path.exists():
            raise SystemExit(f"缺少 {weights_path}，请先运行训练。")
        metadata = json.loads(config_path.read_text(encoding="utf-8"))
        cfg = Experiment(**metadata["experiment"])
        test = Evaluation(**metadata["evaluation"])
        models = build_models(cfg, device)
        models.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    else:
        folder.mkdir(parents=True, exist_ok=True)
        cfg = replace(EXPERIMENTS[name], fixed_energy=fixed_energy)
        test = evaluation_for(cfg)
        if quick:
            cfg = replace(cfg, steps=100, batch_size=256)
            test = Evaluation(start_db=0, stop_db=4, batch_size=2048, min_errors=50,
                              min_blocks=2048, max_blocks=4096)
        torch.manual_seed(seed)
        models = build_models(cfg, device)
        # 多时隙主实验提供中间权重，PCA 只分析这些快照，不参与训练。
        checkpoints = {} if cfg.n > 1 and not fixed_energy else None
        history = train(models, cfg, device, checkpoints=checkpoints)
        if checkpoints is not None:
            torch.save(checkpoints, folder / "checkpoints.pt")
        write_csv(folder / "training.csv", history)
        torch.save(models.state_dict(), weights_path)
        metadata = dict(experiment=asdict(cfg), seed=seed,
                        python=platform.python_version(), torch=torch.__version__,
                        train_device=str(next(models.parameters()).device))
        if device.type == "cuda":
            metadata.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                            train_peak_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 2))
        print(f"  loss {history[0]['loss']:.4f} -> {history[-1]['loss']:.4f}", flush=True)

    torch.manual_seed(metadata["seed"] + 1)
    rows = evaluate(models, cfg, test, device)
    write_csv(folder / "bler.csv", rows)
    write_csv(folder / "constellation.csv", constellations(models))
    metadata["evaluation"] = asdict(test)
    metadata["test_device"] = str(next(models.parameters()).device)
    config_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"  {time.perf_counter() - start:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["all", "single", "dual", *EXPERIMENTS],
                        default="all", help="实验名称或分组")
    parser.add_argument("--mode", choices=["all", "evaluate", "plot"], default="all")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42, help="训练种子，测试使用种子加一")
    parser.add_argument("--quick", action="store_true", help="小规模调试，结果单独存放")
    args = parser.parse_args()
    output = ROOT / ("quick_results" if args.quick else "results")
    names = [name for name in EXPERIMENTS if args.experiment in ("all", name, name.split("_")[0])]
    if args.mode != "plot":
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                              if args.device == "auto" else args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA 不可用，请使用 --device cpu")
        if device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(device)} | CUDA {torch.version.cuda}")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        for name in names:
            run(name, output / name, device, mode=args.mode, seed=args.seed, quick=args.quick)

    from plot import plot_results
    plot_results(output, names)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
