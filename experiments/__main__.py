"""按需组合逐码字固定能量、训练信噪比和主成分分析三类实验。"""

import argparse

import torch

from config import EXPERIMENTS
from . import fixed_energy, pca, snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", metavar="STUDY",
                        help="可组合 fixed_energy、snr、pca。省略或使用 all 时运行全部")
    parser.add_argument("--plot", action="store_true", help="使用已有数据重绘，跳过训练及信道仿真")
    parser.add_argument("--experiment", choices=EXPERIMENTS, help="仅 snr，指定一组单次试验")
    parser.add_argument("--schedule", choices=snr.SCHEDULES, help="单次试验的采样策略，默认 fixed")
    parser.add_argument("--seed", type=int, help="单次试验的训练种子，默认 42")
    args = parser.parse_args()
    available = ("fixed_energy", "snr", "pca")
    studies = available if not args.studies or args.studies == ["all"] else args.studies
    if set(studies) - set(available):
        parser.error("实验名称应为 fixed_energy、snr、pca，或单独指定 all。")
    if args.experiment and (studies != ["snr"] or args.plot):
        parser.error("--experiment 只适用于 snr 单次试验，不能与 --plot 合用。")
    if not args.experiment and (args.schedule or args.seed is not None):
        parser.error("--schedule 和 --seed 需要指定 --experiment。")

    if not args.plot:
        if not torch.cuda.is_available():
            parser.error("扩展实验需要 CUDA，使用 --plot 可直接重绘已有结果。")
        print(f"GPU: {torch.cuda.get_device_name()}")
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.experiment:
        snr.single_trial(args.experiment, args.seed if args.seed is not None else 42,
                         args.schedule or "fixed")
        return

    if "fixed_energy" in studies:
        fixed_energy.run_study(args.plot)
    if "snr" in studies:
        snr.run_study(args.plot)
    if "pca" in studies:
        pca.run_study(args.plot)


if __name__ == "__main__":
    main()
