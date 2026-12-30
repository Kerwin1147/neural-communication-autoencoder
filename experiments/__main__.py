"""按需组合固定能量、训练信噪比、单用户码本几何和双用户 PCA 实验。"""

import argparse

import torch

from config import EXPERIMENTS
from . import fixed_energy, geometry, pca, snr

STUDIES = {
    "fixed_energy": fixed_energy.run_study,
    "snr": snr.run_study,
    "geometry": geometry.run_study,
    "pca": pca.run_study,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", metavar="STUDY",
                        help=f"可组合 {'、'.join(STUDIES)}。省略或使用 all 时运行全部")
    parser.add_argument("--plot", action="store_true", help="使用已有数据重绘，跳过训练及信道仿真")
    parser.add_argument("--experiment", choices=EXPERIMENTS, help="仅 snr，指定一组单次试验")
    parser.add_argument("--schedule", choices=snr.SCHEDULES, help="单次试验的采样策略，默认 fixed")
    parser.add_argument("--seed", type=int, help="单次试验的训练种子，默认 42")
    args = parser.parse_args()
    studies = args.studies or ["all"]
    if studies == ["all"]:
        studies = list(STUDIES)
    if set(studies) - STUDIES.keys():
        parser.error(f"实验名称应为 {'、'.join(STUDIES)}，或单独指定 all。")
    if args.experiment and (studies != ["snr"] or args.plot):
        parser.error("--experiment 只适用于 snr 单次试验，不能与 --plot 合用。")
    if not args.experiment and (args.schedule or args.seed is not None):
        parser.error("--schedule 和 --seed 需要指定 --experiment。")

    # 单用户几何统计仅读取码本。PCA 完整运行还要在 GPU 上恢复检查点。
    if not args.plot and any(name != "geometry" for name in studies):
        if not torch.cuda.is_available():
            parser.error("训练、信道仿真和检查点推理需要 CUDA，使用 --plot 可重绘已有结果。")
        print(f"GPU: {torch.cuda.get_device_name()}")
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.experiment:
        snr.single_trial(args.experiment, args.seed if args.seed is not None else 42,
                         args.schedule or "fixed")
        return

    for name, run_study in STUDIES.items():
        if name in studies:
            run_study(args.plot)


if __name__ == "__main__":
    main()
