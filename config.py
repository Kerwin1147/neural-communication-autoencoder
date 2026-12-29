"""实验参数。n 表示每条消息占用的复数信道次数。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    users: int
    n: int
    k: int
    steps: int
    train_db: float = 7.0
    fixed_energy: bool = False
    batch_size: int = 1024
    learning_rate: float = 0.003

    @property
    def messages(self) -> int:
        return 2**self.k

    @property
    def rate(self) -> float:
        return self.k / self.n


EXPERIMENTS = {
    "single_4": Experiment(1, 1, 2, 1200),
    "single_16": Experiment(1, 1, 4, 3000),
    "single_64": Experiment(1, 1, 6, 6000, train_db=12),
    "single_256": Experiment(1, 1, 8, 9000, train_db=17, batch_size=2048),
    "dual_1_1": Experiment(2, 1, 1, 1500),
    "dual_2_2": Experiment(2, 2, 2, 2000),
    "dual_4_4": Experiment(2, 4, 4, 4000),
    "dual_4_8": Experiment(2, 4, 8, 9000, train_db=10, batch_size=2048),
}


@dataclass(frozen=True)
class Evaluation:
    start_db: int = -2
    stop_db: int = 14
    batch_size: int = 32768
    min_errors: int = 300
    min_blocks: int = 131_072
    max_blocks: int = 1_000_000


def evaluation_for(cfg: Experiment) -> Evaluation:
    """高阶单用户星座需要更高的信噪比才能覆盖 0.1% BLER 门限。"""
    if cfg.users == 1 and cfg.messages in (64, 256):
        return Evaluation(stop_db=18 if cfg.messages == 64 else 22)
    return Evaluation()
