
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class Config:
    outdir: str = "out/small"
    startfrom: str | None = None

    total_eval_steps: int = 100_000

    max_steps: int = 16
    objcount: int = 4

    total_train_steps: int = 5_000_000
    num_envs: int = 2048
    batch_size: int = 512
    steps_per_iter: int = 16

    buffer_size: int = 50_000
    warmup: int = 10_000

    eps_max: float = 1.0
    eps_min: float = 0.05
    decay_frac: float = 0.75

    lr: float = 1e-4
    betas: tuple[float, float] = (0.95, 0.99)
    weight_decay: float = 0.01

    lam: float = 0.5

    tau: float = 0.005
    gamma: float = 0.99
    shaping: float = 0.5
    step_penalty: float = 0.1

    log_every_n_steps: int = 20_000

    device: str = "cuda"
    seed: int = 1


class FromConfig:
    @classmethod
    def from_config(cls, config: Any):
        config_dict = asdict(config)
        cls_fields = {f.name for f in fields(cls)}
        cls_dict = {k: v for k, v in config_dict.items() if k in cls_fields}
        for f in cls_fields:
            assert f in cls_dict, f"Config is missing field: {f}"
        return cls(**cls_dict)


@dataclass
class RewardConfig(FromConfig):
    gamma: float
    step_penalty: float
    shaping: float


@dataclass
class EnvConfig(FromConfig):
    objcount: int
    max_steps: int


@dataclass
class EvalConfig(FromConfig):
    total_eval_steps: int
