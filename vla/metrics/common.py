from dataclasses import dataclass

import numpy as np
import torch


OUTCOMES = ("success", "fail", "stuck")


class TorchMean:
    def __init__(self, device):
        self.device = device
        self.reset()

    def add(self, value):
        self.total.add_(value.detach().to(torch.float64))
        self.count += 1

    def mean(self):
        return (self.total / max(1, self.count)).item()

    def reset(self):
        self.total = torch.zeros((), dtype=torch.float64, device=self.device)
        self.count = 0


@dataclass
class OutcomeStats:
    count: int = 0
    step_sum: float = 0.0
    return_sum: float = 0.0
    distance_sum: float = 0.0

    def add(self, info, mask):
        self.count += int(mask.sum())
        self.step_sum += float(info["episode_step"][mask].sum())
        self.return_sum += float(info["episode_return"][mask].sum())
        self.distance_sum += float(info["distance"][mask].sum())

    @property
    def mean_steps(self):
        return self.step_sum / max(1, self.count)

    @property
    def mean_return(self):
        return self.return_sum / max(1, self.count)

    @property
    def mean_distance(self):
        return self.distance_sum / max(1, self.count)


def wilson_interval(successes: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    margin = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def episode_scalars(outcomes, reward_sum, base_reward_sum, shaping_sum, env_steps):
    success = outcomes["success"]
    fail = outcomes["fail"]
    stuck = outcomes["stuck"]
    episodes = sum(s.count for s in outcomes.values())
    denom = max(1, episodes)
    env_steps = max(1, env_steps)
    return {
        "ep_len/success": success.mean_steps,
        "ep_len/fail": fail.mean_steps,
        "ep_len/stuck": stuck.mean_steps,
        "ep_dist/success": success.mean_distance,
        "ep_dist/fail": fail.mean_distance,
        "ep_dist/stuck": stuck.mean_distance,
        "ep_return/mean": sum(s.return_sum for s in outcomes.values()) / denom,
        "ep_return/success": success.mean_return,
        "ep_return/fail": fail.mean_return,
        "ep_return/stuck": stuck.mean_return,
        "reward/base": base_reward_sum / env_steps,
        "reward/shaping": shaping_sum / env_steps,
        "reward/total": reward_sum / env_steps,
    }


def episode_lines(s):
    return [
        f"ep_len success={s['ep_len/success']:.1f} "
        f"fail={s['ep_len/fail']:.1f} stuck={s['ep_len/stuck']:.1f}",
        f"ep_dist success={s['ep_dist/success']:.2f} "
        f"fail={s['ep_dist/fail']:.2f} stuck={s['ep_dist/stuck']:.2f}",
        f"ep_return mean={s['ep_return/mean']:.3f} "
        f"success={s['ep_return/success']:.3f} "
        f"fail={s['ep_return/fail']:.3f} "
        f"stuck={s['ep_return/stuck']:.3f}",
        f"reward/step base={s['reward/base']:.4f} "
        f"shaping={s['reward/shaping']:.4f} "
        f"total={s['reward/total']:.4f}",
    ]


def log_scalars(writer, prefix, scalars, step):
    if writer is None:
        return
    for name, value in scalars.items():
        writer.add_scalar(f"{prefix}/{name}", float(value), step)
