import torch

from vla.aux_losses import AUX_STATS_KEYS
from vla.metrics.common import (
    OUTCOMES,
    OutcomeStats,
    TorchMean,
    episode_lines,
    episode_scalars,
    log_scalars,
)


MEAN_KEYS = (
    "loss",
    "mainloss",
    *AUX_STATS_KEYS,
    "q",
    "target_q",
    "td_bias",
    "td_abs",
    "grad_norm",
    "terminal_fraction",
)


class TrainMetrics:
    def __init__(self, device):
        self.means = {
            name: TorchMean(device)
            for name in MEAN_KEYS
        }
        self.reset()

    def add_env_steps(self, epsilon, info, rewards, random_fraction):
        n = len(info["success"])
        self.epsilon = epsilon
        self.env_steps += n
        self.random_action_sum += float(random_fraction) * n
        self.reward_sum += float(rewards.sum())
        self.base_reward_sum += float(info["base_reward"].sum())
        self.shaping_sum += float(info["shaping"].sum())
        for name in OUTCOMES:
            self.outcomes[name].add(info, info[name])

    def add_training_step(self, loss, main_loss, aux_terms, q_sa, target_q, grad_norm, terminal_fraction):
        with torch.no_grad():
            td = target_q - q_sa
            self.means["loss"].add(loss)
            self.means["mainloss"].add(main_loss)
            for name in AUX_STATS_KEYS:
                self.means[name].add(aux_terms[name])
            self.means["q"].add(q_sa.mean())
            self.means["target_q"].add(target_q.mean())
            self.means["td_bias"].add(td.mean())
            self.means["td_abs"].add(td.abs().mean())
            self.means["grad_norm"].add(grad_norm)
            self.means["terminal_fraction"].add(terminal_fraction)

    def scalars(self, buffer_fill=None):
        m = {name: mean.mean() for name, mean in self.means.items()}
        success = self.outcomes["success"]
        fail = self.outcomes["fail"]
        stuck = self.outcomes["stuck"]
        episodes = sum(s.count for s in self.outcomes.values())
        total = max(1, episodes)
        env_steps = max(1, self.env_steps)
        s = {
            "eps": self.epsilon,
            "random_action": self.random_action_sum / env_steps,
            "env_steps": self.env_steps,
            "loss": m["loss"],
            "mainloss": m["mainloss"],
            "grad_norm": m["grad_norm"],
            "q": m["q"],
            "target_q": m["target_q"],
            "td_bias": m["td_bias"],
            "td_abs": m["td_abs"],
            "success": success.count / total,
            "fail": fail.count / total,
            "stuck": stuck.count / total,
            "episodes": episodes,
        }
        for name in AUX_STATS_KEYS:
            s[name] = m[name]
        s.update(
            episode_scalars(
                self.outcomes,
                self.reward_sum,
                self.base_reward_sum,
                self.shaping_sum,
                self.env_steps,
            )
        )
        if buffer_fill is not None:
            s["buffer"] = buffer_fill
            s["terminal_fraction"] = m["terminal_fraction"]
        return s

    def log(self, step, buffer_fill=None, writer=None):
        s = self.scalars(buffer_fill)
        lines = [
            "---- train",
            f"step={step:>10d} eps={s['eps']:.3f} "
            f"random_action={s['random_action']:.3f} "
            f"env_steps={self.env_steps}",
            f"loss={s['loss']:.4f} main_loss={s['mainloss']:.4f} "
            f"grad_norm={s['grad_norm']:.3f} "
            f"q={s['q']:.4f} target_q={s['target_q']:.4f} "
            f"td_bias={s['td_bias']:+.4f} td_abs={s['td_abs']:.4f}",
            f"aux_loss={s['auxloss']:.4f} "
            f"(v={s['auxloss_v']:.4f} l={s['auxloss_l']:.4f}) "
            f"sparse_loss={s['sparseloss']:.4f} "
            f"(v={s['sparseloss_v']:.4f} l={s['sparseloss_l']:.4f})",
            f"aux_acc v={s['auxacc_v']:.3f} l={s['auxacc_l']:.3f} "
            f"success={s['success']:.3f} fail={s['fail']:.3f} "
            f"stuck={s['stuck']:.3f} episodes={s['episodes']}",
        ]
        lines += episode_lines(s)
        if buffer_fill is not None:
            lines.append(
                f"buffer={s['buffer']:.3f} "
                f"terminal_fraction={s['terminal_fraction']:.3f}"
            )
        print("\n".join(lines))
        log_scalars(writer, "train", s, step)

    def reset(self):
        for mean in self.means.values():
            mean.reset()
        self.epsilon = 0.0
        self.env_steps = 0
        self.random_action_sum = 0.0
        self.reward_sum = 0.0
        self.base_reward_sum = 0.0
        self.shaping_sum = 0.0
        self.outcomes = {name: OutcomeStats() for name in OUTCOMES}
