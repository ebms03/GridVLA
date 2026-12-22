import numpy as np
import torch

from vla.metrics.common import (
    OUTCOMES,
    OutcomeStats,
    episode_lines,
    episode_scalars,
    log_scalars,
    wilson_interval,
)
from vla.sim.objects import (
    COLORED_OBJECTS,
    HELD_OUT_OBJECTS_IDS,
    OBJECT_COLORS,
    OBJECT_TYPES,
)


class EvalMetrics:
    def __init__(self):
        self.num_objects = len(COLORED_OBJECTS)
        self.held_out_ids = np.asarray(HELD_OUT_OBJECTS_IDS, dtype=np.int64)
        self.held_out_names = [
            f"'{COLORED_OBJECTS[int(i)]}'" for i in self.held_out_ids
        ]
        self.not_held_out_ids = np.setdiff1d(
            np.arange(self.num_objects), self.held_out_ids
        )
        self.reset()

    def add_env_steps(self, info, rewards, target_ids):
        target_ids = np.asarray(target_ids, dtype=np.int64)
        self.env_steps += len(rewards)
        self.reward_sum += float(rewards.sum())
        self.base_reward_sum += float(info["base_reward"].sum())
        self.shaping_sum += float(info["shaping"].sum())
        for i, name in enumerate(OUTCOMES):
            mask = info[name]
            self.outcomes[name].add(info, mask)
            self.object_outcomes[:, i] += np.bincount(
                target_ids[mask], minlength=self.num_objects
            )

    def add_policy_stats(self, q_values):
        q = q_values.detach().to(torch.float64)
        top2 = q.topk(2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).mean()
        log_probs = torch.log_softmax(q, dim=-1)
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
        self.policy_steps += q.shape[0]
        self.q_margin_sum += margin.item()
        self.q_entropy_sum += entropy.item()

    @property
    def success_rate(self):
        counts = self._counts()
        return float(counts[0] / max(1, counts.sum()))

    @property
    def held_out_success_rate(self):
        counts = self._counts(self.held_out_ids)
        return float(counts[0] / max(1, counts.sum()))

    def _counts(self, ids=None):
        if ids is None:
            return self.object_outcomes.sum(axis=0)
        return self.object_outcomes[ids].sum(axis=0)

    @staticmethod
    def _outcome_line(counts):
        n = int(counts.sum())
        denom = max(1, n)
        lo, hi = wilson_interval(int(counts[0]), n)
        return (
            f"success={counts[0]/denom:.3f} [{lo:.3f}, {hi:.3f}] "
            f"fail={counts[1]/denom:.3f} stuck={counts[2]/denom:.3f} n={n}"
        )

    @staticmethod
    def _group_scalars(label, counts):
        n = int(counts.sum())
        denom = max(1, n)
        lo, hi = wilson_interval(int(counts[0]), n)
        return {
            f"{label}/success": counts[0] / denom,
            f"{label}/success_ci_low": lo,
            f"{label}/success_ci_high": hi,
            f"{label}/fail": counts[1] / denom,
            f"{label}/stuck": counts[2] / denom,
            f"{label}/n": n,
        }

    @staticmethod
    def _worst_group(names, counts):
        successes = counts[:, 0]
        n = counts.sum(axis=1)
        rates = np.where(n > 0, successes / np.maximum(1, n), np.inf)
        worst = int(np.argmin(rates))
        return (
            names[worst],
            float(successes[worst] / max(1, n[worst])),
            int(n[worst]),
        )

    def log(self, step=None, writer=None):
        total = self._counts()
        held_out = self._counts(self.held_out_ids)
        not_held_out = self._counts(self.not_held_out_ids)

        grouped = self.object_outcomes.reshape(
            len(OBJECT_COLORS), len(OBJECT_TYPES), len(OUTCOMES)
        )
        color_name, color_success, color_n = self._worst_group(
            OBJECT_COLORS, grouped.sum(axis=1)
        )
        shape_name, shape_success, shape_n = self._worst_group(
            OBJECT_TYPES, grouped.sum(axis=0)
        )
        ho_name, ho_success, ho_n = self._worst_group(
            self.held_out_names, self.object_outcomes[self.held_out_ids]
        )

        s = {}
        s.update(self._group_scalars("total", total))
        s.update(self._group_scalars("not_held_out", not_held_out))
        s.update(self._group_scalars("held_out", held_out))
        s["generalization_gap"] = (
            s["not_held_out/success"] - s["held_out/success"]
        )
        s.update(
            episode_scalars(
                self.outcomes,
                self.reward_sum,
                self.base_reward_sum,
                self.shaping_sum,
                self.env_steps,
            )
        )
        policy_steps = max(1, self.policy_steps)
        s["q_margin"] = self.q_margin_sum / policy_steps
        s["q_entropy"] = self.q_entropy_sum / policy_steps
        s["worst_color/success"] = color_success
        s["worst_color/n"] = color_n
        s["worst_shape/success"] = shape_success
        s["worst_shape/n"] = shape_n
        s["worst_held_out/success"] = ho_success
        s["worst_held_out/n"] = ho_n

        lines = [
            "---- eval",
            "---- total",
            self._outcome_line(total),
            "---- target is not held out",
            self._outcome_line(not_held_out),
            "---- target is held out",
            self._outcome_line(held_out),
            f"generalization_gap={s['generalization_gap']:+.3f}",
        ]
        lines += episode_lines(s)
        lines.append(
            f"q_margin={s['q_margin']:.4f} "
            f"q_entropy={s['q_entropy']:.4f}"
        )
        lines.append(
            f"worst_color={color_name} success={color_success:.3f} "
            f"n={color_n}"
        )
        lines.append(
            f"worst_shape={shape_name} success={shape_success:.3f} "
            f"n={shape_n}"
        )
        lines.append(
            f"worst_held_out={ho_name} success={ho_success:.3f} n={ho_n}"
        )
        print("\n".join(lines))
        if writer is not None:
            log_scalars(writer, "eval", s, step)
            writer.add_text(
                "eval/worst_groups",
                f"color={color_name}, shape={shape_name}, held_out={ho_name}",
                step,
            )

    def reset(self):
        self.object_outcomes = np.zeros(
            (self.num_objects, len(OUTCOMES)), dtype=np.int64
        )
        self.outcomes = {name: OutcomeStats() for name in OUTCOMES}
        self.env_steps = 0
        self.reward_sum = 0.0
        self.base_reward_sum = 0.0
        self.shaping_sum = 0.0
        self.policy_steps = 0
        self.q_margin_sum = 0.0
        self.q_entropy_sum = 0.0
