
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import tyro

from vla.sim.env import EMPTY_ID, ID_COUNT, VecEnv
from vla.evaluate import evaluate
from vla.model import EMBED_DIM, VLA
from vla.config import Config, EnvConfig, EvalConfig, RewardConfig
from vla.metrics.train_metrics import TrainMetrics
from vla.replay_buffer import ReplayBuffer
from vla.utils import create_with_optional_args
from vla.seeding import SeedCategory, get_seeds, set_global_seed


def train():
    args = tyro.cli(Config)
    set_global_seed(args.seed)

    device = args.device
    policy = VLA().to(device)
    target = VLA().to(device)

    aux_classifier = nn.Conv2d(EMBED_DIM, ID_COUNT, kernel_size=1).to(device)
    aux_classifier.train()

    outdir = create_with_optional_args(args.outdir, args)
    writer = SummaryWriter(outdir.joinpath("tensorboard"))

    if args.startfrom is not None:
        ckpt = torch.load(args.startfrom)
        policy.load_state_dict(ckpt["policy_state_dict"])
    target.load_state_dict(policy.state_dict())
    policy.train()
    target.eval()

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.lr, betas=args.betas, weight_decay=args.weight_decay,
    )

    train_envs = VecEnv(
        EnvConfig.from_config(args),
        RewardConfig.from_config(args),
        get_seeds(args.seed, args.num_envs, SeedCategory.Train),
        train=True
    )
    eval_envs = VecEnv(
        EnvConfig.from_config(args),
        RewardConfig.from_config(args),
        get_seeds(args.seed, args.num_envs, SeedCategory.Eval),
        train=False
    )
    replay_buffer = ReplayBuffer(args.buffer_size, 0)
    epsilon_schedule = EpsilonSchedule(
        args.total_train_steps, args.eps_max, args.eps_min, args.decay_frac
    )
    train_metrics = TrainMetrics(device)
    eval_config = EvalConfig.from_config(args)
    obs, entitymaps = train_envs.render(), train_envs.entity_map()
    tokens = train_envs.target_object_command_tokens()

    last_log = 0
    held_out_eval_history = []

    for step in range(0, args.total_train_steps, len(train_envs)):
        obs, entitymaps, tokens = perform_env_steps(
            epsilon_schedule.epsilon(step),
            policy,
            train_envs,
            replay_buffer,
            obs,
            entitymaps,
            tokens,
            train_metrics,
            device,
        )

        if len(replay_buffer) >= args.warmup:
            for _ in range(args.steps_per_iter):
                train_step(
                    policy,
                    target,
                    aux_classifier,
                    args.lam,
                    optimizer,
                    args.batch_size,
                    args.tau,
                    args.gamma,
                    replay_buffer,
                    train_metrics,
                    device,
                )

        if step >= last_log + args.log_every_n_steps:
            last_log += args.log_every_n_steps
            train_metrics.log(
                step,
                buffer_fill=len(replay_buffer) / replay_buffer.maxlen,
                writer=writer,
            )
            train_metrics.reset()
            eval_envs.hard_reset()
            eval_metrics = evaluate(policy, eval_envs, eval_config, device)
            eval_metrics.log(step, writer=writer)
            held_out_eval_history.append(
                (step, eval_metrics.held_out_success_rate)
            )
            print()  # newline
            ckpt = {
                "policy_state_dict": policy.state_dict(),
            }
            torch.save(ckpt, outdir.joinpath(
                ckptname(step, args.total_train_steps)
            ))

    if held_out_eval_history:
        best_step, best_success = max(
            held_out_eval_history, key=lambda p: p[1]
        )
        print(
            f"---- summary best_held_out_eval_success={best_success:.3f} "
        )
        writer.add_scalar("eval/best_held_out_success",
                          best_success, best_step)
    writer.close()


def ckptname(step, total_steps):
    return f"step_{step:0{len(str(total_steps))}}"


def perform_env_steps(
    epsilon: float,
    policy: VLA,
    envs: VecEnv,
    replay_buffer: ReplayBuffer,
    obs: torch.Tensor,
    entitymaps: torch.Tensor,
    tokens: torch.Tensor,
    metrics: TrainMetrics,
    device: torch.device,
):
    obs_dev = VecEnv.obs_to_device(obs, device)
    tokens_dev = torch.as_tensor(tokens, device=device)
    with torch.inference_mode():
        l_gammas, l_betas = policy.encode_language(tokens_dev)
        greedy_actions = (
            policy(obs_dev, l_gammas, l_betas).argmax(dim=-1).cpu().numpy()
        )

    epsilon_randoms, explorations = envs.exploration_actions()
    random_mask = epsilon_randoms < epsilon
    actions = np.where(random_mask, explorations,
                       greedy_actions).astype(np.int64)

    rewards, dones, truncateds, infos = envs.step(actions)
    next_obs, next_entitymaps = envs.render(), envs.entity_map()
    metrics.add_env_steps(epsilon, infos, rewards, random_mask.mean())
    replay_buffer.add(
        obs,
        entitymaps,
        tokens,
        actions,
        rewards,
        dones,
        truncateds,
        next_obs,
        next_entitymaps,
    )

    return next_obs, next_entitymaps, envs.target_object_command_tokens()


def train_step(
    policy: VLA,
    target: VLA,
    aux_classifier: nn.Module,
    lam: float,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    tau: float,
    gamma: float,
    replay_buffer: ReplayBuffer,
    metrics: TrainMetrics,
    device: torch.device,
):
    policy.train()
    (
        b_obs,
        b_entitymaps,
        b_tokens,
        b_actions,
        b_rewards,
        b_dones,
        b_truncateds,
        b_next_obs,
        b_next_entitymaps
    ) = replay_buffer.sample(batch_size)
    b_obs = VecEnv.obs_to_device(b_obs, device)
    b_next_obs = VecEnv.obs_to_device(b_next_obs, device)
    b_entitymaps = torch.from_numpy(b_entitymaps).to(
        device, non_blocking=True).long()
    b_next_entitymaps = torch.from_numpy(
        b_next_entitymaps).to(device, non_blocking=True).long()
    b_tokens = torch.from_numpy(b_tokens).to(device, non_blocking=True)
    b_actions = torch.from_numpy(b_actions).to(device, non_blocking=True)
    b_rewards = torch.from_numpy(b_rewards).to(device, non_blocking=True)
    b_dones = torch.from_numpy(b_dones).to(device, non_blocking=True)
    b_truncateds = torch.from_numpy(b_truncateds).to(device, non_blocking=True)

    l_gammas, l_betas = policy.encode_language(b_tokens)
    q_values = policy(b_obs, l_gammas, l_betas)
    q_sa = q_values.gather(-1, b_actions.unsqueeze(-1)).squeeze(-1)
    assert q_sa.shape == b_rewards.shape

    with torch.inference_mode():
        q, vision_embeddings = policy(
            b_next_obs, l_gammas.detach(), l_betas.detach(), return_vision_embedding=True
        )
        next_actions = q.argmax(-1)
        tg, tb = target.encode_language(b_tokens)
        next_q = (
            target(b_next_obs, tg, tb)
            .gather(-1, next_actions.unsqueeze(-1))
            .squeeze(-1)
        )

        terminal = b_dones | b_truncateds
        target_q = b_rewards + gamma * next_q * (~terminal).float()
    target_q = target_q.clone()
    vision_embeddings = vision_embeddings.clone()
    main_loss = F.smooth_l1_loss(q_sa, target_q)

    aux_pred = aux_classifier(vision_embeddings)
    aux_loss = F.cross_entropy(
        aux_pred, b_entitymaps, ignore_index=EMPTY_ID
    ) * lam

    with torch.no_grad():
        aux_pred_id = aux_pred.argmax(dim=-3)
        valid_mask = (b_entitymaps != EMPTY_ID)
        aux_acc = (aux_pred_id[valid_mask] ==
                   b_entitymaps[valid_mask]).float().mean()

    loss = main_loss*0 + aux_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
    optimizer.step()
    ema_update(policy, target, tau)
    metrics.add_training_step(
        main_loss, aux_loss, aux_acc, q_sa, target_q, grad_norm, terminal.float().mean()
    )


def ema_update(policy: VLA, target: VLA, tau: float):
    with torch.no_grad():
        target_params = list(target.parameters())
        online_params = list(policy.parameters())
        torch._foreach_mul_(target_params, 1.0 - tau)
        torch._foreach_add_(target_params, online_params, alpha=tau)


class EpsilonSchedule:
    def __init__(self, total_steps: int, eps_max: float, eps_min: float, decay_frac: float):
        self.total_steps = total_steps
        self.eps_max = eps_max
        self.eps_min = eps_min
        self.decay_frac = decay_frac

    def epsilon(self, step):
        progress = step / self.total_steps
        return max(self.eps_min, self.eps_max - (self.eps_max - self.eps_min) * min(1.0, progress / self.decay_frac))


if __name__ == "__main__":
    train()
