import torch


from vla.config import EvalConfig
from vla.sim.env import VecEnv
from vla.metrics.eval_metrics import EvalMetrics
from vla.model import VLA


def evaluate(policy: VLA, envs: VecEnv, eval_config: EvalConfig, device):
    policy.eval()
    metrics = EvalMetrics()
    obs = envs.render()
    tokens = envs.target_object_command_tokens()
    for _ in range(0, eval_config.total_eval_steps, len(envs)):
        target_ids = envs.target_ids()
        obs_dev = VecEnv.obs_to_device(obs, device)
        tokens_dev = torch.as_tensor(tokens, device=device)
        with torch.inference_mode():
            gamma, beta = policy.encode_language(tokens_dev)
            q_values = policy(obs_dev, gamma, beta)
            metrics.add_policy_stats(q_values)
        actions = q_values.argmax(dim=-1).cpu().numpy()
        rewards, dones, truncateds, infos = envs.step(actions)
        next_obs = envs.render()
        metrics.add_env_steps(infos, rewards, target_ids)
        obs, tokens = next_obs, envs.target_object_command_tokens()
    return metrics
