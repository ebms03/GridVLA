from collections import defaultdict
from typing import Iterable

import numpy as np
import torch

from vla.config import EnvConfig, RewardConfig
from vla.constants import MOVES, SPRITE_SIZE, WORLD_PERIMETER, WORLD_SIZE
from vla.sim.objects import ALL_OBJECTS_IDS, COLORED_OBJECTS,  TRAINING_OBJECTS_IDS
from vla.sim.rendering import AGENT_SPRITE, COLORED_SPRITES, stamp
from vla.tokenizer import Tokenizer


EMPTY_ID = len(COLORED_OBJECTS)
AGENT_ID = EMPTY_ID+1
ID_COUNT = AGENT_ID+1


class VecEnv:
    def __init__(self, cfg: EnvConfig, reward_config: RewardConfig, seeds: Iterable[int], train: bool):
        self.envs = [Env(cfg, reward_config, seed, train) for seed in seeds]

    def step(self, actions, autoreset=True):
        rewards = []
        dones = []
        terminateds = []
        infos = defaultdict(list)
        for action, env in zip(actions, self.envs):
            reward, done, terminated, info = env.step(action, autoreset)
            rewards.append(reward)
            dones.append(done)
            terminateds.append(terminated)
            for k, v in info.items():
                infos[k].append(v)
        return np.asarray(rewards, np.float32), np.asarray(dones, np.bool), np.asarray(terminateds, np.bool), {k: np.asarray(v) for k, v in infos.items()}

    def hard_reset(self):
        for env in self.envs:
            env.hard_reset()

    def reset(self):
        for env in self.envs:
            env.reset()

    def render(self):
        buffer = np.zeros((len(self), 3, WORLD_SIZE*SPRITE_SIZE,
                          WORLD_SIZE*SPRITE_SIZE), np.uint8)
        for img, env in zip(buffer, self.envs):
            env.render(into=img)
        return buffer

    def entity_map(self):
        buffer = np.zeros((len(self), WORLD_SIZE,
                          WORLD_SIZE), np.long)
        for _map, env in zip(buffer, self.envs):
            env.id_map(into=_map)
        return buffer

    @staticmethod
    def obs_to_device(obs, device):
        return Env.obs_to_device(obs, device)

    def target_object_command_tokens(self):
        return np.asarray([env.target_object_command_tokens() for env in self.envs])

    def target_ids(self):
        return np.asarray([env.target_obj_id for env in self.envs], np.uint64)

    def target_pos(self):
        return np.asarray([env.target_obj_position for env in self.envs], np.uint64)

    def agent_pos(self):
        return np.asarray([env.agent for env in self.envs], np.uint64)

    def exploration_actions(self):
        randoms, actions = [], []
        for env in self.envs:
            r, a = env.exploration_actions()
            randoms.append(r)
            actions.append(a)
        return np.asarray(randoms), np.asarray(actions)

    def __len__(self):
        return len(self.envs)


class Env:
    def __init__(self, cfg: EnvConfig, reward_cfg: RewardConfig, seed: int, train: bool):
        self.cfg, self.reward_cfg, self.seed, self.train = cfg, reward_cfg, seed, train
        self._available_objects = TRAINING_OBJECTS_IDS if train else ALL_OBJECTS_IDS
        self._entity_map = np.zeros((WORLD_SIZE, WORLD_SIZE), np.long)
        self._render_map = np.zeros(
            (3, WORLD_SIZE*SPRITE_SIZE, WORLD_SIZE*SPRITE_SIZE), np.uint8
        )
        self.hard_reset()

    def step(self, action, autoreset=True):
        pre_step_distance = abs(self.agent[0] - self.target_obj_position[0]) + abs(
            self.agent[1] - self.target_obj_position[1])

        self.agent = np.clip(self.agent + MOVES[action], 0, WORLD_SIZE-1)
        self.step_count += 1
        post_step_distance = abs(self.agent[0] - self.target_obj_position[0]) + abs(
            self.agent[1] - self.target_obj_position[1])

        agent_index = tuple(self.agent)
        hit_object_id = self._entity_map[agent_index]
        done = hit_object_id != EMPTY_ID
        success = hit_object_id == self.target_obj_id
        fail = done and not success
        terminated = not done and self.step_count >= self.cfg.max_steps
        stuck = not done and terminated

        base_reward = (1 if success else -1 if fail else 0) - \
            self.reward_cfg.step_penalty
        shaping = self.reward_cfg.shaping * \
            (pre_step_distance - self.reward_cfg.gamma * post_step_distance)
        reward = base_reward + shaping
        self.episode_return += reward
        episode_step = self.step_count
        episode_return = self.episode_return

        if (done or terminated) and autoreset:
            self.reset()

        info = {
            "success": success,
            "fail": fail,
            "stuck": stuck,
            "base_reward": base_reward,
            "shaping": shaping,
            "distance": post_step_distance,
            "episode_step": episode_step,
            "episode_return": episode_return,
        }

        return reward, done, terminated, info

    def reset(self):
        self._clear_maps()
        self._set_agent()
        self._set_objects()
        self.step_count = 0
        self.episode_return = 0.0

    def hard_reset(self):
        self._set_seed()
        self.reset()

    def render(self, into=None):
        if into is not None:
            into[...] = self._render_map.copy()
            stamp(into, AGENT_SPRITE, *self.agent)
            return into
        else:
            _map = self._render_map.copy()
            stamp(_map, AGENT_SPRITE, *self.agent)
            return _map

    def id_map(self, into=None):
        if into is not None:
            into[...] = self._entity_map.copy()
            into[tuple(self.agent)] = AGENT_ID
            return into
        else:
            _map = self._entity_map.copy()
            _map[tuple(self.agent)] = AGENT_ID
            return _map

    @staticmethod
    def obs_to_device(obs: np.ndarray, device):
        obs = torch.as_tensor(obs, device=device).float().div_(255.0)
        return obs

    def target_object_command_tokens(self):
        return self.target_obj_tokens

    def exploration_actions(self):
        randoms = self.action_rng.random()
        actions = self.action_rng.integers(0, len(MOVES))
        return randoms, actions

    def _set_agent(self):
        c = WORLD_SIZE//2
        self.agent = self.env_rng.integers(c-1, c+1, (2,), np.int64)

    def _set_objects(self):
        start = self.env_rng.random() * len(WORLD_PERIMETER)
        placement_indices = np.linspace(start, len(
            WORLD_PERIMETER)+start, self.cfg.objcount, endpoint=False).astype(np.long) % len(WORLD_PERIMETER)
        placement_perm = self.env_rng.permutation(len(placement_indices))
        avail_obj_perm = self.env_rng.permutation(len(self._available_objects))
        self.target_obj_id = self._available_objects[avail_obj_perm[0]]

        if self.train:
            # ensure at least one object with same color and one with same shape exists
            for i in range(1, len(self._available_objects)):
                next_obj = self._available_objects[avail_obj_perm[i]]
                if next_obj % 8 == self.target_obj_id % 8:
                    avail_obj_perm[i], avail_obj_perm[1] = avail_obj_perm[1], avail_obj_perm[i]
                    break
            for i in range(2, len(self._available_objects)):
                next_obj = self._available_objects[avail_obj_perm[i]]
                if next_obj // 8 == self.target_obj_id // 8:
                    avail_obj_perm[i], avail_obj_perm[2] = avail_obj_perm[2], avail_obj_perm[i]
                    break

        self.target_obj_tokens = Tokenizer.tokenize(
            COLORED_OBJECTS[self.target_obj_id]
        )
        self.target_obj_position = np.asarray(
            WORLD_PERIMETER[placement_indices[placement_perm[0]]], np.long
        )
        for place, avail_idx in zip(placement_perm, avail_obj_perm):
            r, c = WORLD_PERIMETER[placement_indices[place]]
            obj = self._available_objects[avail_idx]
            self._entity_map[(r, c)] = obj
            stamp(self._render_map, COLORED_SPRITES[obj], r, c)

    def _clear_maps(self):
        self._entity_map[...] = EMPTY_ID
        self._render_map[...] = 0

    def _set_seed(self):
        root = np.random.SeedSequence(self.seed)
        a, b = root.generate_state(2)
        self.env_rng = np.random.default_rng(a)
        self.action_rng = np.random.default_rng(b)
