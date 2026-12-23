import numpy as np


class ReplayBuffer:
    def __init__(self, maxlen: int, seed: int):
        self.maxlen = maxlen
        self.gen = np.random.default_rng(seed)

        self.size = 0
        self.ptr = 0

        self.images = None
        self.entitymaps = None
        self.command_tokens = None
        self.actions = None
        self.rewards = None
        self.dones = None
        self.truncateds = None
        self.next_images = None
        self.next_entitymaps = None

    def _write(self, buf, batch):
        n = batch.shape[0]
        end = self.ptr + n
        if end <= self.maxlen:
            buf[self.ptr: end] = batch
        else:
            first = self.maxlen - self.ptr
            buf[self.ptr:] = batch[:first]
            buf[: n - first] = batch[first:]

    def _overwrite(self, buf, batch):
        buf[:] = batch[-self.maxlen:]

    def add(
        self, images, entitymaps, command_tokens, actions, rewards, dones, truncateds, next_images, next_entitymaps
    ):

        if self.images is None:
            self._allocate(images, entitymaps, command_tokens, actions,
                           rewards, dones, truncateds)

        n = images.shape[0]
        if n >= self.maxlen:
            self._overwrite(self.images, images)
            self._overwrite(self.entitymaps, entitymaps)
            self._overwrite(self.command_tokens, command_tokens)
            self._overwrite(self.actions, actions)
            self._overwrite(self.rewards, rewards)
            self._overwrite(self.dones, dones)
            self._overwrite(self.truncateds, truncateds)
            self._overwrite(self.next_images, next_images)
            self._overwrite(self.next_entitymaps, next_entitymaps)
            self.ptr = 0
            self.size = self.maxlen
            return

        for buf, batch in (
            (self.images, images),
            (self.entitymaps, entitymaps),
            (self.next_images, next_images),
            (self.next_entitymaps, next_entitymaps),
            (self.command_tokens, command_tokens),
            (self.actions, actions),
            (self.rewards, rewards),
            (self.dones, dones),
            (self.truncateds, truncateds),
        ):
            self._write(buf, batch)
        self.ptr = (self.ptr + n) % self.maxlen
        self.size = min(self.size + n, self.maxlen)

    def sample(self, k: int):
        idx = self.gen.choice(self.size, size=k, replace=False)

        return (
            self.images[idx],
            self.entitymaps[idx],
            self.command_tokens[idx],
            self.actions[idx],
            self.rewards[idx],
            self.dones[idx],
            self.truncateds[idx],
            self.next_images[idx],
            self.next_entitymaps[idx],
        )

    def __len__(self):
        return self.size

    def _allocate(self, images, entitymaps, command_tokens, actions, rewards, dones, truncateds):
        def empty_like(sample, dtype=None):
            dtype = sample.dtype if dtype is None else dtype
            return np.empty((self.maxlen, *sample.shape[1:]), dtype=dtype)

        self.images = empty_like(images)
        self.entitymaps = empty_like(entitymaps)
        self.command_tokens = empty_like(command_tokens)
        self.actions = empty_like(actions)
        self.rewards = empty_like(rewards)
        self.dones = empty_like(dones)
        self.truncateds = empty_like(truncateds)
        self.next_images = empty_like(images)
        self.next_entitymaps = empty_like(entitymaps)
