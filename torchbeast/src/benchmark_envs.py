"""Gymnasium environments for the CAE benchmarks."""

import re

import numpy as np

ATARI_GAMES = {
    "montezumasrevenge": "MontezumaRevenge",
    "montezumarevenge": "MontezumaRevenge",
    "gravitar": "Gravitar",
    "venture": "Venture",
    "privateeye": "PrivateEye",
    "frostbite": "Frostbite",
}
MINIGRID_TASKS = (
    "KeyCorridorS4R3", "MultiRoom-N6", "LavaCrossingS9N1",
    "LavaCrossingS9N2", "MemoryS13Random",
)


def canonical_env_id(name):
    game = re.sub(r"[^a-z]", "", name.lower())
    if game in ATARI_GAMES:
        return f"ALE/{ATARI_GAMES[game]}-v5"
    task = name[:-3] if name.endswith("-v0") else name
    if task in MINIGRID_TASKS:
        return f"MiniGrid-{task}-v0"
    return name


def is_benchmark(name):
    return name.startswith(("ALE/", "MiniGrid-"))


def make_benchmark_env(flags):
    import gymnasium as gym

    if flags.env.startswith("MiniGrid-"):
        import minigrid

        gym.register_envs(minigrid)

        class MiniGridImage(gym.ObservationWrapper):
            def __init__(self, env):
                super().__init__(env)
                shape = env.observation_space["image"].shape
                self.observation_space = gym.spaces.Box(
                    0, 255, shape=(4, *shape[:2]), dtype=np.uint8
                )

            def observation(self, observation):
                image = np.moveaxis(observation["image"], -1, 0)
                direction = np.full_like(image[:1], observation["direction"])
                return np.concatenate((image, direction))

        return MiniGridImage(gym.make(flags.env))

    import ale_py

    gym.register_envs(ale_py)
    env = gym.make(flags.env, frameskip=1)
    env = gym.wrappers.AtariPreprocessing(
        env, screen_size=84, frame_skip=4, terminal_on_life_loss=False
    )
    return gym.wrappers.FrameStackObservation(env, flags.num_input_frames)
