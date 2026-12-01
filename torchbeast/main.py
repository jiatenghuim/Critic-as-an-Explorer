# Original code Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the original license in the LICENSE file.
#
# Modified in 2025
#   - Added CAE, CAE+, CAE+ w/o U algorithms
#   - Simplified unrelated parts
#
# Additional modifications are released under CC BY-NC 4.0


from src.arguments import parser
from src.benchmark_envs import canonical_env_id, is_benchmark

from src.algos.e3b import train as train_e3b
from src.algos.cae import train as train_cae
from src.algos.caep import train as train_caep
from src.algos.caep_wo_u import train as train_caep_wo_u


import os
import numpy as np
os.environ["OMP_NUM_THREADS"] = "1"


def main(flags):
    flags.env = canonical_env_id(flags.env)
    benchmark = is_benchmark(flags.env)
    if flags.num_input_frames is None:
        flags.num_input_frames = 4 if flags.env.startswith("ALE/") else 1
    if flags.hidden_dim is None:
        flags.hidden_dim = 256 if benchmark else 1024
    if flags.num_threads is None:
        flags.num_threads = 1 if benchmark else 4
    if flags.swanlab_mode is None:
        flags.swanlab_mode = "online" if benchmark else "disabled"
    if flags.episodic_bonus_type is None:
        flags.episodic_bonus_type = {
            "cae": "cae", "caep": "caep", "caep_wo_u": "caep_wo_u",
            "e3b": "elliptical-icm",
        }.get(flags.model, "none")
    if flags.require_cuda and flags.disable_cuda:
        parser.error("--require-cuda and --disable_cuda are mutually exclusive")
    if flags.require_cuda:
        import torch

        if not torch.cuda.is_available() or not 0 <= flags.device < torch.cuda.device_count():
            parser.error(f"CUDA device {flags.device} is unavailable")
    if benchmark:
        if flags.model not in ("cae", "caep"):
            parser.error("Atari and MiniGrid support --model cae and --model caep")
        bonus_types = {"cae"} if flags.model == "cae" else {"caep"}
        if flags.episodic_bonus_type not in bonus_types:
            parser.error("episodic bonus type must match the benchmark model")
        if min(flags.batch_size, flags.num_actors, flags.num_threads, flags.total_frames,
               flags.unroll_length, flags.hidden_dim, flags.weighted_emb_size,
               flags.num_input_frames, flags.ridge) <= 0:
            parser.error("rollout dimensions, frame counts and ridge must be positive")
        if flags.num_buffers < flags.batch_size:
            parser.error("--num_buffers must be at least --batch_size")
        if flags.env.startswith("MiniGrid-") and flags.num_input_frames != 1:
            parser.error("MiniGrid uses one observation per step with optional LSTM memory")
    print(flags)
    flags.use_lstm = (flags.use_lstm == 1)


    if flags.num_contexts != -1:
        flags.fix_seed = True
        flags.env_seed = list(np.random.RandomState(flags.seed).choice(100000, flags.num_contexts, replace=False))
        flags.env_seed = [int(i) for i in flags.env_seed]
        print(flags.env_seed)


    if flags.model == 'e3b':
        train_e3b(flags)
    elif flags.model == 'cae':
        train_cae(flags)
    elif flags.model == 'caep':
        train_caep(flags)
    elif flags.model == 'caep_wo_u':
        train_caep_wo_u(flags)
    else:
        raise NotImplementedError("model has not been implemented !!!")


if __name__ == '__main__':
    flags = parser.parse_args()
    main(flags)




