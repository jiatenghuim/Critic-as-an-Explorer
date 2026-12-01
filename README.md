# CAE: Critic as an Explorer

![Figure](CAE_comp.png)

## Overview

This repository contains the official implementation of **CAE: Critic as an Explorer**, a reinforcement learning exploration framework that repurposes the critic to guide exploration.

The repository provides implementations of the following methods:

- **CAE**
- **CAE+**
- **CAE+ without U**
- **Baseline E3B**

> ⚠️ **Note**: This repository is modified and extended from the open-source repository [E3B](https://github.com/facebookresearch/e3b).

---

## Installation

Create a conda environment and install the required dependencies:

```bash
conda create -n cae python=3.8
conda activate cae

cd CAE/
pip install -r requirements.txt --no-use-pep517
```

Make sure to install MiniHack following the instructions:

```
https://github.com/facebookresearch/minihack
```

---

## Training

All experiments are launched through `main.py`.

---

### Baseline E3B

Train an agent using the E3B baseline:

```bash
cd torchbeast/

# run
OMP_NUM_THREADS=1 python main.py \
  --learning_rate 0.0001 \
  --model e3b \
  --episodic_bonus_type elliptical-icm \
  --savedir ./results/elliptical/ \
  --env MiniHack-MultiRoom-N4-v0 \
  --ridge 0.1 \
  --reward_norm int \
  --intrinsic_reward_coef 1.0 \
  --seed 1 \
  --tensorboard_dir results/tensorboard
```

---

### CAE Variants

Train agents using CAE-based exploration methods:

```bash
cd torchbeast/

# CAE+
OMP_NUM_THREADS=1 python main.py \
  --learning_rate 0.0001 \
  --model caep \
  --episodic_bonus_type caep \
  --savedir ./results/elliptical/ \
  --env MiniHack-MultiRoom-N4-v0 \
  --ridge 0.1 \
  --reward_norm int \
  --intrinsic_reward_coef 1.0 \
  --seed 1 \
  --tensorboard_dir results/tensorboard \
  --weighted_emb_size 256

  
# CAE+ following the paper
OMP_NUM_THREADS=1 python main.py \
  --learning_rate 0.0001 \
  --model caep \
  --episodic_bonus_type caep_root \
  --savedir ./results/elliptical/ \
  --env MiniHack-MultiRoom-N4-v0 \
  --ridge 0.1 \
  --reward_norm int \
  --intrinsic_reward_coef 0.3 \
  --seed 1 \
  --tensorboard_dir results/tensorboard \
  --weighted_emb_size 256


# CAE
OMP_NUM_THREADS=1 python main.py \
  --learning_rate 0.0001 \
  --model cae \
  --episodic_bonus_type cae \
  --savedir ./results/elliptical/ \
  --env MiniHack-MultiRoom-N4-v0 \
  --ridge 0.1 \
  --reward_norm int \
  --intrinsic_reward_coef 1.0 \
  --seed 1 \
  --tensorboard_dir results/tensorboard


# CAE+ without U
OMP_NUM_THREADS=1 python main.py \
  --learning_rate 0.0001 \
  --model caep_wo_u \
  --episodic_bonus_type caep_wo_u \
  --savedir ./results/elliptical/ \
  --env MiniHack-MultiRoom-N4-v0 \
  --ridge 0.1 \
  --reward_norm int \
  --intrinsic_reward_coef 1.0 \
  --seed 1 \
  --tensorboard_dir results/tensorboard
```


> ⚠️ **Note**: For most tasks, the hyperparameter `--weighted_emb_size=256` serves as a reliable default. For simpler tasks, it can be reduced to 128, 64, or 32. If performance is unsatisfactory on more challenging tasks, consider increasing this value. In the paper, parameter statistics are reported using a mid-range configuration.
---

## Logging

Training outputs are saved under:

```
CAE/torchbeast/results/
```

TensorBoard logs:

```
CAE/torchbeast/results/tensorboard
```

Launch TensorBoard:

```bash
tensorboard --logdir ~/CAE/torchbeast/results/tensorboard/
```

---

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{li2026cae,
title    = {CAE: Repurposing the Critic as an Explorer in Deep Reinforcement Learning},
author   = {Yexin Li},
journal  = {Transactions on Machine Learning Research},
issn     = {2835-8856},
year     = {2026},
url      = {https://openreview.net/forum?id=54MOD02xC2}
}
```

---

## License

The majority of this project is licensed under **CC-BY-NC**.  
Please check individual files for specific license headers where applicable.


## Atari and MiniGrid (CUDA)

Use Python 3.11 and a CUDA-enabled PyTorch build that supports your GPU.
The following installation uses the CUDA 13.0 build for the RTX 5060.

```bash
conda create -n cae python=3.11 pip
conda activate cae
python -m pip install torch==2.12.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-atari-minigrid.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
swanlab login
```

The Atari and MiniGrid training entry point uses `--model cae` for CAE and
`--model caep` for CAE+. The matching episodic bonus is selected automatically.
`--require-cuda --device 0` requires GPU 0 for learner updates. Environment
actors and their episodic covariance updates run on CPU.

```bash
python torchbeast/main.py --model cae --env MiniGrid-KeyCorridorS4R3-v0 \
  --seed 1 --total_frames 1000000 --require-cuda --device 0
python torchbeast/main.py --model caep --env ALE/MontezumaRevenge-v5 \
  --seed 1 --total_frames 10000000 --require-cuda --device 0
```

Both environments use the upstream V-trace learner. The episodic elliptical
bonus is the square root of the quadratic form on the visual critic features
concatenated with the one-hot action, as in the paper. The inverse covariance
is updated with Sherman–Morrison and reset at episode boundaries.
CAE+ learns a projection using inverse dynamics. Its inverse-dynamics loss
skips transitions whose next observation comes from an automatic reset.
MiniGrid uses its egocentric symbolic image and direction, with the LSTM
enabled by default. Atari uses ALE v5 with sticky actions, grayscale 84×84
observations, four-frame action repeat and four stacked observations.
`total_frames` counts agent decisions consumed by the learner. Atari therefore
runs up to four emulator frames for each counted decision. The values above
are starting budgets for these ports.

Training logs to SwanLab project `cae` in workspace `wuzhe49` by default.
Runs are grouped by environment and labeled by model. Compare
`mean_episode_return` using the raw environment reward and MiniGrid
`success_rate` across seeds. Both metrics are emitted when a batch contains
completed episodes. Losses, intrinsic reward, episode count and episode
length are also logged. For a run without cloud access, use
`--swanlab-mode offline` and upload its run directory later with
`swanlab sync <run-directory>`.

To run the complete matrix sequentially on one GPU from the repository root:

```bash
set -e
envs=(
  MiniGrid-KeyCorridorS4R3-v0 MiniGrid-MultiRoom-N6-v0
  MiniGrid-LavaCrossingS9N1-v0 MiniGrid-LavaCrossingS9N2-v0
  MiniGrid-MemoryS13Random-v0
  ALE/MontezumaRevenge-v5 ALE/Gravitar-v5 ALE/Venture-v5
  ALE/PrivateEye-v5 ALE/Frostbite-v5
)
for env in "${envs[@]}"; do
  steps=1000000
  [[ "$env" == ALE/* ]] && steps=10000000
  for model in cae caep; do
    for seed in 1 2 3; do
      python torchbeast/main.py --env "$env" --model "$model" --seed "$seed" \
        --total_frames "$steps" --require-cuda --device 0
    done
  done
done
```
