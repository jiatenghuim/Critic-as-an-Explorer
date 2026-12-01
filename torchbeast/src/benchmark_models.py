"""Visual policy and critic features for MiniGrid and Atari."""

import torch
from torch import nn
from torch.nn import functional as F


def visual_encoder(shape, hidden_dim):
    channels, height, width = shape
    if height == 84 and width == 84:
        conv = nn.Sequential(
            nn.Conv2d(channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(),
        )
    else:
        conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
    with torch.no_grad():
        size = conv(torch.zeros(1, *shape)).numel()
    return nn.Sequential(conv, nn.Flatten(), nn.Linear(size, hidden_dim), nn.ReLU())


class VisualEmbedding(nn.Module):
    def __init__(self, shape, hidden_dim, weighted_emb_size=None):
        super().__init__()
        self.visual = visual_encoder(shape, hidden_dim)
        self.pixel_scale = 255.0 if shape[-2:] == (84, 84) else 10.0
        if weighted_emb_size is not None:
            self.weighted_emb = nn.Linear(hidden_dim, weighted_emb_size, bias=False)

    def encode(self, inputs):
        frames = inputs["frame"]
        features = self.visual(frames.flatten(0, 1).float() / self.pixel_scale)
        return features.reshape(*frames.shape[:2], -1)

    def forward(self, inputs, core_state):
        return self.encode(inputs), core_state

    def weight_forward(self, inputs, core_state):
        return self.weighted_emb(self.encode(inputs)), core_state

    @torch.no_grad()
    def copy_critic(self, model):
        self.visual.load_state_dict(model.visual.state_dict())


class VisualPolicy(VisualEmbedding):
    def __init__(self, shape, num_actions, use_lstm, hidden_dim):
        super().__init__(shape, hidden_dim)
        self.num_actions = num_actions
        self.use_lstm = use_lstm
        if use_lstm:
            self.core = nn.LSTM(hidden_dim, hidden_dim)
        self.policy = nn.Linear(hidden_dim, num_actions)
        self.baseline = nn.Linear(hidden_dim, 1)
        self.register_buffer("reward_count", torch.full((), 1e-8))
        self.register_buffer("reward_sum", torch.zeros(()))
        self.register_buffer("reward_m2", torch.zeros(()))

    def initial_state(self, batch_size=1):
        if not self.use_lstm:
            return ()
        return tuple(self.policy.weight.new_zeros(1, batch_size, self.core.hidden_size)
                     for _ in range(2))

    def forward(self, inputs, core_state):
        embedding = self.encode(inputs)
        output = embedding
        if self.use_lstm:
            recurrent = []
            for features, done in zip(embedding.unbind(), inputs["done"].unbind()):
                mask = (~done).view(1, -1, 1)
                output, core_state = self.core(
                    features.unsqueeze(0), tuple(state * mask for state in core_state)
                )
                recurrent.append(output)
            output = torch.cat(recurrent)
        logits = self.policy(output)
        action = (torch.distributions.Categorical(logits=logits).sample()
                  if self.training else logits.argmax(dim=-1))
        return dict(policy_logits=logits, baseline=self.baseline(output).squeeze(-1),
                    action=action, emb=embedding), core_state

    @torch.no_grad()
    def update_running_moments(self, rewards):
        count = rewards.numel()
        delta = rewards.mean() - self.reward_sum / self.reward_count
        self.reward_m2 += (rewards - rewards.mean()).square().sum()
        self.reward_m2 += delta.square() * self.reward_count * count / (self.reward_count + count)
        self.reward_sum += rewards.sum()
        self.reward_count += count

    def get_running_std(self):
        return (self.reward_m2 / self.reward_count).sqrt()
