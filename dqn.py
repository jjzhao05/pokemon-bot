import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import N_ACTIONS, N_OPPONENT_SLOTS, N_SWITCHES, OBS_SIZE, USE_CUDA
from features import ACTIVE_MATCHUP_SIZE, OPPONENT_SLOT_SIZE, SWITCH_BLOCK_SIZE

SWITCHES_SIZE = N_SWITCHES * SWITCH_BLOCK_SIZE
OPPONENTS_SIZE = N_OPPONENT_SLOTS * OPPONENT_SLOT_SIZE
GLOBAL_SIZE = OBS_SIZE - SWITCHES_SIZE - ACTIVE_MATCHUP_SIZE - OPPONENTS_SIZE
MON_ENCODING_SIZE = 32


# get device (CUDA if available, otherwise CPU)
def get_device():
    if USE_CUDA:
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("CUDA not available. Falling back to CPU.")

    return torch.device("cpu")


DEVICE = get_device()


class MonEncoder(nn.Module):
    def __init__(self, in_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_size, 64),
            nn.ReLU(),
            nn.Linear(64, MON_ENCODING_SIZE),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class QNetwork(nn.Module):
    def __init__(self):
        super(QNetwork, self).__init__()

        self.switch_encoder = MonEncoder(SWITCH_BLOCK_SIZE)
        self.opponent_encoder = MonEncoder(OPPONENT_SLOT_SIZE)

        head_in = GLOBAL_SIZE + ACTIVE_MATCHUP_SIZE + N_SWITCHES * MON_ENCODING_SIZE + 2 * MON_ENCODING_SIZE
        self.trunk = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(128, 1)
        self.advantage_head = nn.Linear(128, N_ACTIONS)

    def forward(self, x):
        idx = 0
        global_feats = x[:, idx:idx + GLOBAL_SIZE]
        idx += GLOBAL_SIZE

        switch_blocks = x[:, idx:idx + SWITCHES_SIZE].view(-1, N_SWITCHES, SWITCH_BLOCK_SIZE)
        idx += SWITCHES_SIZE

        matchup_feats = x[:, idx:idx + ACTIVE_MATCHUP_SIZE]
        idx += ACTIVE_MATCHUP_SIZE

        opponent_blocks = x[:, idx:idx + OPPONENTS_SIZE].view(-1, N_OPPONENT_SLOTS, OPPONENT_SLOT_SIZE)
        idx += OPPONENTS_SIZE

        encoded_switches = self.switch_encoder(switch_blocks)
        encoded_switches = encoded_switches.reshape(encoded_switches.size(0), -1)

        encoded_opponents = self.opponent_encoder(opponent_blocks)
        max_opponents = encoded_opponents.max(dim=1).values
        mean_opponents = encoded_opponents.mean(dim=1)

        combined = torch.cat(
            [global_feats, matchup_feats, encoded_switches, max_opponents, mean_opponents],
            dim=-1,
        )

        trunk_out = self.trunk(combined)
        value = self.value_head(trunk_out)
        advantage = self.advantage_head(trunk_out)
        return value + (advantage - advantage.mean(dim=-1, keepdim=True))


# records one experience in the replay buffer
@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    next_mask: np.ndarray
    done: bool


# stores past experiences for training
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    # adds a new experience to the buffer
    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ):
        self.buffer.append(Transition(obs, action, reward, next_obs, next_mask, done))

    # randomly subsamples experiences for training
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)

        obs = np.array([t.obs for t in batch], dtype=np.float32)
        actions = np.array([t.action for t in batch], dtype=np.int64)
        rewards = np.array([t.reward for t in batch], dtype=np.float32)
        next_obs = np.array([t.next_obs for t in batch], dtype=np.float32)
        next_masks = np.array([t.next_mask for t in batch], dtype=bool)
        dones = np.array([t.done for t in batch], dtype=np.float32)

        return obs, actions, rewards, next_obs, next_masks, dones

    def __len__(self):
        return len(self.buffer)


# main DQN agent class
class DQNAgent:

    def __init__(
        self,
        gamma: float = 0.99,
        lr: float = 3e-5,
        batch_size: int = 64,
        buffer_size: int = 100_000,
        target_update_freq: int = 2500,
    ):
        self.device = DEVICE
        self.q_net = QNetwork().to(self.device)
        self.target_net = QNetwork().to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

        self.replay_buffer = ReplayBuffer(buffer_size)

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.train_steps = 0

        print(f"DQN using {self.device}")

    # selects legal actions and applies epsilon-greedy exploration
    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        epsilon: float,
    ) -> int:

        valid_actions = np.where(action_mask)[0]

        if len(valid_actions) == 0:
            raise RuntimeError("No valid actions available.")

        # determines move based on epsilon-greedy strategy
        if random.random() < epsilon:
            return int(np.random.choice(valid_actions))

        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_net(obs_tensor).squeeze(0)

        mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=self.device)

        # assigns super negative Q-values to illegal actions to ensure they are not selected
        q_values = q_values.masked_fill(~mask_tensor, float("-1e9"))

        return int(torch.argmax(q_values).item())

    # stores an experience in the replay buffer
    def store(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ):
        self.replay_buffer.push(obs, action, reward, next_obs, next_mask, done)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, next_masks, dones = self.replay_buffer.sample(
            self.batch_size
        )

        # convert to tensors
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
        actions_tensor = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_obs_tensor = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        dones_tensor = torch.tensor(dones, dtype=torch.float32, device=self.device)
        next_masks_tensor = torch.tensor(next_masks, dtype=torch.bool, device=self.device)

        # predict q values for current states and actions taken
        q_values = self.q_net(obs_tensor)

        # get actual values for actions taken
        current_q = q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: pick the best next action with q_net, evaluate it with target_net
            next_q_online = self.q_net(next_obs_tensor)
            next_q_online = next_q_online.masked_fill(~next_masks_tensor, float("-1e9"))
            best_actions = next_q_online.argmax(1)

            next_q_target = self.target_net(next_obs_tensor)
            max_next_q = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)

            target_q = rewards_tensor + self.gamma * max_next_q * (1 - dones_tensor)

        # loss and backpropagation
        loss = F.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)

        self.optimizer.step()

        self.train_steps += 1

        if self.train_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return loss.item()

    # saves model checkpoint
    def save(self, path: str, episode: int = 0):
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "train_steps": self.train_steps,
                "episode": episode,
            },
            path,
        )

    # load model from checkpoint
    def load(self, path: str) -> dict:
        # load onto CPU first, then move to the active device
        checkpoint = torch.load(path, map_location=torch.device('cpu'), weights_only=False)

        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.train_steps = checkpoint.get("train_steps", 0)

        self.q_net.to(self.device)
        self.target_net.to(self.device)

        for state in self.optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(self.device)

        return checkpoint

    # saves network weights
    def save_q_net(self, path: str):
        torch.save(self.q_net.state_dict(), path)

    # loads network weights
    def load_q_net(self, path: str):
        # load onto CPU first, then move to the active device
        state_dict = torch.load(path, map_location=torch.device("cpu"))
        self.q_net.load_state_dict(state_dict)
        self.q_net.to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())