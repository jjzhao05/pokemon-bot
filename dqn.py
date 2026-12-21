import os
import random
from collections import deque
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    N_ACTIONS,
    N_MOVES,
    N_OPPONENT_SLOTS,
    N_SWITCHES,
    USE_CUDA,
    ENCODERS,
    DQNConfig,
)
from features import (
    ACTIVE_MATCHUP_SIZE,
    MOVE_BLOCK_SIZE,
    OBS_LAYOUT,
    OBS_SIZE,
    OPPONENT_SLOT_SIZE,
    SWITCH_BLOCK_SIZE,
)

# bump whenever QNetwork's parameter shapes or the observation layout change
ARCH_VERSION = 2

MON_ENCODING_SIZE = 32
CONTEXT_SIZE = 128

# candidate kinds, in action-id order: 0-3 moves, 4-7 Tera moves, 8-12 switches
KIND_MOVE, KIND_TERA, KIND_SWITCH = 0, 1, 2
CANDIDATE_KINDS = [KIND_MOVE] * N_MOVES + [KIND_TERA] * N_MOVES + [KIND_SWITCH] * N_SWITCHES


ENCODER_DEFAULTS = {"encoder": "mlp", "attn_dim": 64, "attn_layers": 2, "gru_history": 4}


def encoder_meta(config: DQNConfig) -> dict:
    """The config fields that change parameter shapes, recorded in checkpoint metadata."""
    meta = {"encoder": config.encoder}
    if config.encoder == "attention":
        meta.update(attn_dim=config.attn_dim, attn_layers=config.attn_layers)
    elif config.encoder == "gru":
        meta.update(gru_history=config.gru_history)
    return meta


class IncompatibleCheckpoint(ValueError):
    """Raised when a checkpoint was made by a different architecture/layout."""


# get device (CUDA if available, otherwise CPU)
def get_device():
    if USE_CUDA:
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("CUDA not available. Falling back to CPU.")

    return torch.device("cpu")


DEVICE = get_device()


def _slice(x, name):
    start, end = OBS_LAYOUT[name]
    return x[:, start:end]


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


def _score_head():
    return nn.Sequential(
        nn.Linear(CONTEXT_SIZE + MON_ENCODING_SIZE, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )


class QNetwork(nn.Module):
    """Dueling Q network that scores each action from its own candidate embedding.

    Every legal action is a candidate (a move, a Tera move or a switch). Candidates
    are encoded by shared encoders and scored by a shared head against the battle
    context, so move/switch slots share weights instead of each owning an output unit.

    Two heads read the same body: `advantage_head` (RL) and `policy_head` (behaviour
    cloning pretraining). Keeping them separate means pretraining never has to
    pretend that cross-entropy logits are Q-values.
    """

    def __init__(self, config: DQNConfig = None):
        super().__init__()
        config = config or DQNConfig()
        if config.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {config.encoder!r}")
        self.encoder_type = config.encoder

        self.kind_embedding = nn.Embedding(3, MON_ENCODING_SIZE)
        self.register_buffer("kind_ids", torch.tensor(CANDIDATE_KINDS, dtype=torch.long))

        self.history_len = config.history_len

        if self.encoder_type == "attention":
            self._build_attention_body(config)
        else:
            self._build_mlp_body()
            if self.encoder_type == "gru":
                # runs over the per-turn context vectors of the recent-turn window
                self.gru = nn.GRU(CONTEXT_SIZE, CONTEXT_SIZE, batch_first=True)

        self.value_head = nn.Linear(CONTEXT_SIZE, 1)
        self.advantage_head = _score_head()
        self.policy_head = _score_head()

    def _build_mlp_body(self):
        self.move_encoder = MonEncoder(MOVE_BLOCK_SIZE)
        self.switch_encoder = MonEncoder(SWITCH_BLOCK_SIZE)
        self.opponent_encoder = MonEncoder(OPPONENT_SLOT_SIZE)

        ctx_in = (
            (OBS_LAYOUT["basic"][1] - OBS_LAYOUT["basic"][0])
            + (OBS_LAYOUT["tail"][1] - OBS_LAYOUT["tail"][0])
            + ACTIVE_MATCHUP_SIZE
            + 4 * MON_ENCODING_SIZE  # opponent max/mean + own move/switch means
        )
        self.trunk = nn.Sequential(
            nn.Linear(ctx_in, 256),
            nn.ReLU(),
            nn.Linear(256, CONTEXT_SIZE),
            nn.ReLU(),
        )

    def _build_attention_body(self, config: DQNConfig):
        """Entity transformer: one token each for the field, every move, every switch
        and every opponent slot; self-attention lets each candidate see the others."""
        d = config.attn_dim
        field_in = (
            (OBS_LAYOUT["basic"][1] - OBS_LAYOUT["basic"][0])
            + (OBS_LAYOUT["tail"][1] - OBS_LAYOUT["tail"][0])
            + ACTIVE_MATCHUP_SIZE
        )
        self.field_proj = nn.Linear(field_in, d)
        self.move_proj = nn.Linear(MOVE_BLOCK_SIZE, d)
        self.switch_proj = nn.Linear(SWITCH_BLOCK_SIZE, d)
        self.opponent_proj = nn.Linear(OPPONENT_SLOT_SIZE, d)
        # 0 field, 1 move, 2 switch, 3 opponent
        self.token_type = nn.Embedding(4, d)
        self.register_buffer(
            "token_type_ids",
            torch.tensor([0] + [1] * N_MOVES + [2] * N_SWITCHES + [3] * N_OPPONENT_SLOTS),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.attn_heads,
            dim_feedforward=2 * d,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.attn_layers, enable_nested_tensor=False)
        self.token_norm = nn.LayerNorm(d)

        self.context_out = nn.Sequential(nn.Linear(d, CONTEXT_SIZE), nn.ReLU())
        self.candidate_out = nn.Sequential(nn.Linear(d, MON_ENCODING_SIZE), nn.ReLU())

    def _encode(self, x, history=None):
        if self.encoder_type == "attention":
            return self._encode_attention(x)
        if self.encoder_type == "gru":
            return self._encode_gru(x, history)
        return self._encode_mlp(x)

    def _encode_gru(self, x, history):
        """history: [B, history_len, OBS] of previous turns, oldest first (zeros if None).
        Candidates come from the current turn; the context is the GRU's final state."""
        batch = x.size(0)
        if history is None:
            history = x.new_zeros(batch, self.history_len, x.size(-1))

        frames = torch.cat([history, x.unsqueeze(1)], dim=1)  # [B, K, OBS]
        k = frames.size(1)
        contexts, candidates = self._encode_mlp(frames.reshape(batch * k, -1))

        out, _ = self.gru(contexts.reshape(batch, k, -1))
        return out[:, -1], candidates.reshape(batch, k, *candidates.shape[1:])[:, -1]

    def _encode_attention(self, x):
        batch = x.size(0)

        move_blocks = _slice(x, "moves").reshape(batch, N_MOVES, MOVE_BLOCK_SIZE)
        switch_blocks = _slice(x, "switches").reshape(batch, N_SWITCHES, SWITCH_BLOCK_SIZE)
        opponent_blocks = _slice(x, "opponents").reshape(batch, N_OPPONENT_SLOTS, OPPONENT_SLOT_SIZE)
        field = torch.cat([_slice(x, "basic"), _slice(x, "tail"), _slice(x, "matchup")], dim=-1)

        tokens = torch.cat(
            [
                self.field_proj(field).unsqueeze(1),
                self.move_proj(move_blocks),
                self.switch_proj(switch_blocks),
                self.opponent_proj(opponent_blocks),
            ],
            dim=1,
        )
        tokens = tokens + self.token_type(self.token_type_ids)
        tokens = self.token_norm(self.transformer(tokens))

        context = self.context_out(tokens[:, 0])

        move_tokens = tokens[:, 1:1 + N_MOVES]
        switch_tokens = tokens[:, 1 + N_MOVES:1 + N_MOVES + N_SWITCHES]
        candidates = self.candidate_out(torch.cat([move_tokens, move_tokens, switch_tokens], dim=1))
        candidates = candidates + self.kind_embedding(self.kind_ids)
        return context, candidates

    def _encode_mlp(self, x):
        batch = x.size(0)

        move_blocks = _slice(x, "moves").reshape(batch, N_MOVES, MOVE_BLOCK_SIZE)
        switch_blocks = _slice(x, "switches").reshape(batch, N_SWITCHES, SWITCH_BLOCK_SIZE)
        opponent_blocks = _slice(x, "opponents").reshape(batch, N_OPPONENT_SLOTS, OPPONENT_SLOT_SIZE)

        move_emb = self.move_encoder(move_blocks)
        switch_emb = self.switch_encoder(switch_blocks)
        opp_emb = self.opponent_encoder(opponent_blocks)

        context = self.trunk(
            torch.cat(
                [
                    _slice(x, "basic"),
                    _slice(x, "tail"),
                    _slice(x, "matchup"),
                    opp_emb.max(dim=1).values,
                    opp_emb.mean(dim=1),
                    move_emb.mean(dim=1),
                    switch_emb.mean(dim=1),
                ],
                dim=-1,
            )
        )

        # one candidate per action id; a Tera move reuses its move's embedding
        candidates = torch.cat([move_emb, move_emb, switch_emb], dim=1)
        candidates = candidates + self.kind_embedding(self.kind_ids)
        return context, candidates

    @staticmethod
    def _score(head, context, candidates):
        expanded = context.unsqueeze(1).expand(-1, candidates.size(1), -1)
        return head(torch.cat([expanded, candidates], dim=-1)).squeeze(-1)

    def forward(self, x, mask=None, history=None):
        """Q-values [B, N_ACTIONS]. With `mask`, the dueling mean runs over legal
        actions only, so illegal slots can't shift the value/advantage split.
        `history` is only used by the gru encoder."""
        context, candidates = self._encode(x, history)

        value = self.value_head(context)
        advantage = self._score(self.advantage_head, context, candidates)

        if mask is None:
            mean_adv = advantage.mean(dim=-1, keepdim=True)
        else:
            m = mask.to(advantage.dtype)
            mean_adv = (advantage * m).sum(dim=-1, keepdim=True) / m.sum(dim=-1, keepdim=True).clamp(min=1.0)

        return value + (advantage - mean_adv)

    def policy_logits(self, x, history=None):
        """Action logits for behaviour-cloning pretraining (mask applied by the caller)."""
        context, candidates = self._encode(x, history)
        return self._score(self.policy_head, context, candidates)


class HistoryTracker:
    """Rolling window of the last `length` decision observations for one player.

    get() returns [length, OBS] oldest first, zero-padded at the start of a battle.
    Call push(obs) after acting on `obs`, and reset() at the start of every battle."""

    def __init__(self, length: int):
        self.length = length
        self.frames = deque(maxlen=max(length, 1))

    def reset(self):
        self.frames.clear()

    def push(self, obs: np.ndarray):
        if self.length:
            self.frames.append(np.asarray(obs, dtype=np.float32).copy())

    def get(self) -> np.ndarray:
        out = np.zeros((self.length, OBS_SIZE), dtype=np.float32)
        frames = list(self.frames)[-self.length:] if self.length else []
        if frames:
            out[self.length - len(frames):] = np.stack(frames)
        return out


class ReplayBuffer:
    """Fixed-size ring buffer on preallocated numpy arrays (allocated on first push).

    With history_len > 0 (gru encoder) each row also keeps the previous turns for its
    state and next state, stored as float16 to bound memory."""

    BASE_FIELDS = ("obs", "mask", "action", "reward", "next_obs", "next_mask", "done", "steps")

    def __init__(self, capacity: int, history_len: int = 0):
        self.capacity = capacity
        self.history_len = history_len
        self.fields = self.BASE_FIELDS + (("hist", "next_hist") if history_len else ())
        self.size = 0
        self.ptr = 0
        self._allocated = False

    def _allocate(self):
        c = self.capacity
        self.obs = np.zeros((c, OBS_SIZE), dtype=np.float32)
        self.mask = np.zeros((c, N_ACTIONS), dtype=bool)
        self.action = np.zeros(c, dtype=np.int64)
        self.reward = np.zeros(c, dtype=np.float32)
        self.next_obs = np.zeros((c, OBS_SIZE), dtype=np.float32)
        self.next_mask = np.zeros((c, N_ACTIONS), dtype=bool)
        self.done = np.zeros(c, dtype=np.float32)
        self.steps = np.ones(c, dtype=np.float32)
        if self.history_len:
            self.hist = np.zeros((c, self.history_len, OBS_SIZE), dtype=np.float16)
            self.next_hist = np.zeros((c, self.history_len, OBS_SIZE), dtype=np.float16)
        self._allocated = True

    def push(self, obs, mask, action, reward, next_obs, next_mask, done, steps=1,
             hist=None, next_hist=None):
        if not self._allocated:
            self._allocate()

        i = self.ptr
        self.obs[i] = obs
        self.mask[i] = mask
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.next_mask[i] = next_mask
        self.done[i] = float(done)
        self.steps[i] = steps
        if self.history_len:
            self.hist[i] = hist
            self.next_hist[i] = next_hist

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return tuple(getattr(self, f)[idx] for f in self.fields)

    def __len__(self):
        return self.size

    def save(self, path: str):
        if not self._allocated or self.size == 0:
            return
        tmp = path + ".tmp.npz"
        np.savez(tmp, ptr=self.ptr, **{f: getattr(self, f)[: self.size] for f in self.fields})
        os.replace(tmp, path)

    def load(self, path: str) -> int:
        """Loads a saved buffer (keeping the most recent `capacity` rows). Returns rows loaded."""
        data = np.load(path)
        if data["obs"].shape[1] != OBS_SIZE:
            raise IncompatibleCheckpoint(
                f"replay buffer obs size {data['obs'].shape[1]} != current OBS_SIZE {OBS_SIZE}"
            )
        saved_history = data["hist"].shape[1] if "hist" in data.files else 0
        if saved_history != self.history_len:
            raise IncompatibleCheckpoint(
                f"replay buffer history length {saved_history} != current {self.history_len}"
            )

        n = data["obs"].shape[0]
        ptr = int(data["ptr"])
        # restore chronological order (oldest first) so truncation keeps the newest rows
        # (a full ring has ptr < n; a partial one has ptr == n, which reduces to arange(n))
        order = np.concatenate([np.arange(ptr, n), np.arange(0, ptr)])
        order = order[-self.capacity:]

        if not self._allocated:
            self._allocate()
        k = len(order)
        for f in self.fields:
            getattr(self, f)[:k] = data[f][order]
        self.size = k
        self.ptr = k % self.capacity
        return k


class NStepAccumulator:
    """Turns single-step experience into n-step transitions for the replay buffer.

    Each emitted transition carries the discounted n-step reward, the state `steps`
    decisions later, and how many steps it spans (so the target uses gamma**steps).
    """

    def __init__(self, n: int, gamma: float, buffer: ReplayBuffer):
        self.n = n
        self.gamma = gamma
        self.buffer = buffer
        self.window = deque()
        self.last_next = None

    def add(self, obs, mask, action, reward, next_obs, next_mask, done, hist=None, next_hist=None):
        self.window.append((obs, mask, action, reward, hist))
        self.last_next = (next_obs, next_mask, next_hist)

        if done:
            while self.window:
                self._emit(done=True)
        elif len(self.window) >= self.n:
            self._emit(done=False)

    def flush(self):
        """Episode cut short without a terminal (e.g. step limit): emit what's left, bootstrapped."""
        while self.window:
            self._emit(done=False)
        self.last_next = None

    def _emit(self, done: bool):
        ret = 0.0
        for k, item in enumerate(self.window):
            ret += (self.gamma ** k) * item[3]

        obs, mask, action, _, hist = self.window[0]
        next_obs, next_mask, next_hist = self.last_next
        self.buffer.push(
            obs, mask, action, ret, next_obs, next_mask, done,
            steps=len(self.window), hist=hist, next_hist=next_hist,
        )
        self.window.popleft()


# main DQN agent class
class DQNAgent:

    def __init__(self, config: DQNConfig = None, buffer_size: int = None):
        self.config = config or DQNConfig()
        self.device = DEVICE
        self.q_net = QNetwork(self.config).to(self.device)
        self.target_net = QNetwork(self.config).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.config.lr)

        # inference-only copies (opponents, eval) pass buffer_size=1
        self.history_len = self.config.history_len
        self.replay_buffer = ReplayBuffer(buffer_size or self.config.buffer_size, self.history_len)
        self.n_step = NStepAccumulator(self.config.n_step, self.config.gamma, self.replay_buffer)

        self.gamma = self.config.gamma
        self.batch_size = self.config.batch_size
        self.tau = self.config.tau
        self.train_steps = 0

        print(f"DQN using {self.device}")

    # selects legal actions and applies epsilon-greedy exploration
    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        epsilon: float,
        history: np.ndarray = None,
    ) -> int:

        valid_actions = np.where(action_mask)[0]

        if len(valid_actions) == 0:
            raise RuntimeError("No valid actions available.")

        # determines move based on epsilon-greedy strategy
        if random.random() < epsilon:
            return int(np.random.choice(valid_actions))

        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=self.device)

        history_tensor = None
        if history is not None and self.history_len:
            history_tensor = torch.as_tensor(history, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_net(obs_tensor, mask_tensor.unsqueeze(0), history_tensor).squeeze(0)

        # assigns super negative Q-values to illegal actions to ensure they are not selected
        q_values = q_values.masked_fill(~mask_tensor, float("-1e9"))

        return int(torch.argmax(q_values).item())

    # records one decision step; n-step transitions reach the replay buffer
    def store(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
        hist: np.ndarray = None,
        next_hist: np.ndarray = None,
    ):
        self.n_step.add(obs, mask, action, reward, next_obs, next_mask, done, hist, next_hist)

    def end_episode(self):
        """Call at the end of every episode so no partial n-step window leaks into the next."""
        self.n_step.flush()

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size)
        obs, masks, actions, rewards, next_obs, next_masks, dones, steps = batch[:8]

        obs_t = torch.as_tensor(obs, device=self.device)
        masks_t = torch.as_tensor(masks, device=self.device)
        actions_t = torch.as_tensor(actions, device=self.device)
        rewards_t = torch.as_tensor(rewards, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, device=self.device)
        next_masks_t = torch.as_tensor(next_masks, device=self.device)
        dones_t = torch.as_tensor(dones, device=self.device)
        steps_t = torch.as_tensor(steps, device=self.device)

        hist_t = next_hist_t = None
        if self.history_len:
            hist_t = torch.as_tensor(batch[8], dtype=torch.float32, device=self.device)
            next_hist_t = torch.as_tensor(batch[9], dtype=torch.float32, device=self.device)

        # Q-values for the actions actually taken (dueling mean over legal actions)
        q_values = self.q_net(obs_t, masks_t, hist_t)
        current_q = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: pick the best next action with q_net, evaluate it with target_net
            next_q_online = self.q_net(next_obs_t, next_masks_t, next_hist_t)
            next_q_online = next_q_online.masked_fill(~next_masks_t, float("-1e9"))
            best_actions = next_q_online.argmax(1)

            next_q_target = self.target_net(next_obs_t, next_masks_t, next_hist_t)
            max_next_q = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)

            # n-step target: the bootstrap is discounted by gamma ** (steps spanned)
            target_q = rewards_t + (self.gamma ** steps_t) * max_next_q * (1 - dones_t)

        loss = F.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.grad_clip)
        self.optimizer.step()

        self.train_steps += 1
        self._soft_update_target()

        return loss.item()

    def _soft_update_target(self):
        with torch.no_grad():
            for target_p, p in zip(self.target_net.parameters(), self.q_net.parameters()):
                target_p.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

    # ---- checkpointing ----------------------------------------------------

    def _meta(self) -> dict:
        return {
            "arch_version": ARCH_VERSION,
            "obs_size": OBS_SIZE,
            "n_actions": N_ACTIONS,
            **encoder_meta(self.config),
            "dqn_config": asdict(self.config),
        }

    @staticmethod
    def _check_meta(meta, path, config: DQNConfig = None):
        config = config or DQNConfig()
        expected = {"arch_version": ARCH_VERSION, "obs_size": OBS_SIZE, **encoder_meta(config)}
        # checkpoints from before the encoder option are MLP checkpoints
        found = {**ENCODER_DEFAULTS, **(meta or {})}
        if not meta or any(found.get(k) != v for k, v in expected.items()):
            raise IncompatibleCheckpoint(
                f"{path} was made by a different architecture/observation layout/encoder "
                f"(expected {expected}, found { {k: found.get(k) for k in expected} }). "
                "Retrain or re-run pretrain.py with the matching --encoder."
            )

    # saves model checkpoint
    def save(self, path: str, episode: int = 0):
        torch.save(
            {
                "meta": self._meta(),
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
        checkpoint = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
        self._check_meta(checkpoint.get("meta"), path, self.config)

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

    # saves network weights (with metadata so a mismatch fails loudly)
    def save_q_net(self, path: str):
        torch.save({"meta": self._meta(), "state_dict": self.q_net.state_dict()}, path)

    # loads network weights
    def load_q_net(self, path: str):
        payload = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise IncompatibleCheckpoint(f"{path} is a legacy weights file; re-run pretrain.py.")
        self._check_meta(payload.get("meta"), path, self.config)

        self.q_net.load_state_dict(payload["state_dict"])
        self.q_net.to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

    def copy_weights_from(self, other: "DQNAgent"):
        self.q_net.load_state_dict(other.q_net.state_dict())

    def save_replay(self, path: str):
        self.replay_buffer.save(path)

    def load_replay(self, path: str) -> int:
        return self.replay_buffer.load(path)
