from dataclasses import dataclass

N_MOVES = 4
N_TERA_MOVES = 4
N_SWITCHES = 5
N_OPPONENT_SLOTS = 6  # standard singles team size (gen9randombattle)

N_ACTIONS = N_MOVES + N_TERA_MOVES + N_SWITCHES

# OBS_SIZE and the observation layout live in features.py (OBS_SIZE, OBS_LAYOUT).

USE_CUDA = True  # falls back to CPU if CUDA is unavailable

BATTLE_FORMAT = "gen9randombattle"

SERVER_URL = "ws://localhost:8000/showdown/websocket"

SEED = 101705


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 3e-5
    batch_size: int = 64
    buffer_size: int = 100_000
    n_step: int = 3  # multi-step return length
    tau: float = 0.005  # Polyak soft target update rate (per train step)
    grad_clip: float = 10.0

    # network body: "mlp" (pooled per-slot encoders), "attention" (entity transformer)
    # or "gru" (MLP body + GRU over a short window of recent turns)
    encoder: str = "mlp"
    gru_history: int = 4  # window length in turns, current one included
    attn_dim: int = 64
    attn_layers: int = 2
    attn_heads: int = 4

    @property
    def history_len(self) -> int:
        """Previous observations fed alongside the current one (0 = stateless encoder)."""
        return self.gru_history - 1 if self.encoder == "gru" else 0


@dataclass
class TrainConfig:
    # long run: max_hours is the real stop condition, episodes is just a high cap
    episodes: int = 1_000_000
    max_hours: float = 16.0  # None = run until `episodes`
    max_steps: int = 200

    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    # reaches epsilon_end around episode 60k, so a 16 h run (~200k+ episodes) spends
    # most of its time exploiting instead of hitting the floor after ~4k episodes
    epsilon_decay: float = 0.99995
    # exploration for the frozen self-play opponent (independent of the learner's)
    opponent_epsilon: float = 0.05

    save_dir: str = "models"
    eval_every: int = 2000
    eval_battles: int = 20
    results_csv: str = "evaluation_results.csv"
    metrics_csv: str = "training_metrics.csv"

    checkpoint_every: int = 50
    # the replay buffer is large; it is persisted less often than the model
    replay_save_every: int = 5000

    # self-play opponent pool
    opponent_update_every: int = 1000  # add a snapshot of the learner to the pool
    opponent_pool_size: int = 10
    opponent_latest_prob: float = 0.5  # chance of facing the newest snapshot

    # continue from models/dqn_checkpoint.pt if it exists (set False to start fresh)
    resume: bool = True

    pretrained_path: str = "models/pretrained_q_net.pt"


ENCODERS = ("mlp", "attention", "gru")


def apply_encoder_paths(train_cfg: "TrainConfig", dqn_cfg: "DQNConfig") -> None:
    """Gives each non-default encoder its own output files so runs can be compared
    side by side. The default ("mlp") keeps the original paths."""
    if dqn_cfg.encoder not in ENCODERS:
        raise ValueError(f"encoder must be one of {ENCODERS}, got {dqn_cfg.encoder!r}")
    if dqn_cfg.encoder == "mlp":
        return

    tag = dqn_cfg.encoder
    train_cfg.save_dir = f"{train_cfg.save_dir}/{tag}"
    train_cfg.metrics_csv = f"training_metrics_{tag}.csv"
    train_cfg.results_csv = f"evaluation_results_{tag}.csv"
    train_cfg.pretrained_path = f"models/pretrained_q_net_{tag}.pt"
