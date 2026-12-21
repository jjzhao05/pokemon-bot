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


@dataclass
class TrainConfig:
    episodes: int = 10000
    max_steps: int = 200

    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.9995
    # exploration for the frozen self-play opponent (independent of the learner's)
    opponent_epsilon: float = 0.05

    save_dir: str = "models"
    eval_every: int = 500
    eval_battles: int = 20
    results_csv: str = "evaluation_results.csv"
    metrics_csv: str = "training_metrics.csv"

    checkpoint_every: int = 50
    # the replay buffer is large; it is persisted less often than the model
    replay_save_every: int = 500

    # self-play opponent pool
    opponent_update_every: int = 200  # add a snapshot of the learner to the pool
    opponent_pool_size: int = 10
    opponent_latest_prob: float = 0.5  # chance of facing the newest snapshot

    # continue from models/dqn_checkpoint.pt if it exists (set False to start fresh)
    resume: bool = True
