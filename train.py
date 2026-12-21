import argparse
import csv
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch

from config import ENCODERS, SEED, DQNConfig, TrainConfig, apply_encoder_paths
from dqn import DQNAgent, HistoryTracker, IncompatibleCheckpoint
from env import PokemonDQNEnv
from evaluate import evaluate_agent, log_results

METRICS_FIELDS = [
    "episode", "epsilon", "avg_reward", "avg_loss",
    "steps", "battle_turns", "duration_seconds",
]


class MetricsLogger:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path

    def log(self, row: dict) -> None:
        file_exists = os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def last_episode(self) -> int:
        if not os.path.exists(self.csv_path):
            return 0
        last = 0
        with open(self.csv_path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    last = int(row["episode"])
                except (KeyError, ValueError):
                    pass
        return last


class OpponentPool:
    """Frozen snapshots of the learner to play against.

    Sampling from several past snapshots (instead of one) keeps the learner from
    overfitting to, or cycling against, a single opponent policy."""

    def __init__(self, max_size: int, latest_prob: float):
        self.max_size = max_size
        self.latest_prob = latest_prob
        self.snapshots = []

    def add(self, state_dict: dict) -> None:
        self.snapshots.append({k: v.detach().cpu().clone() for k, v in state_dict.items()})
        self.snapshots = self.snapshots[-self.max_size:]

    def sample(self) -> dict:
        if len(self.snapshots) == 1 or random.random() < self.latest_prob:
            return self.snapshots[-1]
        return random.choice(self.snapshots)

    def __len__(self):
        return len(self.snapshots)


def history_checkpoints(history_dir: str):
    """Paths of cp_<episode>.pt files, oldest first."""
    if not os.path.isdir(history_dir):
        return []
    names = sorted(
        (f for f in os.listdir(history_dir) if f.startswith("cp_") and f.endswith(".pt")),
        key=lambda f: int(f[len("cp_"):-len(".pt")]),
    )
    return [os.path.join(history_dir, f) for f in names]


def battle_finished(env: PokemonDQNEnv) -> bool:
    return any(
        getattr(env, name, None) is not None and getattr(env, name).finished
        for name in ("battle1", "battle2")
    )


def choose_action(agent: DQNAgent, agent_obs: dict, epsilon: float, history=None) -> int:
    return agent.select_action(agent_obs["observation"], agent_obs["action_mask"], epsilon, history)


class Trainer:
    def __init__(self, cfg: TrainConfig, dqn_cfg: DQNConfig):
        self.cfg = cfg
        self.dqn_cfg = dqn_cfg

        self.save_path = os.path.join(cfg.save_dir, "dqn_checkpoint.pt")
        self.replay_path = os.path.join(cfg.save_dir, "replay_buffer.npz")
        self.history_dir = os.path.join(cfg.save_dir, "history")
        self.pretrained_path = cfg.pretrained_path

        os.makedirs(cfg.save_dir, exist_ok=True)
        os.makedirs(self.history_dir, exist_ok=True)

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        self.metrics = MetricsLogger(cfg.metrics_csv)
        self.env = PokemonDQNEnv()
        self.agent = DQNAgent(dqn_cfg)

        # inference-only: its weights are swapped from the pool each episode
        self.opponent_agent = DQNAgent(dqn_cfg, buffer_size=1)
        self.pool = OpponentPool(cfg.opponent_pool_size, cfg.opponent_latest_prob)

        self.start_episode = self._restore()
        self._seed_opponent_pool()

    # ---- setup ------------------------------------------------------------

    def _restore(self) -> int:
        cfg = self.cfg

        if cfg.resume and os.path.exists(self.save_path):
            try:
                checkpoint = self.agent.load(self.save_path)
            except IncompatibleCheckpoint as e:
                print(f"Not resuming: {e}")
            else:
                if "episode" in checkpoint:
                    episode = int(checkpoint["episode"])
                else:
                    episode = self.metrics.last_episode() // cfg.checkpoint_every * cfg.checkpoint_every

                note = "replay buffer starts empty"
                if os.path.exists(self.replay_path):
                    try:
                        n = self.agent.load_replay(self.replay_path)
                        note = f"restored {n} replay transitions"
                    except IncompatibleCheckpoint as e:
                        print(f"Ignoring saved replay buffer: {e}")
                print(f"Resumed from {self.save_path} at episode {episode} ({note})")
                return episode

        if os.path.exists(self.pretrained_path):
            try:
                self.agent.load_q_net(self.pretrained_path)
                print(f"Loaded pretrained weights from {self.pretrained_path}")
            except IncompatibleCheckpoint as e:
                print(f"Skipping pretrained weights: {e}")

        return 0

    def _seed_opponent_pool(self) -> None:
        """Fill the pool with recent history checkpoints, then the current weights."""
        for path in history_checkpoints(self.history_dir)[-(self.cfg.opponent_pool_size - 1):]:
            try:
                payload = torch.load(path, map_location="cpu", weights_only=False)
                DQNAgent._check_meta(payload.get("meta"), path, self.dqn_cfg)
                self.pool.add(payload["q_net"])
            except (IncompatibleCheckpoint, KeyError, OSError):
                continue
        self.pool.add(self.agent.q_net.state_dict())

    # ---- training ---------------------------------------------------------

    def epsilon(self, episode: int) -> float:
        cfg = self.cfg
        return max(cfg.epsilon_end, cfg.epsilon_start * (cfg.epsilon_decay ** episode))

    def run_episode(self, episode: int):
        """Plays one battle. Returns (episode_rewards, losses, steps_taken)."""
        cfg, env, agent = self.cfg, self.env, self.agent

        self.opponent_agent.q_net.load_state_dict(self.pool.sample())

        obs, _ = env.reset()
        epsilon = self.epsilon(episode)

        # recent-turn windows (only used by the gru encoder; empty otherwise)
        learner_hist = HistoryTracker(agent.history_len)
        opponent_hist = HistoryTracker(self.opponent_agent.history_len)

        episode_rewards = {agent_id: 0.0 for agent_id in obs.keys()}
        losses = []
        steps_taken = 0

        for _ in range(cfg.max_steps):
            if battle_finished(env):
                break

            actions = {}
            prev = {}
            to_move = [env.agent1_to_move, env.agent2_to_move]

            for i, (agent_id, agent_obs, moving) in enumerate(zip(env.agents, obs.values(), to_move)):
                if not moving or not agent_obs["action_mask"].any():
                    actions[agent_id] = 0
                    continue

                if i == 0:
                    # agent1 is the learner; only its transitions are stored
                    history = learner_hist.get()
                    actions[agent_id] = choose_action(agent, agent_obs, epsilon, history)
                    prev[agent_id] = {
                        "observation": agent_obs["observation"].copy(),
                        "action_mask": agent_obs["action_mask"].copy(),
                        "action": actions[agent_id],
                        "history": history,
                    }
                    learner_hist.push(agent_obs["observation"])
                else:
                    # agent2 plays a frozen pool snapshot with its own small epsilon
                    actions[agent_id] = choose_action(
                        self.opponent_agent, agent_obs, cfg.opponent_epsilon, opponent_hist.get()
                    )
                    opponent_hist.push(agent_obs["observation"])

            if battle_finished(env):
                break

            next_obs, rewards, terminations, truncations, _ = env.step(actions)
            steps_taken += 1
            finished = battle_finished(env)

            for agent_id, data in prev.items():
                if agent_id not in next_obs:
                    continue

                reward = float(rewards.get(agent_id, 0.0))
                done = bool(
                    terminations.get(agent_id, False)
                    or truncations.get(agent_id, False)
                    or finished
                )

                agent.store(
                    obs=data["observation"],
                    mask=data["action_mask"],
                    action=data["action"],
                    reward=reward,
                    next_obs=next_obs[agent_id]["observation"],
                    next_mask=next_obs[agent_id]["action_mask"],
                    done=done,
                    hist=data["history"],
                    next_hist=learner_hist.get(),
                )
                episode_rewards[agent_id] = episode_rewards.get(agent_id, 0.0) + reward

            loss = agent.train_step()
            if loss is not None:
                if np.isnan(loss) or np.isinf(loss):
                    raise RuntimeError(f"Invalid loss detected in train.py: {loss}")
                losses.append(loss)

            obs = next_obs

            if all(terminations.values()) or all(truncations.values()) or finished:
                break

        # don't let a partial n-step window leak into the next battle
        agent.end_episode()
        return episode_rewards, losses, steps_taken

    def _after_episode(self, episode: int) -> None:
        """Checkpointing, pool refresh and evaluation, keyed off the 1-based episode count."""
        cfg, done_count = self.cfg, episode + 1

        if done_count % cfg.checkpoint_every == 0:
            self.agent.save(self.save_path, done_count)
            print(f"Saved checkpoint to {self.save_path}")

        if done_count % cfg.replay_save_every == 0:
            self.agent.save_replay(self.replay_path)
            print(f"Saved replay buffer ({len(self.agent.replay_buffer)} transitions)")

        if done_count % cfg.opponent_update_every == 0:
            self.pool.add(self.agent.q_net.state_dict())
            print(f"Added opponent snapshot at episode {done_count} (pool size {len(self.pool)})")

        if done_count % cfg.eval_every == 0:
            previous = (history_checkpoints(self.history_dir) or [None])[-1]
            self.agent.save(os.path.join(self.history_dir, f"cp_{done_count}.pt"), done_count)

            print(f"Evaluating at episode {done_count}...")
            results = evaluate_agent(self.agent, previous_checkpoint=previous, n_battles=cfg.eval_battles)
            log_results(cfg.results_csv, done_count, results)
            print(f"Eval results: {results}")

    def train(self) -> None:
        cfg = self.cfg
        run_start = time.time()
        completed = self.start_episode  # episodes finished so far (1-based count)

        for episode in range(self.start_episode, cfg.episodes):
            if cfg.max_hours and time.time() - run_start >= cfg.max_hours * 3600:
                print(f"Reached the {cfg.max_hours} h time limit after {completed} episodes.")
                break

            started = time.time()
            rewards, losses, steps = self.run_episode(episode)

            avg_reward = np.mean(list(rewards.values()))
            avg_loss = np.mean(losses) if losses else 0.0
            duration = time.time() - started

            battle = getattr(self.env, "battle1", None) or getattr(self.env, "battle2", None)
            epsilon = self.epsilon(episode)

            print(
                f"Episode {episode + 1:04d} | "
                f"epsilon={epsilon:.3f} | "
                f"avg_reward={avg_reward:.3f} | "
                f"avg_loss={avg_loss} | "
                f"steps={steps} | "
                f"duration={duration:.1f}s"
            )

            self.metrics.log({
                "episode": episode + 1,
                "epsilon": epsilon,
                "avg_reward": avg_reward,
                "avg_loss": avg_loss,
                "steps": steps,
                "battle_turns": getattr(battle, "turn", None),
                "duration_seconds": duration,
            })

            self._after_episode(episode)
            completed = episode + 1

        self.agent.save(self.save_path, completed)
        self.agent.save_replay(self.replay_path)
        self.env.close()
        print(f"Training complete. Final model saved to {self.save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train the Pokemon DQN agent.")
    parser.add_argument(
        "--encoder", choices=ENCODERS, default=DQNConfig.encoder,
        help="network body; non-default encoders write to their own models/ subfolder and CSVs",
    )
    parser.add_argument(
        "--hours", type=float, default=None,
        help="stop after this many hours (default: TrainConfig.max_hours)",
    )
    args = parser.parse_args()

    cfg, dqn_cfg = TrainConfig(), DQNConfig(encoder=args.encoder)
    if args.hours is not None:
        cfg.max_hours = args.hours
    apply_encoder_paths(cfg, dqn_cfg)
    print(f"Config: {asdict(cfg)}\n        {asdict(dqn_cfg)}")
    Trainer(cfg, dqn_cfg).train()


if __name__ == "__main__":
    main()
