import csv
import os
import random
import time
import types

import numpy as np
import torch

from dqn import DQNAgent
from env import PokemonDQNEnv
from evaluate import evaluate_agent, log_results

EPISODES = 10000
MAX_STEPS = 200

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.9995

SAVE_DIR = "models"
SAVE_PATH = os.path.join(SAVE_DIR, "dqn_checkpoint.pt")
HISTORY_DIR = os.path.join(SAVE_DIR, "history")

PRETRAINED_PATH = os.path.join(SAVE_DIR, "pretrained_q_net.pt")

EVAL_EVERY = 500
EVAL_BATTLES = 20
RESULTS_CSV = "evaluation_results.csv"

OPPONENT_UPDATE_EVERY = 200
CHECKPOINT_EVERY = 50

# continue from models/dqn_checkpoint.pt if it exists (set False to start fresh)
RESUME = True

METRICS_CSV = "training_metrics.csv"
METRICS_FIELDS = [
    "episode", "epsilon", "avg_reward", "avg_loss",
    "steps", "battle_turns", "duration_seconds",
]


def log_metrics(csv_path: str, row: dict) -> None:
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def patch_reset_battles(env: PokemonDQNEnv) -> None:
    """poke_env 0.15 bug workaround: replace reset_battles() with a direct clear."""
    def _reset(player):
        player._battles = {}

    for player in (env.agent1, env.agent2):
        player.reset_battles = types.MethodType(_reset, player)


# returns current epsilon value
def get_epsilon(episode: int) -> float:
    return max(EPSILON_END, EPSILON_START * (EPSILON_DECAY ** episode))


# chooses an action using epsilon-greedy strategy
def choose_action(agent: DQNAgent, agent_obs: dict, epsilon: float) -> int:
    obs = agent_obs["observation"]
    mask = agent_obs["action_mask"]
    return agent.select_action(obs, mask, epsilon)


def latest_history_checkpoint(history_dir: str):
    if not os.path.isdir(history_dir):
        return None
    checkpoints = sorted(
        (f for f in os.listdir(history_dir) if f.startswith("cp_") and f.endswith(".pt")),
        key=lambda f: int(f[len("cp_"):-len(".pt")]),
    )
    return os.path.join(history_dir, checkpoints[-1]) if checkpoints else None


def last_logged_episode(csv_path: str) -> int:
    if not os.path.exists(csv_path):
        return 0
    last = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                last = int(row["episode"])
            except (KeyError, ValueError):
                pass
    return last


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(HISTORY_DIR, exist_ok=True)

    random.seed(101705)
    np.random.seed(101705)
    torch.manual_seed(101705)

    env = PokemonDQNEnv()
    agent = DQNAgent()

    start_episode = 0
    if RESUME and os.path.exists(SAVE_PATH):
        checkpoint = agent.load(SAVE_PATH)
        if "episode" in checkpoint:
            start_episode = int(checkpoint["episode"])
        else:
            # older checkpoint without an episode counter: infer from the metrics log
            start_episode = last_logged_episode(METRICS_CSV) // CHECKPOINT_EVERY * CHECKPOINT_EVERY
        print(f"Resumed from {SAVE_PATH} at episode {start_episode} (replay buffer starts empty)")
    elif os.path.exists(PRETRAINED_PATH):
        agent.load_q_net(PRETRAINED_PATH)
        print(f"Loaded pretrained weights from {PRETRAINED_PATH}")

    # frozen self-play opponent: only refreshed periodically so the learner
    # isn't training against its own live, constantly-shifting weights
    opponent_agent = DQNAgent()
    opponent_agent.q_net.load_state_dict(agent.q_net.state_dict())

    # patch both players so reset() never crashes on a still-settling battle
    patch_reset_battles(env)

    for episode in range(start_episode, EPISODES):
        episode_start = time.time()
        obs, info = env.reset()

        # finds current epsilon value for episode
        epsilon = get_epsilon(episode)

        # tracks total rewards during episode
        episode_rewards = {agent_id: 0.0 for agent_id in obs.keys()}

        # records episode losses
        episode_losses = []
        steps_taken = 0

        for step in range(MAX_STEPS):

            if (
                getattr(env, "battle1", None) is not None
                and env.battle1.finished
            ):
                break

            if (
                getattr(env, "battle2", None) is not None
                and env.battle2.finished
            ):
                break

            actions = {}
            prev_obs = {}

            # agent ids in the order poke_env expects them
            agent_ids = env.agents
            to_move = [env.agent1_to_move, env.agent2_to_move]

            for i, (agent_id, agent_obs, moving) in enumerate(zip(agent_ids, obs.values(), to_move)):
                mask = agent_obs["action_mask"]

                if not moving:
                    actions[agent_id] = 0
                    continue

                if mask.any():
                    # agent1 (i == 0) is the learner; agent2 acts using a frozen
                    # snapshot so it isn't training against itself live
                    acting_agent = agent if i == 0 else opponent_agent
                    actions[agent_id] = choose_action(acting_agent, agent_obs, epsilon)

                    if i == 0:
                        # only the learner's transitions go into the replay buffer
                        prev_obs[agent_id] = {
                            "observation": agent_obs["observation"].copy(),
                            "action_mask": agent_obs["action_mask"].copy(),
                            "action": actions[agent_id],
                        }
                else:
                    actions[agent_id] = 0

            if (
                getattr(env, "battle1", None) is not None
                and env.battle1.finished
            ):
                break

            if (
                getattr(env, "battle2", None) is not None
                and env.battle2.finished
            ):
                break

            # apply selected actions and observe next state and rewards
            next_obs, rewards, terminations, truncations, infos = env.step(actions)
            steps_taken += 1

            for agent_id, action_data in prev_obs.items():
                if agent_id not in next_obs:
                    continue

                # determine if episode ended for this agent
                done = bool(
                    terminations.get(agent_id, False)
                    or truncations.get(agent_id, False)
                    or (
                        getattr(env, "battle1", None) is not None
                        and env.battle1.finished
                    )
                    or (
                        getattr(env, "battle2", None) is not None
                        and env.battle2.finished
                    )
                )

                agent.store(
                    obs=action_data["observation"],
                    action=action_data["action"],
                    reward=float(rewards.get(agent_id, 0.0)),
                    next_obs=next_obs[agent_id]["observation"],
                    next_mask=next_obs[agent_id]["action_mask"],
                    done=done,
                )

                episode_rewards[agent_id] = (
                    episode_rewards.get(agent_id, 0.0)
                    + float(rewards.get(agent_id, 0.0))
                )

            # performs a training step and records loss
            loss = agent.train_step()
            if loss is not None:
                if np.isnan(loss) or np.isinf(loss):
                    raise RuntimeError(f"Invalid loss detected in train.py: {loss}")

                episode_losses.append(loss)

            # next state
            obs = next_obs

            # stop the episode if all agents are done
            if (
                all(terminations.values())
                or all(truncations.values())
                or (
                    getattr(env, "battle1", None) is not None
                    and env.battle1.finished
                )
                or (
                    getattr(env, "battle2", None) is not None
                    and env.battle2.finished
                )
            ):
                break

        # average reward and loss for episode
        avg_reward = np.mean(list(episode_rewards.values()))
        avg_loss = np.mean(episode_losses) if episode_losses else 0.0
        duration_seconds = time.time() - episode_start

        battle = getattr(env, "battle1", None) or getattr(env, "battle2", None)
        battle_turns = getattr(battle, "turn", None)

        print(
            f"Episode {episode + 1:04d} | "
            f"epsilon={epsilon:.3f} | "
            f"avg_reward={avg_reward:.3f} | "
            f"avg_loss={avg_loss} | "
            f"steps={steps_taken} | "
            f"duration={duration_seconds:.1f}s"
        )

        log_metrics(METRICS_CSV, {
            "episode": episode + 1,
            "epsilon": epsilon,
            "avg_reward": avg_reward,
            "avg_loss": avg_loss,
            "steps": steps_taken,
            "battle_turns": battle_turns,
            "duration_seconds": duration_seconds,
        })

        # save model checkpoint periodically
        if (episode + 1) % CHECKPOINT_EVERY == 0:
            agent.save(SAVE_PATH, episode + 1)
            print(f"Saved checkpoint to {SAVE_PATH}")

        # refresh the frozen self-play opponent snapshot periodically
        if (episode + 1) % OPPONENT_UPDATE_EVERY == 0:
            opponent_agent.q_net.load_state_dict(agent.q_net.state_dict())
            print(f"Refreshed opponent snapshot at episode {episode + 1}")

        # evaluate against a previous checkpoint, heuristic baselines, and
        # random, then log win rates to RESULTS_CSV
        if (episode + 1) % EVAL_EVERY == 0:
            previous_checkpoint = latest_history_checkpoint(HISTORY_DIR)
            agent.save(os.path.join(HISTORY_DIR, f"cp_{episode + 1}.pt"), episode + 1)

            print(f"Evaluating at episode {episode + 1}...")
            results = evaluate_agent(agent, previous_checkpoint=previous_checkpoint, n_battles=EVAL_BATTLES)
            log_results(RESULTS_CSV, episode + 1, results)
            print(f"Eval results: {results}")

    # save final model after training finishes
    agent.save(SAVE_PATH, EPISODES)
    env.close()
    print(f"Training complete. Final model saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()