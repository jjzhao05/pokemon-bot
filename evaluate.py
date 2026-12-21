import asyncio
import csv
import os

from poke_env.concurrency import POKE_LOOP
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.ps_client.server_configuration import ServerConfiguration

from action_mask import get_action_mask
from config import BATTLE_FORMAT, SERVER_URL
from dqn import DQNAgent, HistoryTracker, IncompatibleCheckpoint
from env import PokemonDQNEnv
from features import battle_to_features

N_EVAL_BATTLES = 20


def run_coro(coro):
    return asyncio.run_coroutine_threadsafe(coro, POKE_LOOP).result()


def _server_configuration():
    return ServerConfiguration(SERVER_URL, "http://localhost:8000/action.php?")


class DQNPlayer(Player):
    """Wraps a DQNAgent as a standalone poke-env Player, playing greedily."""

    def __init__(self, agent: DQNAgent, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent = agent
        self._histories = {}  # battle_tag -> HistoryTracker (gru encoder only)

    def choose_move(self, battle):
        if battle.finished or battle.wait:
            return self.choose_default_move()

        mask = get_action_mask(battle)
        if not mask.any():
            return self.choose_default_move()

        obs = battle_to_features(battle)
        tracker = self._histories.setdefault(battle.battle_tag, HistoryTracker(self.agent.history_len))
        action = self.agent.select_action(obs, mask, epsilon=0.0, history=tracker.get())
        tracker.push(obs)
        return PokemonDQNEnv.action_to_order(action, battle)


async def _play_matchup(agent_player: Player, opponent: Player, n_battles: int) -> float:
    await agent_player.battle_against(opponent, n_battles=n_battles)
    win_rate = agent_player.win_rate
    await agent_player.ps_client.stop_listening()
    await opponent.ps_client.stop_listening()
    return win_rate


async def _evaluate_async(agent: DQNAgent, previous_checkpoint, n_battles: int) -> dict:
    server_configuration = _server_configuration()

    def make_player(cls, **kwargs):
        return cls(
            battle_format=BATTLE_FORMAT,
            server_configuration=server_configuration,
            log_level=40,
            **kwargs,
        )

    opponents = {
        "random": lambda: make_player(RandomPlayer),
        "max_base_power": lambda: make_player(MaxBasePowerPlayer),
        "heuristic": lambda: make_player(SimpleHeuristicsPlayer),
    }

    if previous_checkpoint and os.path.exists(previous_checkpoint):
        previous_agent = DQNAgent(agent.config, buffer_size=1)
        try:
            previous_agent.load(previous_checkpoint)
        except IncompatibleCheckpoint as e:
            print(f"Skipping previous_model eval: {e}")
        else:
            opponents["previous_model"] = lambda: make_player(DQNPlayer, agent=previous_agent)

    results = {}
    for name, make_opponent in opponents.items():
        agent_player = make_player(DQNPlayer, agent=agent)
        opponent = make_opponent()
        results[name] = await _play_matchup(agent_player, opponent, n_battles)

    return results


def evaluate_agent(agent: DQNAgent, previous_checkpoint: str = None, n_battles: int = N_EVAL_BATTLES) -> dict:
    """Greedy evaluation vs random, two heuristic baselines, and (if given) a
    previous checkpoint. Blocks until all matches finish."""
    return run_coro(_evaluate_async(agent, previous_checkpoint, n_battles))


def log_results(csv_path: str, episode: int, results: dict) -> None:
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["episode", "opponent", "win_rate"])
        for opponent, win_rate in results.items():
            writer.writerow([episode, opponent, win_rate])
