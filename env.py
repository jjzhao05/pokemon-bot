import types

import numpy as np
from gymnasium import spaces

from poke_env.battle import AbstractBattle
from poke_env.environment import SinglesEnv
from poke_env.player import DefaultBattleOrder, SingleBattleOrder
from poke_env.ps_client.server_configuration import ServerConfiguration

from action_mask import build_action_orders, get_action_mask
from config import BATTLE_FORMAT, N_ACTIONS, SERVER_URL
from features import OBS_SIZE, battle_to_features


class PokemonDQNEnv(SinglesEnv):
    """Gen 9 Random Battle DQN env. Actions: 0-3 moves, 4-7 Tera moves, 8-12 switches."""

    def __init__(self):
        server_configuration = ServerConfiguration(
            SERVER_URL,
            "http://localhost:8000/action.php?",
        )

        super().__init__(
            battle_format=BATTLE_FORMAT,
            server_configuration=server_configuration,
            log_level=40,
            open_timeout=None,
        )

        self.action_space = spaces.Discrete(N_ACTIONS)

        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(OBS_SIZE,),
            dtype=np.float32,
        )

        self._patch_reset_battles()

    def _patch_reset_battles(self) -> None:
        """poke_env 0.15 bug workaround: reset() must never crash on a still-settling
        battle, so replace each player's reset_battles() with a direct clear."""

        def _reset(player):
            player._battles = {}

        for player in (self.agent1, self.agent2):
            player.reset_battles = types.MethodType(_reset, player)

    def embed_battle(self, battle: AbstractBattle) -> np.ndarray:
        return battle_to_features(battle)

    def calc_reward(self, battle: AbstractBattle) -> float:
        return self.reward_computing_helper(
            battle,
            fainted_value=5.0,
            hp_value=1.0,
            victory_value=15.0,
        )

    def get_action_mask(self, battle: AbstractBattle) -> np.ndarray:
        return get_action_mask(battle)

    @staticmethod
    def action_to_order(
        action: int,
        battle: AbstractBattle,
        fake: bool = False,
        strict: bool = True,
    ) -> SingleBattleOrder:
        # derived from the same table as the mask; if the state changed after the
        # mask was built and the action is no longer legal, fall back safely
        order = build_action_orders(battle).get(int(action))
        return order if order is not None else DefaultBattleOrder()
