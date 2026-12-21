import numpy as np
from gymnasium import spaces

from poke_env.battle import AbstractBattle
from poke_env.environment import SinglesEnv
from poke_env.player import DefaultBattleOrder, SingleBattleOrder
from poke_env.ps_client.server_configuration import ServerConfiguration

from action_mask import get_action_mask
from config import BATTLE_FORMAT, N_ACTIONS, OBS_SIZE, SERVER_URL
from features import battle_to_features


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
    def _is_valid_order(order: SingleBattleOrder, battle: AbstractBattle) -> bool:
        """Checks whether a generated order is actually legal according to poke-env."""
        try:
            order_message = order.message
            valid_order_messages = {valid_order.message for valid_order in battle.valid_orders}
            return order_message in valid_order_messages
        except Exception:
            return False

    @staticmethod
    def action_to_order(
        action: int,
        battle: AbstractBattle,
        fake: bool = False,
        strict: bool = True,
    ) -> SingleBattleOrder:

        if battle.finished or battle.wait:
            return DefaultBattleOrder()

        if 0 <= action <= 3:
            move_idx = action
            if move_idx < len(battle.available_moves):
                order = SingleBattleOrder(
                    battle.available_moves[move_idx],
                    terastallize=False,
                )

                if PokemonDQNEnv._is_valid_order(order, battle):
                    return order

        if 4 <= action <= 7:
            move_idx = action - 4
            if battle.can_tera and move_idx < len(battle.available_moves):
                order = SingleBattleOrder(
                    battle.available_moves[move_idx],
                    terastallize=True,
                )

                if PokemonDQNEnv._is_valid_order(order, battle):
                    return order

        if 8 <= action <= 12:
            switch_idx = action - 8
            if switch_idx < len(battle.available_switches):
                order = SingleBattleOrder(
                    battle.available_switches[switch_idx]
                )

                if PokemonDQNEnv._is_valid_order(order, battle):
                    return order

        # mask was built before the battle state changed; fall back safely
        return DefaultBattleOrder()