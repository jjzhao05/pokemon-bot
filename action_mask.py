import logging

import numpy as np

from poke_env.player import SingleBattleOrder

from config import N_ACTIONS, N_MOVES, N_SWITCHES

logger = logging.getLogger(__name__)

TERA_OFFSET = N_MOVES
SWITCH_OFFSET = N_MOVES * 2


def build_action_orders(battle) -> dict:
    """Maps every currently legal action id to its SingleBattleOrder.

    This is the single source of truth for action legality: the action mask
    and the action -> order conversion are both derived from it.
    Ids: 0-3 moves, 4-7 Tera moves, 8-12 switches.
    """
    if battle.finished or battle.wait:
        return {}

    valid_messages = {order.message for order in battle.valid_orders}
    orders = {}

    def consider(action_id, order):
        if order.message in valid_messages:
            orders[action_id] = order

    for i, move in enumerate(battle.available_moves[:N_MOVES]):
        consider(i, SingleBattleOrder(move, terastallize=False))
        consider(TERA_OFFSET + i, SingleBattleOrder(move, terastallize=True))

    for i, switch in enumerate(battle.available_switches[:N_SWITCHES]):
        consider(SWITCH_OFFSET + i, SingleBattleOrder(switch))

    return orders


def get_action_mask(battle) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    orders = build_action_orders(battle)

    for action_id in orders:
        mask[action_id] = True

    if not mask.any() and not battle.finished and not battle.wait:
        logger.warning(
            "Empty action mask: turn=%s force_switch=%s moves=%s switches=%s valid_orders=%s",
            getattr(battle, "turn", None),
            getattr(battle, "force_switch", None),
            [str(m) for m in battle.available_moves],
            [str(s) for s in battle.available_switches],
            [o.message for o in battle.valid_orders],
        )

    return mask


def get_valid_actions(battle) -> np.ndarray:
    """Returns the integer action IDs that are currently legal."""
    return np.where(get_action_mask(battle))[0]
