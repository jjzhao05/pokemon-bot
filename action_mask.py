import numpy as np

from poke_env.player import SingleBattleOrder

from config import N_ACTIONS


def order_message(order) -> str:
    return order.message


def get_action_mask(battle) -> np.ndarray:

    mask = np.zeros(N_ACTIONS, dtype=bool)

    if battle.finished or battle.wait:
        return mask

    valid_order_messages = {order_message(order) for order in battle.valid_orders}

    # 0-3: normal moves
    for i, move in enumerate(battle.available_moves[:4]):
        candidate = SingleBattleOrder(move, terastallize=False)
        if order_message(candidate) in valid_order_messages:
            mask[i] = True

    # 4-7: Tera moves
    for i, move in enumerate(battle.available_moves[:4]):
        candidate = SingleBattleOrder(move, terastallize=True)
        if order_message(candidate) in valid_order_messages:
            mask[4 + i] = True

    # 8-12: switches
    for i, switch in enumerate(battle.available_switches[:5]):
        candidate = SingleBattleOrder(switch)
        if order_message(candidate) in valid_order_messages:
            mask[8 + i] = True

    if not mask.any() and not battle.finished and not battle.wait:
        print("\n=== EMPTY ACTION MASK ===")
        print("turn:", getattr(battle, "turn", None))
        print("finished:", battle.finished)
        print("wait:", battle.wait)
        print("force_switch:", getattr(battle, "force_switch", None))
        print("available_moves:", [str(m) for m in battle.available_moves])
        print("available_switches:", [str(s) for s in battle.available_switches])
        print("valid_orders:", [order_message(o) for o in battle.valid_orders])

    return mask


def get_valid_actions(battle) -> np.ndarray:
    """Returns the integer action IDs that are currently legal."""
    mask = get_action_mask(battle)
    return np.where(mask)[0]