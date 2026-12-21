import numpy as np

from config import N_MOVES, N_OPPONENT_SLOTS, N_SWITCHES

TYPE_NAMES = [
    "BUG", "DARK", "DRAGON", "ELECTRIC", "FAIRY", "FIGHTING", "FIRE", "FLYING",
    "GHOST", "GRASS", "GROUND", "ICE", "NORMAL", "POISON", "PSYCHIC", "ROCK",
    "STEEL", "WATER",
]
TYPE_INDEX = {name: i for i, name in enumerate(TYPE_NAMES)}
N_TYPES = len(TYPE_NAMES)

BASE_STAT_SCALE = 255.0

# real computed stats (only known for our own team) run higher than base stats
REAL_STAT_SCALE = 500.0

CHOICE_ITEMS = {"choiceband", "choicespecs", "choicescarf"}


def hp_fraction(pokemon) -> float:
    if pokemon is None:
        return 0.0

    hp = getattr(pokemon, "current_hp_fraction", None)
    return 0.0 if hp is None else float(hp)


def count_fainted(team) -> int:
    return sum(mon.fainted for mon in team.values())


def normalize_boost(boost: int) -> float:
    return float(boost) / 6.0


def boost_multiplier(stage) -> float:
    stage = max(-6, min(6, int(stage or 0)))
    if stage >= 0:
        return (2.0 + stage) / 2.0
    return 2.0 / (2.0 - stage)


def move_power(move) -> float:
    power = move.base_power or 0
    return min(float(power) / 150.0, 1.0)


def move_accuracy(move) -> float:
    accuracy = move.accuracy

    if accuracy is True or accuracy is None:
        return 1.0

    return float(accuracy) / 100.0


def move_effectiveness(move, opponent) -> float:
    if opponent is None:
        return 1.0

    try:
        multiplier = opponent.damage_multiplier(move)
    except Exception:
        multiplier = 1.0

    return min(float(multiplier) / 4.0, 1.0)


def move_stab(move, pokemon) -> float:
    if pokemon is None:
        return 0.0

    return float(move.type in pokemon.types)


def move_priority(move) -> float:
    try:
        priority = move.priority
    except (KeyError, Exception):
        priority = 0
    return float(priority) / 5.0


def move_category_features(move):
    category = str(getattr(move, "category", "")).lower()

    is_physical = float("physical" in category)
    is_special = float("special" in category)
    is_status = float("status" in category)

    return is_physical, is_special, is_status


def status_features(pokemon):
    """burned, frozen, paralyzed, asleep, poisoned (covers PSN and TOX)."""
    if pokemon is None or pokemon.status is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    name = getattr(pokemon.status, "name", str(pokemon.status)).upper()

    burned = float(name == "BRN")
    frozen = float(name == "FRZ")
    paralyzed = float(name == "PAR")
    asleep = float(name == "SLP")
    poisoned = float(name in ("PSN", "TOX"))

    return [burned, frozen, paralyzed, asleep, poisoned]


def weather_features(battle):
    weather = str(getattr(battle, "weather", "")).lower()

    sun = float("sun" in weather)
    rain = float("rain" in weather)
    sand = float("sand" in weather)
    snow = float("snow" in weather or "hail" in weather)

    return [sun, rain, sand, snow]


def side_condition_present(side_conditions, name: str) -> float:
    text = str(side_conditions).lower()
    return float(name.lower() in text)


def hazard_features(battle):
    own_conditions = getattr(battle, "side_conditions", {})
    opp_conditions = getattr(battle, "opponent_side_conditions", {})

    own_rocks = side_condition_present(own_conditions, "stealth_rock")
    own_spikes = side_condition_present(own_conditions, "spikes")
    own_toxic_spikes = side_condition_present(own_conditions, "toxic_spikes")
    own_web = side_condition_present(own_conditions, "sticky_web")

    opp_rocks = side_condition_present(opp_conditions, "stealth_rock")
    opp_spikes = side_condition_present(opp_conditions, "spikes")
    opp_toxic_spikes = side_condition_present(opp_conditions, "toxic_spikes")
    opp_web = side_condition_present(opp_conditions, "sticky_web")

    return [
        own_rocks,
        own_spikes,
        own_toxic_spikes,
        own_web,
        opp_rocks,
        opp_spikes,
        opp_toxic_spikes,
        opp_web,
    ]


def type_one_hot(pokemon_type):
    """One-hot over the 18 standard types; zero vector for None/edge-case types."""
    vec = [0.0] * N_TYPES

    if pokemon_type is None:
        return vec

    idx = TYPE_INDEX.get(getattr(pokemon_type, "name", None))
    if idx is not None:
        vec[idx] = 1.0

    return vec


def base_stats_features(pokemon):
    """Atk, Def, SpA, SpD, Spe base stats, normalized to roughly [0, 1]."""
    if pokemon is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    stats = getattr(pokemon, "base_stats", None) or {}

    return [
        min(float(stats.get("atk", 0)) / BASE_STAT_SCALE, 1.0),
        min(float(stats.get("def", 0)) / BASE_STAT_SCALE, 1.0),
        min(float(stats.get("spa", 0)) / BASE_STAT_SCALE, 1.0),
        min(float(stats.get("spd", 0)) / BASE_STAT_SCALE, 1.0),
        min(float(stats.get("spe", 0)) / BASE_STAT_SCALE, 1.0),
    ]


def real_stats_features(pokemon):
    """Atk/Def/SpA/SpD/Spe from real computed stats when known, else base stats."""
    if pokemon is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    real = getattr(pokemon, "stats", None) or {}
    base = getattr(pokemon, "base_stats", None) or {}

    def pick(stat):
        value = real.get(stat)
        if value is not None:
            return min(float(value) / REAL_STAT_SCALE, 1.0)
        return min(float(base.get(stat, 0)) / BASE_STAT_SCALE, 1.0)

    return [pick("atk"), pick("def"), pick("spa"), pick("spd"), pick("spe")]


def offensive_matchup(pokemon, opponent) -> float:
    """Best-case multiplier attacking `opponent` with one of `pokemon`'s STAB types."""
    if pokemon is None or opponent is None:
        return 0.5

    types = [t for t in (pokemon.type_1, pokemon.type_2) if t is not None]
    if not types:
        return 0.5

    try:
        multiplier = max(opponent.damage_multiplier(t) for t in types)
    except Exception:
        return 0.5

    return min(float(multiplier) / 4.0, 1.0)


def defensive_matchup(pokemon, opponent) -> float:
    """Worst-case multiplier `pokemon` takes from one of the opponent's STAB types."""
    if pokemon is None or opponent is None:
        return 0.5

    opp_types = [t for t in (opponent.type_1, opponent.type_2) if t is not None]
    if not opp_types:
        return 0.5

    try:
        multiplier = max(pokemon.damage_multiplier(t) for t in opp_types)
    except Exception:
        return 0.5

    return min(float(multiplier) / 4.0, 1.0)


def speed_relative(pokemon, opponent) -> float:
    """Signed, bounded [-1, 1] speed comparison (`pokemon` is a bench mon, no boosts)."""
    if pokemon is None or opponent is None:
        return 0.0

    mon_spe = float(getattr(pokemon, "base_stats", {}).get("spe", 0) or 0)

    opp_stats = getattr(opponent, "stats", None) or {}
    opp_spe = opp_stats.get("spe")
    if opp_spe is None:
        opp_spe = getattr(opponent, "base_stats", {}).get("spe", 0)
    opp_spe = float(opp_spe or 0)

    total = mon_spe + opp_spe
    if total <= 0:
        return 0.0

    return (mon_spe - opp_spe) / total


def move_coverage_features(pokemon, opponent):
    """Best known move's power, best known effectiveness vs opponent, and moveset coverage."""
    moves = list(getattr(pokemon, "moves", {}).values()) if pokemon is not None else []
    coverage_count = min(len(moves) / 4.0, 1.0)

    damaging = [m for m in moves if (m.base_power or 0) > 0]
    if not damaging or opponent is None:
        # no known damaging moves - assume neutral effectiveness, not 0
        return [0.0, 0.5, coverage_count]

    max_power = max(move_power(m) for m in damaging)
    best_effectiveness = max(move_effectiveness(m, opponent) for m in damaging)

    return [max_power, best_effectiveness, coverage_count]


def switch_features(pokemon, opponent):
    """Full feature block for one bench mon that's available to switch to."""
    obs = [hp_fraction(pokemon)]
    obs.extend(type_one_hot(getattr(pokemon, "type_1", None)))
    obs.extend(type_one_hot(getattr(pokemon, "type_2", None)))
    obs.extend(status_features(pokemon))
    obs.extend(base_stats_features(pokemon))
    obs.append(offensive_matchup(pokemon, opponent))
    obs.append(defensive_matchup(pokemon, opponent))
    obs.append(speed_relative(pokemon, opponent))
    obs.extend(move_coverage_features(pokemon, opponent))
    return obs


# hp(1) + type1(18) + type2(18) + status(5) + base_stats(5) + matchups(2) + speed(1) + coverage(3)
SWITCH_BLOCK_SIZE = 1 + N_TYPES + N_TYPES + 5 + 5 + 1 + 1 + 1 + 3


def opponent_slot_features(pokemon, is_active, your_active):
    """One opponent team slot; leading "unknown" flag marks an unrevealed slot."""
    if pokemon is None:
        return [1.0] + [0.0] * (OPPONENT_SLOT_SIZE - 1)

    obs = [0.0]  # unknown flag - this slot is revealed
    obs.append(hp_fraction(pokemon))
    obs.append(float(pokemon.fainted))
    obs.extend(status_features(pokemon))
    obs.extend(type_one_hot(getattr(pokemon, "type_1", None)))
    obs.extend(type_one_hot(getattr(pokemon, "type_2", None)))
    obs.extend(move_coverage_features(pokemon, your_active))

    boosts = getattr(pokemon, "boosts", None) or {}
    obs.append(normalize_boost(boosts.get("atk", 0)))
    obs.append(normalize_boost(boosts.get("def", 0)))
    obs.append(normalize_boost(boosts.get("spa", 0)))
    obs.append(normalize_boost(boosts.get("spd", 0)))
    obs.append(normalize_boost(boosts.get("spe", 0)))

    obs.append(float(is_active))

    return obs


# unknown(1) + hp(1) + fainted(1) + status(5) + type1(18) + type2(18) + coverage(3) + boosts(5) + active(1)
OPPONENT_SLOT_SIZE = 1 + 1 + 1 + 5 + N_TYPES + N_TYPES + 3 + 5 + 1


def opponent_team_features(battle):
    """One block per opponent team slot, unknown-flag padded for unrevealed mons."""
    your_active = battle.active_pokemon
    opp_active = battle.opponent_active_pokemon

    mons = list(battle.opponent_team.values())[:N_OPPONENT_SLOTS]

    obs = []
    for i in range(N_OPPONENT_SLOTS):
        if i < len(mons):
            mon = mons[i]
            is_active = opp_active is not None and mon is opp_active
            obs.extend(opponent_slot_features(mon, is_active, your_active))
        else:
            obs.extend(opponent_slot_features(None, False, your_active))

    return obs


def physical_bulk(pokemon) -> float:
    """Base HP x base Def, both pre-normalized so it's comparable across sides."""
    if pokemon is None:
        return 0.0

    base = getattr(pokemon, "base_stats", None) or {}
    hp = min(float(base.get("hp", 0)) / BASE_STAT_SCALE, 1.0)
    deff = min(float(base.get("def", 0)) / BASE_STAT_SCALE, 1.0)

    return hp * deff


def special_bulk(pokemon) -> float:
    """Same as physical_bulk but with SpD."""
    if pokemon is None:
        return 0.0

    base = getattr(pokemon, "base_stats", None) or {}
    hp = min(float(base.get("hp", 0)) / BASE_STAT_SCALE, 1.0)
    spd = min(float(base.get("spd", 0)) / BASE_STAT_SCALE, 1.0)

    return hp * spd


def signed_ratio(a: float, b: float) -> float:
    """(a - b) / (a + b), bounded [-1, 1]. 0 if both are 0."""
    total = a + b
    if total <= 0:
        return 0.0
    return (a - b) / total


def effective_speed(pokemon) -> float:
    """Speed adjusted for stage boosts and paralysis (ignores Trick Room/Tailwind/abilities)."""
    if pokemon is None:
        return 0.0

    stats = getattr(pokemon, "stats", None) or {}
    spe = stats.get("spe")
    if spe is None:
        spe = getattr(pokemon, "base_stats", {}).get("spe", 0)
    spe = float(spe or 0)

    boosts = getattr(pokemon, "boosts", None) or {}
    spe *= boost_multiplier(boosts.get("spe", 0))

    status_name = getattr(getattr(pokemon, "status", None), "name", None)
    if status_name == "PAR":
        spe *= 0.5

    return spe


def is_choice_locked(pokemon) -> float:
    """1.0 if the mon's known item is a choice item (proxy for lock state)."""
    if pokemon is None:
        return 0.0

    item = getattr(pokemon, "item", None)
    return float(item in CHOICE_ITEMS)


def active_matchup_features(battle):
    """Head-to-head comparison of the two active mons."""
    active = battle.active_pokemon
    opponent = battle.opponent_active_pokemon

    obs = []

    obs.extend(type_one_hot(getattr(active, "type_1", None)))
    obs.extend(type_one_hot(getattr(active, "type_2", None)))
    obs.extend(type_one_hot(getattr(opponent, "type_1", None)))
    obs.extend(type_one_hot(getattr(opponent, "type_2", None)))

    obs.extend(real_stats_features(active))
    obs.extend(real_stats_features(opponent))

    my_speed = effective_speed(active)
    opp_speed = effective_speed(opponent)

    obs.append(signed_ratio(my_speed, opp_speed))
    obs.append(signed_ratio(physical_bulk(active), physical_bulk(opponent)))
    obs.append(signed_ratio(special_bulk(active), special_bulk(opponent)))
    obs.append(float(my_speed > opp_speed))

    obs.append(is_choice_locked(active))
    obs.append(is_choice_locked(opponent))

    obs.append(float(not getattr(battle, "used_tera", False)))
    obs.append(float(not getattr(battle, "opponent_used_tera", False)))

    obs.extend(type_one_hot(getattr(active, "tera_type", None)))
    obs.extend(type_one_hot(getattr(opponent, "tera_type", None)))

    return obs


# types(36+36) + stats(5+5) + speed/bulk ratios(3) + is_faster(1) + choice(2) + tera(2+36+36)
ACTIVE_MATCHUP_SIZE = (
    N_TYPES * 2 + N_TYPES * 2 + 5 + 5 + 1 + 1 + 1 + 1 + 2 + 2 + N_TYPES * 2
)


# --- observation layout -----------------------------------------------------
# Single source of truth for how the flat observation is sliced. battle_to_features
# must emit segments in exactly this order; dqn.QNetwork reads slices from here.
#   basic    : hp(2) fainted(2) n_moves, n_switches, can_tera (3) own boosts(5) opp boosts(5)
#   moves    : N_MOVES blocks of MOVE_BLOCK_SIZE
#   tail     : status(5+5) weather(4) context(4) hazards(8)
BASIC_SIZE = 17
MOVE_BLOCK_SIZE = 8
TAIL_SIZE = 26

_SEGMENTS = [
    ("basic", BASIC_SIZE),
    ("moves", N_MOVES * MOVE_BLOCK_SIZE),
    ("tail", TAIL_SIZE),
    ("switches", N_SWITCHES * SWITCH_BLOCK_SIZE),
    ("matchup", ACTIVE_MATCHUP_SIZE),
    ("opponents", N_OPPONENT_SLOTS * OPPONENT_SLOT_SIZE),
]

OBS_LAYOUT = {}
_offset = 0
for _name, _size in _SEGMENTS:
    OBS_LAYOUT[_name] = (_offset, _offset + _size)
    _offset += _size
OBS_SIZE = _offset


def battle_to_features(battle) -> np.ndarray:
    active = battle.active_pokemon
    opponent = battle.opponent_active_pokemon

    obs = []

    obs.append(hp_fraction(active))
    obs.append(hp_fraction(opponent))

    obs.append(count_fainted(battle.team) / 6.0)
    obs.append(count_fainted(battle.opponent_team) / 6.0)

    obs.append(len(battle.available_moves) / 4.0)
    obs.append(len(battle.available_switches) / 5.0)

    obs.append(float(battle.can_tera))

    if active is not None:
        obs.append(normalize_boost(active.boosts.get("atk", 0)))
        obs.append(normalize_boost(active.boosts.get("def", 0)))
        obs.append(normalize_boost(active.boosts.get("spa", 0)))
        obs.append(normalize_boost(active.boosts.get("spd", 0)))
        obs.append(normalize_boost(active.boosts.get("spe", 0)))
    else:
        obs.extend([0.0, 0.0, 0.0, 0.0, 0.0])

    if opponent is not None:
        obs.append(normalize_boost(opponent.boosts.get("atk", 0)))
        obs.append(normalize_boost(opponent.boosts.get("def", 0)))
        obs.append(normalize_boost(opponent.boosts.get("spa", 0)))
        obs.append(normalize_boost(opponent.boosts.get("spd", 0)))
        obs.append(normalize_boost(opponent.boosts.get("spe", 0)))
    else:
        obs.extend([0.0, 0.0, 0.0, 0.0, 0.0])

    available_moves = battle.available_moves[:4]
    for i in range(4):
        if i < len(available_moves):
            move = available_moves[i]
            physical, special, status = move_category_features(move)
            obs.append(move_power(move))
            obs.append(move_accuracy(move))
            obs.append(move_effectiveness(move, opponent))
            obs.append(move_stab(move, active))
            obs.append(move_priority(move))
            obs.append(physical)
            obs.append(special)
            obs.append(status)
        else:
            obs.extend([0.0] * 8)

    # active / opponent status
    obs.extend(status_features(active))
    obs.extend(status_features(opponent))

    # weather
    obs.extend(weather_features(battle))

    # battle context
    obs.append(float(getattr(battle, "trapped", False)))
    obs.append(float(getattr(battle, "force_switch", False)))
    obs.append(float(active is None))
    obs.append(float(opponent is None))

    # hazards
    obs.extend(hazard_features(battle))

    # per-switch blocks, zero-padded up to N_SWITCHES
    available_switches = battle.available_switches[:N_SWITCHES]
    for i in range(N_SWITCHES):
        if i < len(available_switches):
            obs.extend(switch_features(available_switches[i], opponent))
        else:
            obs.extend([0.0] * SWITCH_BLOCK_SIZE)

    # active-vs-active matchup
    obs.extend(active_matchup_features(battle))

    # full revealed opponent team, unknown-flag padded
    obs.extend(opponent_team_features(battle))

    result = np.asarray(obs, dtype=np.float32)

    assert result.shape[0] == OBS_SIZE, (
        f"battle_to_features produced {result.shape[0]} values, "
        f"but OBS_LAYOUT expects {OBS_SIZE}. Update the layout constants to match."
    )

    return result
