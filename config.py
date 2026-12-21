N_MOVES = 4
N_TERA_MOVES = 4
N_SWITCHES = 5
N_OPPONENT_SLOTS = 6  # standard singles team size (gen9randombattle)

N_ACTIONS = N_MOVES + N_TERA_MOVES + N_SWITCHES

OBS_SIZE = 784

USE_CUDA = True  # falls back to CPU if CUDA is unavailable

BATTLE_FORMAT = "gen9randombattle"

SERVER_URL = "ws://localhost:8000/showdown/websocket"
