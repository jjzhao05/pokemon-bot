import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from poke_env.battle import Battle

from action_mask import get_action_mask
from config import N_ACTIONS
from features import OBS_SIZE
from features import battle_to_features

RAW_DIR = "replay_data/raw"
DATASET_DIR = "replay_data/dataset"
SHOWDOWN_DIR = "pokemon-showdown"
SHARD_SIZE = 50_000
WINNER_ONLY = True
READ_TIMEOUT = 2.0
WATCHDOG_SECONDS = 120
SEND_DELAY = 0.5
PROCESSED_LOG_NAME = "processed.log"
WORKERS = 4

ACTION_LINE_RE = re.compile(r"^>(p[12]) (move|switch)(.*)$")


def to_id_str(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse_inputlog(inputlog: str):
    header_lines = []
    actions = {"p1": [], "p2": []}
    for line in inputlog.splitlines():
        line = line.strip()
        match = ACTION_LINE_RE.match(line)
        if not match:
            if line.startswith(">") and not actions["p1"] and not actions["p2"]:
                header_lines.append(line)
            continue

        side, kind, rest = match.groups()
        tokens = rest.strip().split()
        if not tokens:
            continue

        if kind == "move":
            move_id = to_id_str(tokens[0])
            is_tera = any("tera" in t.lower() for t in tokens[1:])
            actions[side].append((line, "move", move_id, is_tera))
        else:
            actions[side].append((line, "switch", tokens[0], False))

    return header_lines, actions


def find_switch_index(battle, team_order, target_token):
    if target_token.isdigit():
        slot = int(target_token) - 1
        if 0 <= slot < len(team_order):
            target_mon = battle.team.get(team_order[slot])
            if target_mon is not None:
                for i, mon in enumerate(battle.available_switches):
                    if mon is target_mon:
                        return i
        return None

    target_id = to_id_str(target_token)
    for i, mon in enumerate(battle.available_switches):
        if to_id_str(getattr(mon, "species", "")) == target_id:
            return i
    return None


def find_move_index(battle, move_id, is_tera):
    for i, move in enumerate(battle.available_moves[:4]):
        if move.id == move_id:
            return (4 + i) if is_tera else i
    return None


class ReplaySimulator:
    def __init__(self, replay_id: str, usernames: dict):
        self.proc = subprocess.Popen(
            ["node", "pokemon-showdown", "simulate-battle"],
            cwd=SHOWDOWN_DIR,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        quiet_logger = logging.getLogger(f"replay-{replay_id}")
        quiet_logger.addHandler(logging.NullHandler())
        quiet_logger.setLevel(logging.CRITICAL)
        # username must match the real player name from the |player| protocol
        # line, or the Battle object never learns which side is "mine" and
        # misclassifies its own team as the opponent's
        self.battles = {
            "p1": Battle(replay_id, usernames["p1"], quiet_logger, gen=9),
            "p2": Battle(replay_id, usernames["p2"], quiet_logger, gen=9),
        }
        self.team_order = {"p1": [], "p2": []}
        self.finished = False
        self._buffer = ""

        # select() only works on sockets on Windows, not pipes, so stdout is
        # drained on a background thread into a queue instead
        self._out_queue = queue.Queue()
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

    def _reader_loop(self):
        for line in iter(self.proc.stdout.readline, ""):
            self._out_queue.put(line)
        self._out_queue.put(None)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()

    def _read_available(self, timeout=READ_TIMEOUT):
        first = True
        while True:
            try:
                line = self._out_queue.get(timeout=timeout if first else 0.2)
            except queue.Empty:
                break
            first = False
            if line is None:
                self.finished = True
                break
            self._buffer += line

        parts = self._buffer.split("\n\n")
        complete_blocks = parts[:-1]
        self._buffer = parts[-1]
        return [b for b in (p.strip("\n") for p in complete_blocks) if b]

    def _send(self, raw_line: str):
        self.proc.stdin.write(raw_line + "\n")
        self.proc.stdin.flush()
        # node coalesces output when writes arrive faster than it processes
        # them; without this pause, most intermediate decisions never flush
        time.sleep(SEND_DELAY)
        return self._read_available(timeout=1.0)

    def _apply_line_to_battle(self, battle, line: str):
        if not line.startswith("|"):
            return
        if line.startswith("|win|") or line.startswith("|tie|"):
            self.finished = True
        try:
            battle.parse_message(line.split("|"))
        except Exception:
            pass

    def _apply_update_line(self, line: str):
        for battle in self.battles.values():
            self._apply_line_to_battle(battle, line)

    def _apply_update_block(self, lines):
        # "update" is the omniscient stream: |split|pN is followed by a
        # secret line (exact info, only valid for player N) and a shared
        # line (obscured info, valid for everyone else) - each battle must
        # only see the variant meant for it, or team state gets corrupted
        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            if line.startswith("|split|"):
                secret_side = line[len("|split|"):].strip()
                secret_line = lines[i + 1] if i + 1 < n else ""
                shared_line = lines[i + 2] if i + 2 < n else ""
                for side, battle in self.battles.items():
                    chosen = secret_line if side == secret_side else shared_line
                    self._apply_line_to_battle(battle, chosen)
                i += 3
            else:
                self._apply_update_line(line)
                i += 1

    def process_output(self, blocks, action_queue, keep_sides, samples):
        ready_sides = []

        for block in blocks:
            lines = block.split("\n")
            header = lines[0].strip()

            if header == "update":
                self._apply_update_block(lines[1:])

            elif header == "sideupdate" and len(lines) >= 2:
                side = lines[1].strip()
                battle = self.battles.get(side)
                if battle is None:
                    continue

                for line in lines[2:]:
                    if line.startswith("|request|"):
                        payload = line[len("|request|"):]
                        if not payload:
                            continue
                        try:
                            request = json.loads(payload)
                        except Exception:
                            continue

                        if request.get("side", {}).get("pokemon"):
                            self.team_order[side] = [
                                p["ident"] for p in request["side"]["pokemon"]
                            ]

                        is_wait = bool(request.get("wait"))
                        is_decision = (not is_wait) and (
                            "active" in request or request.get("forceSwitch")
                        )

                        try:
                            battle.parse_request(request)
                        except Exception:
                            continue

                        if is_decision and action_queue[side]:
                            raw_line, kind, value, tera = action_queue[side][0]
                            action_index = None
                            if kind == "move":
                                action_index = find_move_index(battle, value, tera)
                            else:
                                switch_idx = find_switch_index(
                                    battle, self.team_order[side], value
                                )
                                if switch_idx is not None:
                                    action_index = 8 + switch_idx

                            if action_index is not None and side in keep_sides:
                                try:
                                    obs = battle_to_features(battle)
                                    mask = get_action_mask(battle)
                                except Exception:
                                    mask = None
                                if mask is not None and mask[action_index]:
                                    samples.append((obs, action_index, mask))

                            action_queue[side].pop(0)
                            ready_sides.append((side, raw_line))

                    elif line.startswith("|"):
                        self._apply_update_line(line)

        return ready_sides

    def run(self, header_lines, action_queue, keep_sides):
        samples = []
        start_time = time.time()

        for line in header_lines:
            self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        time.sleep(3.0)  # node cold-start; only paid once per subprocess
        # the header response sets player_role (via |player| lines) and both
        # starting Pokemon's switch-ins - it must be applied like any other
        # block, not discarded, or team state is wrong for the rest of the run.
        # it also contains both sides' turn-1 decision requests, so turn 1 is
        # recoverable too, no blind-seeding needed
        header_blocks = self._read_available(timeout=1.0)
        ready = self.process_output(header_blocks, action_queue, keep_sides, samples)
        pending = [raw_line for _, raw_line in ready]

        while pending and not self.finished and time.time() - start_time < WATCHDOG_SECONDS:
            raw_line = pending.pop(0)
            out = self._send(raw_line)
            ready = self.process_output(out, action_queue, keep_sides, samples)
            pending.extend(raw_line for _, raw_line in ready)

        return samples


def process_replay(replay_path: str):
    with open(replay_path, "r", encoding="utf-8") as f:
        replay = json.load(f)

    inputlog = replay.get("inputlog")
    if not inputlog:
        return []

    winner = None
    for line in replay.get("log", "").splitlines():
        if line.startswith("|win|"):
            winner = line[len("|win|"):].strip()
            break

    players = replay.get("players", [None, None])
    winning_side = None
    if winner is not None:
        if len(players) > 0 and players[0] == winner:
            winning_side = "p1"
        elif len(players) > 1 and players[1] == winner:
            winning_side = "p2"

    if WINNER_ONLY and winning_side is not None:
        keep_sides = {winning_side}
    else:
        keep_sides = {"p1", "p2"}

    header_lines, action_queue = parse_inputlog(inputlog)
    if not header_lines:
        return []

    usernames = {
        "p1": players[0] if len(players) > 0 else "p1",
        "p2": players[1] if len(players) > 1 else "p2",
    }
    sim = ReplaySimulator(replay.get("id", "replay"), usernames)
    try:
        samples = sim.run(header_lines, action_queue, keep_sides)
    finally:
        sim.close()

    return samples


def iter_raw_replays(raw_dir: str):
    for name in sorted(os.listdir(raw_dir)):
        if name.endswith(".json"):
            yield os.path.join(raw_dir, name)


def load_processed(processed_log: str) -> set:
    if not os.path.exists(processed_log):
        return set()
    with open(processed_log, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def next_shard_index(out_dir: str) -> int:
    existing = [f for f in os.listdir(out_dir) if f.startswith("shard_") and f.endswith(".npz")]
    if not existing:
        return 0
    return max(int(f[len("shard_"):-len(".npz")]) for f in existing) + 1


def _process_replay_safe(replay_path: str):
    try:
        return replay_path, process_replay(replay_path), None
    except Exception as e:
        return replay_path, [], str(e)


def build_dataset(
    raw_dir: str = RAW_DIR,
    out_dir: str = DATASET_DIR,
    workers: int = WORKERS,
):
    import multiprocessing as mp

    os.makedirs(out_dir, exist_ok=True)
    processed_log_path = os.path.join(out_dir, PROCESSED_LOG_NAME)
    processed = load_processed(processed_log_path)
    processed_log = open(processed_log_path, "a", encoding="utf-8")

    obs_buf, action_buf, mask_buf = [], [], []
    shard_idx = next_shard_index(out_dir)
    total_samples = 0
    total_replays = 0
    failed_replays = 0

    def flush():
        nonlocal shard_idx, obs_buf, action_buf, mask_buf
        if not obs_buf:
            return
        path = os.path.join(out_dir, f"shard_{shard_idx:05d}.npz")
        np.savez_compressed(
            path,
            observations=np.stack(obs_buf).astype(np.float32),
            actions=np.array(action_buf, dtype=np.int64),
            masks=np.stack(mask_buf).astype(bool),
        )
        print(f"Saved {path} ({len(obs_buf)} samples)")
        shard_idx += 1
        obs_buf, action_buf, mask_buf = [], [], []

    all_paths = list(iter_raw_replays(raw_dir))
    replay_paths = [p for p in all_paths if os.path.basename(p) not in processed]

    print(
        f"{len(all_paths)} raw replays total, {len(processed)} already processed, "
        f"processing {len(replay_paths)} this run with {workers} worker processes."
    )

    # processed.log is written per-replay as we go, so killing this run
    # partway through and rerunning just skips what's already done here
    with mp.Pool(workers) as pool:
        for replay_path, samples, error in pool.imap_unordered(_process_replay_safe, replay_paths):
            total_replays += 1
            if error is not None:
                failed_replays += 1
                print(f"Skipping {replay_path}: {error}")

            for obs, action, mask in samples:
                obs_buf.append(obs)
                action_buf.append(action)
                mask_buf.append(mask)
                total_samples += 1

            processed_log.write(os.path.basename(replay_path) + "\n")
            processed_log.flush()

            if len(obs_buf) >= SHARD_SIZE:
                flush()

            if total_replays % 50 == 0:
                print(f"Processed {total_replays}/{len(replay_paths)} replays, {total_samples} samples so far, {failed_replays} failed")

    processed_log.close()

    flush()
    print(f"Done. {total_replays} replays processed, {failed_replays} failed, {total_samples} new samples.")


if __name__ == "__main__":
    build_dataset()
