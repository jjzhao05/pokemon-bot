import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

FORMAT = "gen9randombattle"
TARGET_REPLAYS = 30_000
PER_RUN_LIMIT = 3_000
MIN_RATING = None  # None = any rated game, no elo floor
OUT_DIR = "replay_data/raw"
STATE_PATH = "replay_data/scrape_state.json"
CONCURRENCY = 8
REQUEST_DELAY = 0.1
SEARCH_BASE = "https://replay.pokemonshowdown.com/search.json"
REPLAY_BASE = "https://replay.pokemonshowdown.com"


def already_have(replay_id: str) -> bool:
    return os.path.exists(os.path.join(OUT_DIR, f"{replay_id}.json"))


def count_downloaded() -> int:
    if not os.path.isdir(OUT_DIR):
        return 0
    return sum(1 for f in os.listdir(OUT_DIR) if f.endswith(".json"))


def load_state() -> dict:
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            state = json.load(f)
            state.setdefault("pending_ids", [])
            return state
    return {"last_page": 1, "pending_ids": []}


def save_state(state: dict) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f)


def list_replay_ids(state: dict, want_count: int):
    session = requests.Session()

    # use up leftover ids from a previously over-fetched search page first
    pending = state.get("pending_ids", [])
    ids = pending[:want_count]
    pending = pending[want_count:]

    page = state["last_page"]
    empty_pages = 0

    while len(ids) < want_count and empty_pages < 3:
        try:
            resp = session.get(SEARCH_BASE, params={"format": FORMAT, "page": page}, timeout=15)
            resp.raise_for_status()
            results = resp.json()
        except Exception as e:
            print(f"Search page {page} failed: {e}")
            page += 1
            continue

        if not results:
            empty_pages += 1
            page += 1
            continue
        empty_pages = 0

        # a full page is always consumed at once, its ids buffered in "pending"
        # rather than dropped, so a later run can pick up any surplus
        for entry in results:
            rating = entry.get("rating")
            if rating is None:
                continue  # unrated/casual battle, not a ranked game
            if MIN_RATING and rating < MIN_RATING:
                continue
            if not already_have(entry["id"]):
                pending.append(entry["id"])

        page += 1
        time.sleep(REQUEST_DELAY)

        take = want_count - len(ids)
        ids.extend(pending[:take])
        pending = pending[take:]

        if page % 20 == 0:
            print(f"Collected {len(ids)} new candidate ids so far (page {page})...")

    state["last_page"] = page
    state["pending_ids"] = pending
    save_state(state)
    return ids[:want_count]


def download_replay(session, replay_id: str):
    if already_have(replay_id):
        return replay_id, True, 0

    try:
        resp = session.get(f"{REPLAY_BASE}/{replay_id}.json", timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return replay_id, False, 0

    if not data.get("inputlog"):
        return replay_id, False, 0

    path = os.path.join(OUT_DIR, f"{replay_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    return replay_id, True, os.path.getsize(path)


def download_all(replay_ids):
    os.makedirs(OUT_DIR, exist_ok=True)
    session = requests.Session()
    ok, failed, bytes_written = 0, 0, 0

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {executor.submit(download_replay, session, rid): rid for rid in replay_ids}
        for i, future in enumerate(as_completed(futures), 1):
            _, success, size = future.result()
            if success:
                ok += 1
                bytes_written += size
            else:
                failed += 1
            if i % 200 == 0:
                print(f"Downloaded {ok} replays, {failed} failed, {i}/{len(replay_ids)} attempted")

    print(f"This run: {ok} replays saved, {failed} failed/skipped, {bytes_written / 1024 / 1024:.1f} MB written.")


def print_storage_summary():
    total = count_downloaded()
    if total == 0:
        return

    sample_bytes = 0
    sample_n = 0
    for name in os.listdir(OUT_DIR)[:200]:
        if name.endswith(".json"):
            sample_bytes += os.path.getsize(os.path.join(OUT_DIR, name))
            sample_n += 1

    avg_kb = (sample_bytes / sample_n / 1024) if sample_n else 0
    projected_mb = avg_kb * TARGET_REPLAYS / 1024
    print(
        f"On disk: {total} replays so far (~{avg_kb:.1f} KB average). "
        f"Projected total for {TARGET_REPLAYS} replays: ~{projected_mb:.0f} MB."
    )


if __name__ == "__main__":
    have = count_downloaded()
    print(f"Currently have {have}/{TARGET_REPLAYS} replays in {OUT_DIR}.")

    # runs in PER_RUN_LIMIT-sized batches until the target is hit, but state
    # (scrape_state.json) is saved after every batch, so killing the process
    # partway through and rerunning just continues from the last saved batch
    while have < TARGET_REPLAYS:
        state = load_state()
        want = min(PER_RUN_LIMIT, TARGET_REPLAYS - have)
        rating_desc = f"min rating {MIN_RATING}" if MIN_RATING else "any rated game"
        print(f"Searching for up to {want} new {FORMAT} replays ({rating_desc})...")
        ids = list_replay_ids(state, want)

        if not ids:
            print("No new candidate replays found. Stopping early.")
            break

        print(f"Found {len(ids)} new candidate replays. Downloading...")
        download_all(ids)
        have = count_downloaded()

    if have >= TARGET_REPLAYS:
        print("Target reached.")

    print_storage_summary()
