"""CLEANED version of simple_user_user/prepare_data.py (the preparation of the LSH user-user model): the same
preparation + the cleaning of the association-rule notebook, implemented here from scratch
(simple_user_user/prepare_data.py itself is unchanged).

Cleaning:
  1. Non-game items are removed: every item whose name matches
     test server / test / beta / sdk / dedicated server / soundtrack / demo / public test
     (whole words, any case), except "Test Drive Unlimited 2" (a real game).
     E.g. "Left 4 Dead 2 Beta" has exactly the same owners as L4D2; "Dota 2 Test" is the most-owned item
     but rarely played.
  2. Companion entries are merged into their main game (one product = one item):
     a. automatic rule: an item whose name is ANOTHER game's name + "Multiplayer" / "Zombies" /
        "Single Player" (optionally after "-" or ":"; ™, ® and (TM) ignored) is counted as that game
        (if several games have that name: the one with the most owners);
        e.g. "Call of Duty: Black Ops II - Multiplayer" -> "Call of Duty: Black Ops II";
     b. 4 cases that do not follow the naming pattern, checked by hand (MANUAL below).
     If a player has both the companion and the main game, the main game keeps the largest playtime
     (same rule as a game listed twice).
The game index and data/steam_games_clean.tsv are the SAME as in simple_user_user/prepare_data.py (all owned games,
order of first appearance), so load_data / load_names of simple_user_user/model.py work unchanged; removed and merged games simply have
no player anymore. The lists of removed and merged games are written to data/cleaning_log.tsv.

Input : australian_users_items.json (UCSD Steam dataset, repo root), one Python dict per line:
        {"user_id": ..., "items": [{"item_id": ..., "item_name": ..., "playtime_forever": minutes, ...}]}
Output (in association_rules/data/): steam_played_clean.npz, the played games of every player in CSR format:
          indptr   : the games of player i are indices[indptr[i]:indptr[i + 1]]
          indices  : compact game index (0 .. n_games - 1), sorted within each player
          playtime : minutes played, aligned with indices
          user_ids : Steam identifier of each player
          n_games  : number of distinct games
        steam_games_clean.tsv: game index <TAB> Steam item_id <TAB> game name
        cleaning_log.tsv: action <TAB> item_id <TAB> name <TAB> merged into (item_id) <TAB> merged into (name)

Other choices (unchanged from simple_user_user/prepare_data.py):
  - a game is kept if playtime_forever > 0 (launched at least once). A stricter threshold can be applied
    when the data is loaded (MIN_PLAYTIME in simple_user_user/model.py), without preparing the data again;
  - users that appear several times in the file are kept once (first occurrence);
  - a game listed twice in a library keeps its largest playtime;
  - users without any game in their library are dropped; users who own games but never played
    any are kept (empty row), so that N_players in the idf counts every player with a library;
  - game indices follow the order of first appearance in the file (over all owned games).

Usage: python association_rules/prepare_data_clean.py --n-users 0     (all users)
       then load it with load_data("association_rules/data/steam_played_clean.npz", 0) of simple_user_user/model.py
"""
import argparse
import ast
import gzip
import re
import sys
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# raw dataset, shared with the rest of the project
RAW = HERE.parent / "australian_users_items.json"
DATA = HERE / "data" / "steam_played_clean.npz"
GAMES = HERE / "data" / "steam_games_clean.tsv"
LOG = HERE / "data" / "cleaning_log.tsv"

# ---- cleaning rules (same as frequent_itemsets.ipynb) -------------------------
# 1. non-game items
NON_GAME = re.compile(r"\b(test server|test|beta|sdk|dedicated server|soundtrack|demo|public test)\b", re.I)
KEEP = {"Test Drive Unlimited 2"}                     # real game that matches the regex
# 2a. companion suffix: "<name of another game> [-|:] Multiplayer / Zombies / Single Player"
SUFFIX = re.compile(r"^(.*?)\s*[-:]?\s*(multiplayer|zombies|single ?player|singleplayer)$", re.I)
# 2b. companions that do not follow the naming pattern (checked by hand), companion -> main game
MANUAL = {
    "47830": "47790",    # Medal of Honor(TM) Multiplayer        -> Medal of Honor(TM) Single Player (same 6,036 owners)
    "236830": "35450",   # Red Orchestra 2 - Single Player       -> Rising Storm/Red Orchestra 2 Multiplayer
    "35420": "1250",     # Killing Floor Mod: Defence Alliance 2 -> Killing Floor (free for KF owners: 14,000 of 14,216)
    "340": "220",        # Half-Life 2: Lost Coast (free tech demo bundled with HL2) -> Half-Life 2
}


def norm(name):
    """Name used to compare games: without ™ / ® / (TM), lower case, no surrounding spaces."""
    return re.sub(r"[™®]|\(tm\)", "", name, flags=re.I).strip().lower()


def cleaning_rules(names, owners):
    """names: {item_id: name}, owners: Counter {item_id: number of players owning it}
    -> (set of removed item_ids, {companion item_id: main item_id})."""
    removed = {item for item, n in names.items() if NON_GAME.search(n) and n not in KEEP}
    by_name = defaultdict(list)
    for item, n in names.items():
        by_name[norm(n)].append(item)
    merged = {}
    for item, n in names.items():
        m = SUFFIX.match(norm(n))
        if m:
            parents = [p for p in by_name.get(m.group(1).strip(), []) if p != item]
            if parents:
                # most-owned game with that name (owners counted without the removed items)
                merged[item] = max(parents, key=lambda p: 0 if p in removed else owners.get(p, 0))
    merged.update(MANUAL)
    return removed, merged


def open_any(path):
    """Opens a text file, gzip-compressed or not."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=str(RAW))
    p.add_argument("--out", default=str(DATA))
    p.add_argument("--games", default=str(GAMES))
    p.add_argument("--log", default=str(LOG))
    p.add_argument("--n-users", type=int, default=100, help="number of lines (users) to read (0 = all)")
    # Windows console (game names)
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    # Steam item_id -> compact index, and compact index -> (item_id, name)
    game_index, games = {}, []
    user_ids, seen = [], set()
    # played games of every kept player, {item_id: minutes}, BEFORE cleaning (cleaning needs the whole file)
    libraries = []
    # number of players owning each game (played or not), used to choose the main game of a companion
    owners = Counter()

    n_read = 0
    with open_any(args.input) as fin:
        for line in fin:
            if args.n_users and n_read >= args.n_users:
                break
            n_read += 1
            # Python dict (single quotes), not strict JSON
            user = ast.literal_eval(line)
            if user["user_id"] in seen:
                continue
            seen.add(user["user_id"])
            minutes = {}
            for it in user["items"]:
                item = str(it["item_id"])
                if item not in game_index:
                    game_index[item] = len(games)
                    games.append((item, it["item_name"]))
                if it["playtime_forever"] > 0:
                    minutes[item] = max(minutes.get(item, 0), it["playtime_forever"])
            owners.update({str(it["item_id"]) for it in user["items"]})
            if not user["items"]:
                continue
            user_ids.append(user["user_id"])
            libraries.append(minutes)
            if n_read % 10_000 == 0:
                print(f"  {n_read} users read...", flush=True)

    # ---- cleaning ----
    names = {item: name for item, name in games}
    removed, merged = cleaning_rules(names, owners)
    print(f"cleaning: {len(removed)} non-game items removed, {len(merged)} companion entries merged")
    with open(args.log, "w", encoding="utf-8") as f:
        f.write("action\titem_id\tname\tinto_item_id\tinto_name\n")
        for item in sorted(removed, key=int):
            f.write(f"removed\t{item}\t{names[item]}\t\t\n")
        for item, main in sorted(merged.items(), key=lambda x: int(x[0])):
            f.write(f"merged\t{item}\t{names.get(item, '')}\t{main}\t{names.get(main, '')}\n")

    indices, playtime, indptr = array("I"), array("I"), array("q", [0])
    n_removed_pairs = n_merged_pairs = 0
    for minutes in libraries:
        by_idx = {}
        for item, m in minutes.items():
            if item in removed:
                n_removed_pairs += 1
                continue
            if item in merged:
                item = merged[item]
                n_merged_pairs += 1
            if item not in game_index:          # main game never seen in the loaded part (small --n-users)
                game_index[item] = len(games)
                games.append((item, f"(main game of a merged companion, item_id {item})"))
            g = game_index[item]
            by_idx[g] = max(by_idx.get(g, 0), m)
        played = sorted(by_idx)
        indices.extend(played)
        playtime.extend(min(by_idx[g], 2**32 - 1) for g in played)
        indptr.append(len(indices))
    print(f"cleaning: {n_removed_pairs} played (player, game) pairs removed, "
          f"{n_merged_pairs} merged into their main game")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # 2 bytes per game index as long as there are fewer than 65,536 games
    idx_dtype = np.uint16 if len(games) < 2**16 else np.uint32
    np.savez_compressed(args.out,
                        indptr=np.frombuffer(indptr, dtype=np.int64),
                        indices=np.frombuffer(indices, dtype=np.uint32).astype(idx_dtype),
                        playtime=np.frombuffer(playtime, dtype=np.uint32),
                        user_ids=np.array(user_ids),
                        n_games=len(games))
    with open(args.games, "w", encoding="utf-8") as f:
        for idx, (item_id, name) in enumerate(games):
            f.write(f"{idx}\t{item_id}\t{name}\n")

    print(f"{n_read} lines read: {len(user_ids)} distinct users with a library, {len(games)} distinct games, "
          f"{len(indices)} (player, played game) pairs")
    print(f"-> {args.out}\n-> {args.games}\n-> {args.log}")


if __name__ == "__main__":
    main()
