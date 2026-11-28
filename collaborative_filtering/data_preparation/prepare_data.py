"""Data preparation shared by the collaborative-filtering models (similar_items/ and frequent_itemsets/).

Input : australian_users_items.json or .json.gz (UCSD Steam dataset, repository root), one Python dict per line:
        {"user_id": ..., "items": [{"item_id": ..., "item_name": ..., "playtime_forever": minutes, ...}]}
Output (collaborative_filtering/data/):
        steam_played.npz, the played games of every player in CSR format:
          indptr   : the games of player i are indices[indptr[i]:indptr[i + 1]]
          indices  : compact game index (0 .. n_games - 1), sorted within each player
          playtime : minutes played, aligned with indices
          user_ids : Steam identifier of each player
          n_games  : number of distinct games
        steam_games.tsv: game index <TAB> Steam item_id <TAB> game name
        cleaning_log.tsv: action <TAB> item_id <TAB> name <TAB> merged into (item_id) <TAB> merged into (name)
        With --no-clean: steam_played_raw.npz and steam_games_raw.tsv, without the cleaning below.
Load them with dataset.load_data and dataset.load_names.

Choices:
  - a game is kept if playtime_forever > 0 (launched at least once); owned games that were never played are
    dropped. A stricter threshold can be applied when the data is loaded (load_data(..., min_playtime));
  - users that appear several times in the file are kept once (first occurrence);
  - a game listed twice in a library keeps its largest playtime;
  - users without any game in their library are dropped; users who own games but never played any are kept
    (empty row), so that the number of players counts every player with a library;
  - game indices follow the order of first appearance in the file (over all owned games).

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
  The game index is the same with and without cleaning: removed and merged games simply have no player.

Usage: python collaborative_filtering/data_preparation/prepare_data.py --n-users 0              (all users, cleaned)
       python collaborative_filtering/data_preparation/prepare_data.py --n-users 0 --no-clean   (all users, raw)
       python collaborative_filtering/data_preparation/prepare_data.py --input path/to/australian_users_items.json.gz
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

# collaborative_filtering/ on the import path, so that this file also works when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_preparation.dataset import DATA, DATA_RAW, GAMES, GAMES_RAW, LOG, raw_json  # noqa: E402

# ---- cleaning rules ------------------------------------------------------------
# 1. non-game items
NON_GAME = re.compile(r"\b(test server|test|beta|sdk|dedicated server|soundtrack|demo|public test)\b", re.I)
# real game whose name matches the regex above
KEEP = {"Test Drive Unlimited 2"}
# 2a. companion suffix: "<name of another game> [-|:] Multiplayer / Zombies / Single Player"
SUFFIX = re.compile(r"^(.*?)\s*[-:]?\s*(multiplayer|zombies|single ?player|singleplayer)$", re.I)
# 2b. companions that do not follow the naming pattern (checked by hand), companion -> main game
MANUAL = {
    # Medal of Honor(TM) Multiplayer -> Medal of Honor(TM) Single Player (same 6,036 owners)
    "47830": "47790",
    # Red Orchestra 2 - Single Player -> Rising Storm/Red Orchestra 2 Multiplayer
    "236830": "35450",
    # Killing Floor Mod: Defence Alliance 2 -> Killing Floor (free for KF owners: 14,000 of 14,216)
    "35420": "1250",
    # Half-Life 2: Lost Coast (free tech demo bundled with HL2) -> Half-Life 2
    "340": "220",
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


def read_libraries(path, n_users):
    """Reads the raw file -> (games [(item_id, name)] in order of first appearance, {item_id: index},
    user_ids, played games of every kept player [{item_id: minutes}], owners Counter)."""
    game_index, games = {}, []
    user_ids, seen, libraries = [], set(), []
    # number of players owning each game (played or not), used to choose the main game of a companion
    owners = Counter()
    n_read = 0
    with open_any(path) as fin:
        for line in fin:
            if n_users and n_read >= n_users:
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
    print(f"{n_read} lines read: {len(user_ids)} distinct users with a library, {len(games)} distinct games")
    return games, game_index, user_ids, libraries, owners


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=str(raw_json()))
    p.add_argument("--n-users", type=int, default=100, help="number of lines (users) to read (0 = all)")
    p.add_argument("--no-clean", action="store_true", help="keep every item (raw data, written to *_raw files)")
    p.add_argument("--out", help="output .npz (default: data/steam_played.npz, or data/steam_played_raw.npz)")
    p.add_argument("--games", help="output game list (default: data/steam_games.tsv, or data/steam_games_raw.tsv)")
    p.add_argument("--log", default=str(LOG), help="list of the removed and merged items (cleaned data only)")
    # Windows console (game names)
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()
    out = args.out or str(DATA_RAW if args.no_clean else DATA)
    games_out = args.games or str(GAMES_RAW if args.no_clean else GAMES)
    if not Path(args.input).exists():
        raise SystemExit(f"{args.input} not found: put the raw dataset at the repository root "
                         "or give its path with --input")

    games, game_index, user_ids, libraries, owners = read_libraries(args.input, args.n_users)
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    # ---- cleaning ----
    removed, merged = set(), {}
    if not args.no_clean:
        names = {item: name for item, name in games}
        removed, merged = cleaning_rules(names, owners)
        print(f"cleaning: {len(removed)} non-game items removed, {len(merged)} companion entries merged")
        with open(args.log, "w", encoding="utf-8") as f:
            f.write("action\titem_id\tname\tinto_item_id\tinto_name\n")
            for item in sorted(removed, key=int):
                f.write(f"removed\t{item}\t{names[item]}\t\t\n")
            for item, main in sorted(merged.items(), key=lambda x: int(x[0])):
                f.write(f"merged\t{item}\t{names.get(item, '')}\t{main}\t{names.get(main, '')}\n")

    # ---- CSR arrays ----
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
            # main game never seen in the loaded part (only with a small --n-users)
            if item not in game_index:
                game_index[item] = len(games)
                games.append((item, f"(main game of a merged companion, item_id {item})"))
            g = game_index[item]
            by_idx[g] = max(by_idx.get(g, 0), m)
        played = sorted(by_idx)
        indices.extend(played)
        playtime.extend(min(by_idx[g], 2**32 - 1) for g in played)
        indptr.append(len(indices))
    if not args.no_clean:
        print(f"cleaning: {n_removed_pairs} played (player, game) pairs removed, "
              f"{n_merged_pairs} merged into their main game")

    # 2 bytes per game index as long as there are fewer than 65,536 games
    idx_dtype = np.uint16 if len(games) < 2**16 else np.uint32
    np.savez_compressed(out,
                        indptr=np.frombuffer(indptr, dtype=np.int64),
                        indices=np.frombuffer(indices, dtype=np.uint32).astype(idx_dtype),
                        playtime=np.frombuffer(playtime, dtype=np.uint32),
                        user_ids=np.array(user_ids),
                        n_games=len(games))
    with open(games_out, "w", encoding="utf-8") as f:
        for idx, (item_id, name) in enumerate(games):
            f.write(f"{idx}\t{item_id}\t{name}\n")

    print(f"{len(indices)} (player, played game) pairs")
    print(f"-> {out}\n-> {games_out}" + ("" if args.no_clean else f"\n-> {args.log}"))


if __name__ == "__main__":
    main()
