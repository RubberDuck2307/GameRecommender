"""Shared data of the collaborative-filtering models: file paths and loading functions.

Files (written by prepare_data.py, in collaborative_filtering/data/):
  steam_played.npz     cleaned played games of every player, CSR format (see prepare_data.py)
  steam_games.tsv      game index <TAB> Steam item_id <TAB> game name
  cleaning_log.tsv     removed and merged items
  steam_played_raw.npz, steam_games_raw.tsv : the same without the cleaning (prepare_data.py --no-clean)
The raw dataset australian_users_items.json (or .json.gz) is read from the repository root.
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# collaborative_filtering/
CF_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = CF_DIR / "data"
DATA = DATA_DIR / "steam_played.npz"
GAMES = DATA_DIR / "steam_games.tsv"
LOG = DATA_DIR / "cleaning_log.tsv"
DATA_RAW = DATA_DIR / "steam_played_raw.npz"
GAMES_RAW = DATA_DIR / "steam_games_raw.tsv"
# raw UCSD Steam dataset, at the repository root (not in git)
RAW_JSON = CF_DIR.parent / "australian_users_items.json"


def raw_json():
    """Path of the raw dataset: the .json, or else the .json.gz distributed by UCSD."""
    gz = RAW_JSON.with_name(RAW_JSON.name + ".gz")
    return gz if not RAW_JSON.exists() and gz.exists() else RAW_JSON


def load_data(path=DATA, n_users=0, min_playtime=0):
    """First n_users players (0 = all) of a file written by prepare_data.py
    -> (binary CSR matrix players x games, user_ids).
    X[u, g] = 1 if player u played game g at least min_playtime minutes (and more than 0).
    Players keep their row even if no game passes the threshold (empty row)."""
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run python collaborative_filtering/data_preparation/prepare_data.py "
                         "--n-users 0 first")
    d = np.load(path)
    n_games = int(d["n_games"])
    n = len(d["user_ids"]) if n_users <= 0 else min(n_users, len(d["user_ids"]))
    indptr = d["indptr"][:n + 1].astype(np.int64)
    indices = d["indices"][:indptr[-1]].astype(np.int32)
    keep = d["playtime"][:indptr[-1]] >= min_playtime
    # games kept per player -> new row pointers
    rows = np.repeat(np.arange(n), np.diff(indptr))
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows[keep], minlength=n))])
    X = sp.csr_matrix((np.ones(int(keep.sum())), indices[keep], indptr), shape=(n, n_games))
    return X, d["user_ids"][:n]


def load_names(path=GAMES):
    """Game names, by game index (file: idx <TAB> item_id <TAB> name)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t", 2)[2] for line in f]
