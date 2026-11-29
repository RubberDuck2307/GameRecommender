"""LSH user-user recommender (user-based collaborative filtering), self-contained.

Model:
  - two weightings of a game g:
        count : w(g) = 1
        idf   : w(g) = c * log(1 + N_players / n_players(g))   (c: mean weight over the (player, game) pairs = 1)
  - the LSH buckets are filled with a plain weighted MinHash, without the penalty lambda. Here
        P(two players share one MinHash value) = Σ_{g ∈ A∩B} w(g) / Σ_{g ∈ A∪B} w(g)
    (weighted Jaccard, no λ). λ is only used afterwards, to rank the candidates found in the buckets.

Since w depends only on the game (count and idf), no min / max is needed:
    sim(A, B) = Σ_{g ∈ A∩B} w(g) / ( Σ_{g ∈ A∪B} w(g) + λ )
    score(u, j) = Σ_{v ∈ neighbors(u)} sim(u, v) · w(j) · 1[v played j]

Data: the cleaned played games shared with frequent_itemsets/ (collaborative_filtering/data/, written by
data_preparation/prepare_data.py and loaded with data_preparation/dataset.py). A game counts as played if
the player played it at least MIN_PLAYTIME minutes (and more than 0).

Usage: python collaborative_filtering/similar_items/model.py                         (first 100 players)
       python collaborative_filtering/similar_items/model.py --n-users 0 --all       (every player, to a file)
       python collaborative_filtering/similar_items/model.py --n-users 0 --user 76561197970982479 --weighting idf
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# collaborative_filtering/ on the import path: the data module is shared with frequent_itemsets/
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
# DATA, GAMES: files of collaborative_filtering/data/; load_data, load_names are re-exported for the other scripts
from data_preparation.dataset import DATA, GAMES, load_data, load_names  # noqa: E402,F401

# ---- parameters ---------------------------------------------------------------
# number of libraries loaded (0 = all)
N_USERS = 100
# minimum playtime (minutes) for a game to count as played; 0 = launched at least once
MIN_PLAYTIME = 0
# w(g): "count" | "idf" (tune_model.py: idf > count, +0.009)
WEIGHTING = "idf"
# λ: penalty of the similarity used to rank the candidates (not used in the buckets).
# tune_model.py: λ = 0, 2 or 7.5 are not significantly different at k = 300; 7.5 gives more varied recommendations
LAMBDA = 7.5
# k: neighbors used to recommend. tune_model.py (validation): the accuracy is flat from k = 150 to 800
# (differences of ±0.002, below the noise) while the variety of the recommendations keeps falling as k grows,
# so the smallest k of the plateau is kept (k = 150: 0.356, 348 distinct games per slice; k = 200: 0.354, 326)
K_NEIGHBORS = 150
# length of the MinHash signatures
N_HASHES = 240
# bands of r = 2 rows (tune_lsh.py: most of the exact neighbors and almost all of their similarity,
# same hit-rate as the exact search, faster)
BANDS = 120
# indexed players (potential neighbors): at least MIN_GAMES played games
MIN_GAMES = 3
# buckets larger than this are skipped during a query (0 = no limit)
MAX_BUCKET = 5000
# number of recommended games
N_RECS = 10
WEIGHTINGS = ("count", "idf")


def game_weights(X, mode):
    """w(g) for every game: 1 (count), or idf scaled so that its mean over the (player, game) pairs is 1."""
    if mode == "count":
        return np.ones(X.shape[1])
    if mode != "idf":
        raise ValueError(f"unknown weighting: {mode} (choices: {WEIGHTINGS})")
    # number of players of each game
    pop = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.zeros(X.shape[1])
    idf[pop > 0] = np.log1p(X.shape[0] / pop[pop > 0])
    return idf * (X.nnz / np.sum(idf * pop))


class MinHashLSH:
    """Weighted MinHash (exponential race) + LSH banding, without any penalty element.

    For each hash h, every game g gets a random key E_h(g) / w(g), with E_h(g) ~ Exp(1).
    The MinHash value of a set A is the game of A with the smallest key. A game wins with a
    probability proportional to its weight, so
        P(minhash_h(A) = minhash_h(B)) = Σ_{A∩B} w / Σ_{A∪B} w.
    With w = 1 this is the classic MinHash (random permutation of the games).

    Banding: the signature is cut into `bands` bands of r values; two players are candidates
    if they have the same r values on at least one band."""

    def __init__(self, w, n_hashes=N_HASHES, bands=BANDS, seed=0):
        if n_hashes % bands:
            raise ValueError(f"n_hashes ({n_hashes}) must be a multiple of bands ({bands})")
        rng = np.random.default_rng(seed)
        # w = 0 (game never played): key = inf
        with np.errstate(divide="ignore"):
            self.keys = (rng.exponential(size=(len(w), n_hashes)) / w[:, None]).astype(np.float32)
        self.n_hashes, self.bands, self.r = n_hashes, bands, n_hashes // bands
        self.mix = rng.integers(1, 2**63, size=self.r, dtype=np.uint64) | np.uint64(1)

    @property
    def threshold(self):
        """Similarity (without λ) at which a pair has about a 50% chance of becoming candidate."""
        return (1 / self.bands) ** (1 / self.r)

    def signature(self, games):
        """MinHash signature of a set of games: the winning game for each hash (n_hashes,)."""
        games = np.asarray(games)
        return games[self.keys[games].argmin(axis=0)].astype(np.int64)

    def band_keys(self, sig):
        """Signatures (..., n_hashes) -> one 64-bit key per band (..., bands)."""
        s = sig.reshape(*sig.shape[:-1], self.bands, self.r).astype(np.uint64)
        with np.errstate(over="ignore"):
            return (s * self.mix).sum(axis=-1, dtype=np.uint64)

    def index(self, X, rows):
        """Puts the players `rows` of X into the buckets (one hash table per band)."""
        sigs = np.empty((len(rows), self.n_hashes), dtype=np.int64)
        for i, u in enumerate(rows):
            sigs[i] = self.signature(X.indices[X.indptr[u]:X.indptr[u + 1]])
        # (n_rows, bands)
        keys = self.band_keys(sigs)
        self.rows = np.asarray(rows)
        # per band: (sorted keys, bucket starts, order)
        self.tables = []
        for b in range(self.bands):
            order = np.argsort(keys[:, b], kind="stable")
            uniq, start = np.unique(keys[order, b], return_index=True)
            self.tables.append((uniq, np.append(start, len(rows)), order))

    def bucket_sizes(self):
        return np.concatenate([np.diff(start) for _, start, _ in self.tables])

    def query(self, games, max_bucket=0):
        """Indexed players sharing at least one band with the set `games`.
        Buckets larger than max_bucket are skipped (0 = no limit).
        Returns (players, number of matching bands skipped because their bucket is too large)."""
        keys = self.band_keys(self.signature(games))
        parts, skipped = [], 0
        for b, (uniq, start, order) in enumerate(self.tables):
            pos = np.searchsorted(uniq, keys[b])
            if pos < len(uniq) and uniq[pos] == keys[b]:
                s, e = start[pos], start[pos + 1]
                if max_bucket and e - s > max_bucket:
                    skipped += 1
                    continue
                parts.append(order[s:e])
        if not parts:
            return np.empty(0, dtype=np.int64), skipped
        return self.rows[np.unique(np.concatenate(parts))], skipped


class SimpleUserUser:
    """User-user recommender: LSH candidates (no λ), ranked by the penalized similarity (with λ).
    lam, k and max_bucket are plain attributes: they can be changed without rebuilding the index."""

    def __init__(self, X, weighting=WEIGHTING, lam=LAMBDA, k=K_NEIGHBORS, n_hashes=N_HASHES,
                 bands=BANDS, min_games=MIN_GAMES, max_bucket=MAX_BUCKET, seed=0):
        self.X = X.tocsr()
        self.weighting = weighting
        self.w = game_weights(self.X, weighting)
        # Σ_{g ∈ A} w(g) for every player
        self.mass = self.X @ self.w
        self.lam, self.k, self.max_bucket = lam, k, max_bucket
        self.lsh = MinHashLSH(self.w, n_hashes, bands, seed)
        self.lsh.index(self.X, np.flatnonzero(np.diff(self.X.indptr) >= min_games))

    @property
    def label(self):
        cap = self.max_bucket if self.max_bucket else "none"
        return f"w = {self.weighting}, λ = {self.lam}, k = {self.k}, max bucket = {cap}"

    def neighbors(self, games, exclude=None):
        """k most similar indexed players to the set `games`.
        Returns (players, similarities, info) with info = {"candidates", "skipped_bands"}."""
        games = np.asarray(games, dtype=np.int64)
        if len(games) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0), {"candidates": 0, "skipped_bands": 0}
        cand, skipped = self.lsh.query(games, self.max_bucket)
        if exclude is not None:
            cand = cand[cand != exclude]
        info = {"candidates": len(cand), "skipped_bands": skipped}
        if len(cand) == 0:
            return cand, np.empty(0), info
        q = np.zeros(self.X.shape[1])
        q[games] = self.w[games]
        # Σ_{g ∈ A∩B} w(g)
        inter = self.X[cand] @ q
        # Σ_{g ∈ A∪B} w(g)
        union = q.sum() + self.mass[cand] - inter
        sim = inter / (union + self.lam)
        top = top_k(sim, self.k)
        return cand[top], sim[top], info

    def scores(self, games, exclude=None):
        """One score per game: Σ_v sim(u, v) · w(j) · 1[v played j]. Returns (scores, info)."""
        nb, sims, info = self.neighbors(games, exclude)
        return vote_scores(self.X, self.w, nb, sims), info


class ExactUserUser:
    """Same model as SimpleUserUser, but the neighbors are found by brute force: the query is
    compared with every indexed player (no LSH, no bucket). Reference for the tuning scripts."""

    def __init__(self, X, weighting=WEIGHTING, lam=LAMBDA, k=K_NEIGHBORS, min_games=MIN_GAMES):
        self.X = X.tocsr()
        self.weighting = weighting
        self.w = game_weights(self.X, weighting)
        # indexed players
        self.rows = np.flatnonzero(np.diff(self.X.indptr) >= min_games)
        self.Xi = self.X[self.rows]
        # Σ_{g ∈ B} w(g) for every indexed player
        self.mass = self.Xi @ self.w
        self.lam, self.k = lam, k

    @property
    def label(self):
        return f"w = {self.weighting}, λ = {self.lam}, k = {self.k}, exact search"

    def overlaps(self, games, exclude=None):
        """Indexed players sharing at least one game with `games`
        -> (players, Σ_{g ∈ A∩B} w(g), Σ_{g ∈ A∪B} w(g))."""
        games = np.asarray(games, dtype=np.int64)
        q = np.zeros(self.X.shape[1])
        q[games] = self.w[games]
        inter = self.Xi @ q
        nz = np.flatnonzero(inter > 0)
        players = self.rows[nz]
        if exclude is not None:
            keep = players != exclude
            nz, players = nz[keep], players[keep]
        return players, inter[nz], q.sum() + self.mass[nz] - inter[nz]

    def neighbors(self, games, exclude=None):
        """k most similar indexed players -> (players, similarities, info) (same as SimpleUserUser)."""
        players, inter, union = self.overlaps(games, exclude)
        sim = inter / (union + self.lam)
        top = top_k(sim, self.k)
        return players[top], sim[top], {"candidates": len(players), "skipped_bands": 0}

    def scores(self, games, exclude=None):
        nb, sims, info = self.neighbors(games, exclude)
        return vote_scores(self.X, self.w, nb, sims), info


def top_k(sim, k):
    """Positions of the k largest values of sim (> 0), sorted by decreasing value."""
    top = np.argpartition(-sim, k - 1)[:k] if len(sim) > k else np.arange(len(sim))
    top = top[np.argsort(-sim[top], kind="stable")]
    return top[sim[top] > 0]


def vote_scores(X, w, nb, sims):
    """score(j) = Σ_{v ∈ nb} sim(u, v) · w(j) · 1[v played j], one score per game."""
    if len(nb) == 0:
        return np.zeros(X.shape[1])
    return (X[nb].T @ sims) * w


def top_n(scores, n, exclude):
    """The n games with the highest score (> 0), excluding the games `exclude`."""
    s = np.array(scores, dtype=np.float64)
    s[np.asarray(exclude, dtype=np.int64)] = 0
    top = np.argsort(-s)[:n]
    return top[s[top] > 0]


def recommend_all(model, X, user_ids, names, n, out):
    """Top-n recommendations of every player with at least one played game, written to `out`
    (tab-separated: user_id, rank, game index, game name, score)."""
    import time
    players = np.flatnonzero(np.diff(X.indptr) > 0)
    empty, t0 = 0, time.perf_counter()
    with open(out, "w", encoding="utf-8") as f:
        f.write("user_id\trank\tgame_idx\tgame_name\tscore\n")
        for i, u in enumerate(players, 1):
            games = X.indices[X.indptr[u]:X.indptr[u + 1]]
            scores, _ = model.scores(games, exclude=u)
            recs = top_n(scores, n, games)
            empty += len(recs) == 0
            for rank, g in enumerate(recs, 1):
                f.write(f"{user_ids[u]}\t{rank}\t{g}\t{names[g]}\t{scores[g]:.4f}\n")
            if i % 5000 == 0 or i == len(players):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(players)} players ({el:.0f} s, about {el / i * (len(players) - i):.0f} s left)",
                      flush=True)
    print(f"Recommendations of {len(players)} players written to {out} "
          f"({empty} players without recommendation, {empty / len(players):.1%})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--min-playtime", type=int, default=MIN_PLAYTIME,
                   help="minutes of playtime for a game to count as played (0 = launched at least once)")
    p.add_argument("--games", default=str(GAMES))
    p.add_argument("--n-users", type=int, default=N_USERS, help="number of libraries loaded (0 = all)")
    p.add_argument("--user", help="user_id of the player (default: first player with >= MIN_GAMES games)")
    p.add_argument("--weighting", choices=WEIGHTINGS, default=WEIGHTING)
    p.add_argument("--lam", type=float, default=LAMBDA)
    p.add_argument("-k", type=int, default=K_NEIGHBORS)
    p.add_argument("--max-bucket", type=int, default=MAX_BUCKET, help="0 = no limit")
    p.add_argument("-n", type=int, default=N_RECS, help="number of recommended games")
    p.add_argument("--all", action="store_true",
                   help="recommendations for every loaded player, written to --out instead of printed")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "recommendations.tsv"),
                   help="output file of --all (user_id, rank, game index, game name, score)")
    # Windows console (λ, game names)
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    X, user_ids = load_data(args.data, args.n_users, args.min_playtime)
    names = load_names(args.games)
    model = SimpleUserUser(X, args.weighting, args.lam, args.k, max_bucket=args.max_bucket)
    print(f"{X.shape[0]} players, {X.shape[1]} games; {len(model.lsh.rows)} indexed players; "
          f"LSH {model.lsh.bands} bands x {model.lsh.r} rows (threshold ≈ {model.lsh.threshold:.2f}, without λ)")

    if args.all:
        recommend_all(model, X, user_ids, names, args.n, args.out)
        return

    if args.user is not None:
        match = np.flatnonzero(user_ids == args.user)
        if len(match) == 0:
            raise SystemExit(f"unknown user_id: {args.user}")
        u = int(match[0])
    else:
        u = int(np.flatnonzero(np.diff(X.indptr) >= MIN_GAMES)[0])
    games = X.indices[X.indptr[u]:X.indptr[u + 1]]
    scores, info = model.scores(games, exclude=u)
    recs = top_n(scores, args.n, games)
    print(f"\nPlayer {user_ids[u]} ({len(games)} played games), {model.label}")
    print(f"  {info['candidates']} candidates, {info['skipped_bands']} matching bands skipped (oversized buckets)")
    if len(recs) == 0:
        print("  no recommendation")
    for g in recs:
        print(f"  {scores[g]:7.3f}  {names[g]}")


if __name__ == "__main__":
    main()
