"""Association-rule recommender (frequent itemsets, A-Priori).

Same interface as the LSH user-user model (SimpleUserUser in similar_items/model.py), so both are evaluated
with the same code: model.scores(games, exclude=None) -> (one score per game, info dict).
Games are integer indices (columns of a CSR players x games matrix, as written by data_preparation/prepare_data.py).

Pipeline (explained step by step in frequent_itemsets.ipynb):
  1. A-Priori (own implementation): pass 1 = single games, pass 2 = pairs with the triangular-matrix method,
     pass k >= 3 = candidates from L_{k-1} (join + prune), counted with one bit-vector per game.
  2. Rules A -> b with a single consequent, kept if confidence >= min_conf and lift >= min_lift.
  3. For a player, a rule fires if the player owns all of A and not b. A game gets the best score over its fired
     rules, score = conf^alpha * lift^(1-alpha) = conf / support(b)^(1-alpha)
     (alpha = 1: confidence, alpha = 0: lift). alpha = "interest" uses conf - support(b) (Week 5, slide 23).
  4. fill=True: games without a fired rule get a tiny popularity score, so the list is completed with popular
     games (rule games always come first). fill=False: only rule games are recommended.

Usage: python collaborative_filtering/frequent_itemsets/model.py                       (first player with >= 3 games, with explanations)
       python collaborative_filtering/frequent_itemsets/model.py --user 76561197970982479 --alpha 0.8
"""
import argparse
import collections
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---- parameters ---------------------------------------------------------------
# an itemset must appear in at least MIN_SUPPORT of the (non-empty) baskets
MIN_SUPPORT = 0.02
# keep rules where at least MIN_CONF of the antecedent owners also own the consequent
MIN_CONF = 0.20
# keep rules that make the consequent at least MIN_LIFT times more likely
MIN_LIFT = 1.5
# largest itemset size mined (antecedents of at most MAX_K - 1 games)
MAX_K = 4
# score = conf^alpha * lift^(1-alpha); chosen on the validation players (tune.py: 0.8)
ALPHA = 0.8
# number of recommended games
N_RECS = 10

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def apriori(baskets, min_support=MIN_SUPPORT, max_k=MAX_K, verbose=True):
    """baskets: list of integer arrays (or sets). Returns {frozenset(games): support} of all frequent itemsets."""
    n = len(baskets)
    minc = int(np.ceil(min_support * n))
    t0 = time.time()

    # ---------- pass 1: single games ----------
    c1 = collections.Counter(int(a) for b in baskets for a in b)
    L1 = sorted(a for a, c in c1.items() if c >= minc)
    idx = {a: i for i, a in enumerate(L1)}
    m = len(L1)
    freq = {frozenset([a]): c1[a] / n for a in L1}

    # ---------- pass 2: pairs, triangular matrix ----------
    tri = np.zeros(m * (m - 1) // 2, dtype=np.int64)
    offset = lambda i, j: i * (2 * m - i - 1) // 2 + (j - i - 1)
    filtered = []
    for b in baskets:
        ii = np.array(sorted(idx[int(a)] for a in b if int(a) in idx), dtype=np.int64)
        filtered.append(ii)
        if len(ii) >= 2:
            r, c = np.triu_indices(len(ii), 1)
            np.add.at(tri, offset(ii[r], ii[c]), 1)
    I, J = np.triu_indices(m, 1)
    keep = tri >= minc
    Lk = [(int(i), int(j)) for i, j in zip(I[keep], J[keep])]
    for (i, j), c in zip(Lk, tri[keep]):
        freq[frozenset([L1[i], L1[j]])] = c / n

    # ---------- passes k >= 3: bit-vectors ----------
    bits = np.zeros((m, n), dtype=bool)
    for u, ii in enumerate(filtered):
        bits[ii, u] = True
    bits = np.packbits(bits, axis=1)
    k = 3
    while Lk and k <= max_k:
        prev = set(Lk)
        by_prefix = collections.defaultdict(list)
        for s in Lk:
            by_prefix[s[:-1]].append(s[-1])
        groups = collections.defaultdict(list)
        for prefix, lasts in by_prefix.items():
            for x, y in itertools.combinations(sorted(lasts), 2):
                cand = prefix + (x, y)
                if all(cand[:p] + cand[p + 1:] in prev for p in range(k - 2)):     # prune step
                    groups[cand[:-1]].append(cand[-1])
        counted = []
        for prefix, lasts in groups.items():
            pv = np.bitwise_and.reduce(bits[list(prefix)], axis=0)
            cnt = POPCOUNT[np.bitwise_and(bits[lasts], pv)].sum(axis=1)
            for last, c in zip(lasts, cnt):
                if c >= minc:
                    counted.append(prefix + (last,))
                    freq[frozenset(L1[i] for i in prefix + (last,))] = c / n
        Lk = sorted(counted)
        k += 1
    if verbose:
        sizes = collections.Counter(len(s) for s in freq)
        print(f"  A-Priori: {n:,} baskets, {m} frequent games, itemsets by size {dict(sorted(sizes.items()))}, "
              f"{time.time() - t0:.0f}s")
    return freq


def make_rules(freq, min_conf=MIN_CONF, min_lift=MIN_LIFT):
    """Single-consequent rules A -> b from the frequent itemsets."""
    out = []
    for I, sI in freq.items():
        if len(I) < 2:
            continue
        for b in I:
            A = I - {b}
            conf = sI / freq[A]
            sup_b = freq[frozenset([b])]
            lift = conf / sup_b
            if conf >= min_conf and lift >= min_lift:
                out.append((A, b, sI, conf, lift, conf - sup_b))
    return pd.DataFrame(out, columns=["antecedent", "consequent", "support", "confidence", "lift", "interest"])


class RulesRecommender:
    """Association-rule recommender built on the players of a CSR matrix X (players x games).
    alpha and fill are plain attributes: they can be changed without mining again."""

    def __init__(self, X, min_support=MIN_SUPPORT, min_conf=MIN_CONF, min_lift=MIN_LIFT, max_k=MAX_K,
                 alpha=ALPHA, fill=True, verbose=True):
        X = X.tocsr()
        self.n_games = X.shape[1]
        baskets = [X.indices[X.indptr[u]:X.indptr[u + 1]] for u in range(X.shape[0])
                   if X.indptr[u + 1] > X.indptr[u]]                 # players with at least one game
        self.n_baskets = len(baskets)
        # popularity = share of (non-empty) baskets that contain the game
        self.pop = np.bincount(X.indices, minlength=self.n_games) / self.n_baskets
        self.min_support, self.min_conf, self.min_lift, self.max_k = min_support, min_conf, min_lift, max_k
        self.rules = make_rules(apriori(baskets, min_support, max_k, verbose), min_conf, min_lift)
        if verbose:
            print(f"  {len(self.rules):,} rules (conf >= {min_conf}, lift >= {min_lift})")
        self.alpha, self.fill = alpha, fill
        self._cache = (None, None)
        self._build_arrays()

    @property
    def label(self):
        a = "interest" if self.alpha == "interest" else f"α = {self.alpha}"
        return f"rules, {a}, min support = {self.min_support}" + ("" if self.fill else ", no fill")

    def _build_arrays(self):
        R = self.rules
        games = sorted(set(R.consequent) | {a for A in R.antecedent for a in A}, key=lambda g: -self.pop[g])
        self.rule_games = np.array(games, dtype=np.int64)
        pos = np.full(self.n_games + 1, len(games), dtype=np.int64)  # games outside the rules -> PAD slot
        pos[self.rule_games] = np.arange(len(games))
        self.pos, self.PAD = pos, len(games)
        R = R.assign(cpos=pos[R.consequent.to_numpy()]).sort_values("cpos", kind="stable").reset_index(drop=True)
        self.ANT = np.full((len(R), int(R.antecedent.apply(len).max())), self.PAD)
        for i, A in enumerate(R.antecedent):
            self.ANT[i, :len(A)] = pos[list(A)]
        self.CONS = R.cpos.to_numpy()
        self.SEG = np.flatnonzero(np.r_[True, self.CONS[1:] != self.CONS[:-1]])
        self.SEG_GAME = self.rule_games[self.CONS[self.SEG]]
        self.CONF, self.INTEREST = R.confidence.to_numpy(), R.interest.to_numpy()
        self.SUPB = R.confidence.to_numpy() / R.lift.to_numpy()
        self.R = R

    def rule_score(self, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        if alpha == "interest":
            return self.INTEREST
        return self.CONF / self.SUPB ** (1 - alpha)

    def fired(self, games):
        """Boolean mask of the rules that fire for a player owning `games`.
        The last result is cached, so several scores (alphas) for the same player cost one rule match."""
        games = np.asarray(games, dtype=np.int64)
        key = games.tobytes()
        if self._cache[0] == key:
            return self._cache[1]
        owned = np.zeros(self.PAD + 1, dtype=bool)
        owned[self.PAD] = True
        p = self.pos[games]
        owned[p[p < self.PAD]] = True
        f = owned[self.ANT].all(axis=1) & ~owned[self.CONS]
        self._cache = (key, f)
        return f

    def scores(self, games, exclude=None, alpha=None):
        """One score per game (same interface as the LSH model). `exclude` (the player's row) is not needed:
        rules are global. Rule games get their best fired-rule score (>= 0.2); with fill, every other game gets
        a tiny popularity score so that popular games complete the list."""
        fired = self.fired(games)
        best = np.maximum.reduceat(np.where(fired, self.rule_score(alpha), 0.0), self.SEG)
        s = np.zeros(self.n_games)
        s[self.SEG_GAME] = best
        has_rule = s > 0
        s = s + 1e-6 * self.pop                      # tie-break by popularity / popular fill
        if not self.fill:
            s[~has_rule] = 0
        return s, {"candidates": int(fired.sum()), "skipped_bands": 0, "rule_games": int(has_rule.sum())}

    def explain(self, games, n=N_RECS, alpha=None):
        """Top-n rule recommendations with the rule that gave each score: [(game, antecedent games, score)]."""
        fired = self.fired(games)
        masked = np.where(fired, self.rule_score(alpha), -np.inf)
        best = np.maximum.reduceat(masked, self.SEG)
        ok = np.flatnonzero(np.isfinite(best))
        out = []
        for s in ok[np.argsort(-best[ok], kind="stable")][:n]:
            lo, hi = self.SEG[s], (self.SEG[s + 1] if s + 1 < len(self.SEG) else len(self.CONS))
            j = lo + int(np.argmax(masked[lo:hi]))
            out.append((int(self.SEG_GAME[s]), sorted(self.R.antecedent[j]), float(masked[j])))
        return out


class PopularRecommender:
    """Baseline: the most popular games (share of non-empty baskets) the player has not played."""

    def __init__(self, X):
        X = X.tocsr()
        n = int((np.diff(X.indptr) > 0).sum())
        self.pop = np.bincount(X.indices, minlength=X.shape[1]) / n
        self.label = "most popular"

    def scores(self, games, exclude=None):
        return self.pop.copy(), {"candidates": 0, "skipped_bands": 0}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from frequent_itemsets.evaluate import CLEAN_DATA, GAMES, lsh
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(CLEAN_DATA))
    p.add_argument("--user", help="user_id of the player (default: first player with >= 3 played games)")
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--min-support", type=float, default=MIN_SUPPORT)
    p.add_argument("-n", type=int, default=N_RECS, help="number of recommended games")
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    X, user_ids = lsh.load_data(args.data, 0)
    names = lsh.load_names(GAMES)
    model = RulesRecommender(X, args.min_support, alpha=args.alpha)
    u = int(np.flatnonzero(user_ids == args.user)[0]) if args.user else int(np.flatnonzero(np.diff(X.indptr) >= 3)[0])
    games = X.indices[X.indptr[u]:X.indptr[u + 1]]
    print(f"\nPlayer {user_ids[u]} ({len(games)} played games): " + ", ".join(names[g] for g in games[:10])
          + (" ..." if len(games) > 10 else ""))
    recs = model.explain(games, args.n)
    if not recs:
        print("  no rule fires for this player")
    for g, A, s in recs:
        print(f"  {s:6.3f}  {names[g]:45s} because you played " + " + ".join(names[a] for a in A))


if __name__ == "__main__":
    main()
