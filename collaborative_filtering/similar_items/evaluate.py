"""Offline evaluation of the LSH user-user model, and the evaluation protocol shared with frequent_itemsets/.

With the same seed, slices, number of players per slice and hidden share, the SAME players and the SAME
hidden games are used for every model evaluated with holdout_split, so their figures are comparable.
  - n players are drawn per slice of library size; a share `hide` of their played games is hidden
    (at least 1) and removed from the data before the model is built;
  - N_RECS games are recommended; a hit = a recommended game that was hidden.

Metrics. For one player: n recommended games, H = set of hidden games, h = number of hits
(recommended games that are in H). Each metric is averaged over the players of a slice.
  normalized hit-rate = h / min(n, |H|)
        share of the games that could be found with n recommendations that were found.
        Between 0 and 1 for every library size; equal to the hit-rate when 1 game is hidden;
        rewards several good games for large libraries. Main metric (± 95% CI).
  hit-rate    = 1 if h > 0, else 0
        share of players with at least one good recommendation (1 good game or 6 count the same).
  precision@n = h / n
        share of the recommendations that are good; at most |H| / n (0.1 when 1 game is hidden).
  recall@n    = h / |H|
        share of the hidden games that are found; at most n / |H| (0.5 when 20 games are hidden).
  diversity   = number of distinct games recommended to the players of the slice.
  no reco     = share of players with no recommendation at all, split by cause:
  no band      : no band of the player matches any indexed player
  big buckets  : some bands match, but only in buckets larger than max_bucket (skipped)
  nothing new  : neighbors found, but they played nothing the player has not already played

Usage: python collaborative_filtering/similar_items/evaluate.py --n-users 0
       python collaborative_filtering/similar_items/evaluate.py --n-users 0 --weighting count idf --max-bucket 5000 0
       python collaborative_filtering/similar_items/evaluate.py --n-users 0 --lam 0 5 7.5 10 -k 30
A results sheet is written to similar_items/reports/evaluate.md (--report to change it).
"""
import argparse
import csv
import itertools
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from model import (BANDS, K_NEIGHBORS, LAMBDA, MAX_BUCKET, MIN_GAMES, N_HASHES, N_RECS, DATA, MIN_PLAYTIME, WEIGHTINGS,
                   SimpleUserUser, load_data, top_n)

HERE = Path(__file__).resolve().parent
DEFAULT_SLICES = ["2-4", "5-9", "10-19", "20-49", "50-"]
CAUSES = ("no band", "big buckets", "nothing new")


def parse_slice(text):
    """'5-9' -> (5, 9); '50-' -> (50, None)."""
    lo, hi = text.split("-")
    return int(lo), (int(hi) if hi else None)


def holdout_split(X, slices, n_per_slice, hide, seed, exclude=None):
    """Draws n_per_slice players per slice and hides a share `hide` of their played games.
    Players in `exclude` are never drawn.
    Returns (training matrix, {slice: players}, {player: set of hidden games})."""
    rng = np.random.default_rng(seed)
    sizes = np.diff(X.indptr)
    samples = {}
    for name in slices:
        lo, hi = parse_slice(name)
        mask = (sizes >= max(lo, 2)) & (sizes <= (hi if hi is not None else sizes.max()))
        if exclude is not None:
            mask[np.asarray(exclude, dtype=np.int64)] = False
        eligible = np.flatnonzero(mask)
        if len(eligible) == 0:
            print(f"(slice {name} skipped: no player in the loaded data)")
            continue
        samples[name] = rng.choice(eligible, size=min(n_per_slice, len(eligible)), replace=False)

    drop = np.zeros(X.nnz, dtype=bool)
    hidden = {}
    for users in samples.values():
        for u in users:
            n_hide = max(1, int(hide * sizes[u]))
            idx = X.indptr[u] + rng.permutation(sizes[u])[:n_hide]
            drop[idx] = True
            hidden[u] = set(X.indices[idx].tolist())
    keep = ~drop
    kept_per_row = np.add.reduceat(keep, X.indptr[:-1]) * (sizes > 0)
    indptr = np.concatenate([[0], np.cumsum(kept_per_row)])
    train = sp.csr_matrix((X.data[keep], X.indices[keep], indptr), shape=X.shape)
    return train, samples, hidden


def validation_split(X, slices, n_per_slice, hide, seed, test_users=500, test_seed=0):
    """Hold-out split for TUNING: same protocol, but the players are drawn (with `seed`) among those
    that are NOT in the test split (test_users per slice, test_seed: the defaults of this script).
    The parameters are chosen on these players; the final figures are measured on the test split."""
    _, test_samples, _ = holdout_split(X, slices, test_users, hide, test_seed)
    test_players = np.concatenate(list(test_samples.values()))
    return holdout_split(X, slices, n_per_slice, hide, seed, exclude=test_players)


def evaluate(model, train, samples, hidden, n):
    """Metrics of `model` for each slice -> {slice: dict of metrics}."""
    results = {}
    for name, users in samples.items():
        hit, nrec, prec, rec = [], [], [], []
        causes = dict.fromkeys(CAUSES, 0)
        recommended = set()
        for u in users:
            visible = train.indices[train.indptr[u]:train.indptr[u + 1]]
            scores, info = model.scores(visible, exclude=u)
            recs = top_n(scores, n, visible)
            # h: number of hits = recommended games that were hidden
            h = len(hidden[u].intersection(recs.tolist()))
            # hit-rate: at least one hit
            hit.append(float(h > 0))
            # normalized hit-rate: hits / maximum number of hits possible with n recommendations
            nrec.append(h / min(n, len(hidden[u])))
            # precision@n: share of the n recommendations that are hits
            prec.append(h / n)
            # recall@n: share of the hidden games that are found
            rec.append(h / len(hidden[u]))
            recommended.update(recs.tolist())
            if len(recs) == 0:
                if info["candidates"] > 0:
                    causes["nothing new"] += 1
                elif info["skipped_bands"] > 0:
                    causes["big buckets"] += 1
                else:
                    causes["no band"] += 1
        m = len(users)
        hit, nrec = np.array(hit), np.array(nrec)
        # slice averages; ± = half-width of the 95% confidence interval (normal approximation)
        results[name] = {"players": m, "hit_rate": hit.mean(),
                         "hit_ci": 1.96 * hit.std(ddof=1) / np.sqrt(m) if m > 1 else 0.0,
                         "nrecall": nrec.mean(),
                         "nrecall_ci": 1.96 * nrec.std(ddof=1) / np.sqrt(m) if m > 1 else 0.0,
                         "precision": np.mean(prec), "recall": np.mean(rec),
                         "no_reco": sum(causes.values()) / m,
                         **{c: causes[c] / m for c in CAUSES},
                         "diversity": len(recommended)}
    return results


def print_table(rows, n):
    for name in rows[0][1]:
        print(f"\nSlice {name} played games ({rows[0][1][name]['players']} players)")
        print(f"  {'configuration':<50} {'norm. hit-rate':>15} {'hit-rate':>15} {'prec@' + str(n):>8} "
              f"{'rec@' + str(n):>7} {'no reco':>8} {'no band':>8} {'big bkt':>8} {'nothing':>8} {'divers.':>8}")
        for label, res, _ in rows:
            r = res[name]
            print(f"  {label:<50} {r['nrecall']:>8.3f} ± {r['nrecall_ci']:.3f} "
                  f"{r['hit_rate']:>8.3f} ± {r['hit_ci']:.3f} {r['precision']:>8.3f} "
                  f"{r['recall']:>7.3f} {r['no_reco']:>8.1%} {r['no band']:>8.1%} {r['big buckets']:>8.1%} "
                  f"{r['nothing new']:>8.1%} {r['diversity']:>8}")


def write_report(path, args, samples, rows, build_info):
    L = ["# LSH user-user model (buckets without λ): offline evaluation", "",
         f"Generated on {datetime.now():%Y-%m-%d %H:%M}.", "", "## Setup", "",
         f"- data: {args.data} ({'all players' if args.n_users == 0 else f'first {args.n_users} players'}); a game counts as played from {args.min_playtime} min (and > 0)",
         "- players evaluated per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()),
         f"- {args.hide:.0%} of each evaluated player's played games are hidden (at least 1) and removed "
         "from the data before the model is built (seed "
         f"{args.seed})",
         f"- {args.n} recommendations per player; a hit = a recommended game that was hidden; normalized "
         f"hit-rate = hits / min({args.n}, number of hidden games)",
         f"- LSH: {args.hashes} hashes, {args.bands} bands; indexed players: at least {args.min_games} games",
         *[f"- index built with w = {wt}: {info}" for wt, info in build_info.items()], "",
         "## Metrics", "",
         f"For one player: n = {args.n} recommended games, H = hidden games, h = hits (recommended games "
         "that are in H). Each metric is averaged over the players of the slice; ± = 95% confidence interval.", "",
         "- **normalized hit-rate** = h / min(n, |H|): share of the games that could be found with n "
         "recommendations that were found (0 to 1 for every library size; = hit-rate when 1 game is hidden)",
         "- **hit-rate** = 1 if h > 0: share of players with at least one good recommendation",
         f"- **precision@{args.n}** = h / n: share of the recommendations that are good "
         "(at most |H| / n for small libraries)",
         f"- **recall@{args.n}** = h / |H|: share of the hidden games that are found "
         "(at most n / |H| for large libraries)",
         "- **diversity** = number of distinct games recommended to the players of the slice", "",
         "No reco is split by cause: *no band* = no band matches any indexed player; *big buckets* = "
         "the only matching bands fall into buckets larger than max bucket (skipped); *nothing new* = "
         "neighbors found, but they played nothing new for the player.", ""]
    for name in rows[0][1]:
        L += [f"## Slice {name} played games ({rows[0][1][name]['players']} players)", "",
              f"| configuration | normalized hit-rate | hit-rate | precision@{args.n} | recall@{args.n} | no reco "
              "| no band | big buckets | nothing new | diversity | time (s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, res, sec in rows:
            r = res[name]
            L.append(f"| {label} | {r['nrecall']:.3f} ± {r['nrecall_ci']:.3f} "
                     f"| {r['hit_rate']:.3f} ± {r['hit_ci']:.3f} | {r['precision']:.3f} "
                     f"| {r['recall']:.3f} | {r['no_reco']:.1%} | {r['no band']:.1%} | {r['big buckets']:.1%} "
                     f"| {r['nothing new']:.1%} | {r['diversity']} | {sec:.0f} |")
        L.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nResults sheet written to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--min-playtime", type=int, default=MIN_PLAYTIME,
                   help="minutes of playtime for a game to count as played (0 = launched at least once)")
    p.add_argument("--n-users", type=int, default=100, help="number of libraries loaded (0 = all)")
    p.add_argument("--weighting", nargs="+", choices=WEIGHTINGS, default=list(WEIGHTINGS))
    p.add_argument("--lam", type=float, nargs="+", default=[LAMBDA])
    p.add_argument("-k", type=int, nargs="+", default=[K_NEIGHBORS])
    p.add_argument("--max-bucket", type=int, nargs="+", default=[MAX_BUCKET], help="0 = no limit")
    p.add_argument("--hashes", type=int, default=N_HASHES)
    p.add_argument("--bands", type=int, default=BANDS)
    p.add_argument("--min-games", type=int, default=MIN_GAMES)
    p.add_argument("-n", type=int, default=N_RECS, help="number of recommended games")
    p.add_argument("--slices", nargs="+", default=DEFAULT_SLICES)
    p.add_argument("--eval-users", type=int, default=500, help="players evaluated per slice")
    p.add_argument("--hide", type=float, default=0.2, help="share of played games that are hidden")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", default=str(HERE / "reports" / "evaluate.md"), help="Markdown results sheet")
    p.add_argument("--csv", help="save the results to this CSV file")
    # Windows console (λ)
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    X, _ = load_data(args.data, args.n_users, args.min_playtime)
    print(f"{X.shape[0]} players, {X.shape[1]} games, {X.nnz} (player, played game) pairs")
    train, samples, hidden = holdout_split(X, args.slices, args.eval_users, args.hide, args.seed)
    print("Players evaluated per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items())
          + f" ({args.hide:.0%} of their games hidden)\n")

    rows, build_info = [], {}
    for weighting in args.weighting:
        t = time.perf_counter()
        model = SimpleUserUser(train, weighting, n_hashes=args.hashes, bands=args.bands,
                               min_games=args.min_games, seed=args.seed)
        sizes = model.lsh.bucket_sizes()
        build_info[weighting] = (f"{len(model.lsh.rows)} indexed players, {time.perf_counter() - t:.0f} s; "
                                 f"largest bucket {sizes.max()}, buckets > 5000: {np.sum(sizes > 5000)}")
        print(f"index (w = {weighting}): {build_info[weighting]}", flush=True)
        for lam, k, cap in itertools.product(args.lam, args.k, args.max_bucket):
            model.lam, model.k, model.max_bucket = lam, k, cap
            t = time.perf_counter()
            res = evaluate(model, train, samples, hidden, args.n)
            rows.append((model.label, res, time.perf_counter() - t))
            print(f"evaluated: {model.label} ({rows[-1][2]:.0f} s)", flush=True)

    print_table(rows, args.n)
    write_report(args.report, args, samples, rows, build_info)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["configuration", "slice", "players", "normalized_hit_rate", "hit_rate", f"precision@{args.n}",
                        f"recall@{args.n}", "no_reco", *CAUSES, "diversity"])
            for label, res, _ in rows:
                for name, r in res.items():
                    w.writerow([label, name, r["players"], f"{r['nrecall']:.4f}", f"{r['hit_rate']:.4f}",
                                f"{r['precision']:.4f}",
                                f"{r['recall']:.4f}", f"{r['no_reco']:.4f}", *(f"{r[c]:.4f}" for c in CAUSES),
                                r["diversity"]])
        print(f"Results saved to {args.csv}")


if __name__ == "__main__":
    main()
