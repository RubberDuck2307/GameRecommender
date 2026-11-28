"""Comparison of the collaborative-filtering recommenders of this folder, on the same players and hidden games.

Methods (each with the tuned default parameters of its folder):
  most popular      : the 10 most played games that the player has not played (baseline)
  similar items (LSH user-user)        : similar_items/ (user-based: neighbors found with weighted MinHash + LSH)
  frequent itemsets (association rules): frequent_itemsets/ (A-Priori rules A -> b, ranked by
                                         conf^alpha * lift^(1 - alpha))

Protocol: the shared one (similar_items/evaluate.py, holdout_split). Test split (seed 0), 500 players per slice
of library size; 20% of their played games are hidden and removed from the data before the models are built.
Data: the cleaned data shared by both models (collaborative_filtering/data/steam_played.npz, written by
data_preparation/prepare_data.py).

Metrics (the same as frequent_itemsets/evaluate.py). For one player: n recommended games, H = hidden games,
h = hits. Each metric is averaged over the players of a slice; "mean" = unweighted mean over the slices.
  normalized hit-rate = h / min(n, |H|)    hit-rate = 1 if h > 0    precision@n = h / n    recall@n = h / |H|
  NDCG@n              = Σ_i hit_i / log2(i + 1) over the ranks i, divided by its best possible value
  no reco             = share of players with no recommendation at all
  diversity           = number of distinct games recommended to the players of the slice
  mean popularity     = mean share of players who played the recommended games (lower = less mainstream)
The methods are evaluated on the same players, so they are also compared player by player: the paired
difference of normalized hit-rate and NDCG@n between two methods, with its 95% confidence interval.

Usage: python collaborative_filtering/compare.py
       python collaborative_filtering/compare.py --eval-users 200        (faster, less precise)
Results: collaborative_filtering/reports/compare.md and compare.csv.
"""
import argparse
import csv
import itertools
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# frequent_itemsets.evaluate also loads the LSH user-user model and the shared protocol of similar_items/ (lsh)
from data_preparation.dataset import DATA  # noqa: E402
from frequent_itemsets.evaluate import lsh  # noqa: E402
from frequent_itemsets.model import N_RECS, PopularRecommender, RulesRecommender  # noqa: E402

# names of the methods in the reports (the folder of each model, then its method)
SIMILAR_ITEMS = "similar items (LSH user-user)"
FREQUENT_ITEMSETS = "frequent itemsets (association rules)"
METRICS = ["nrecall", "hit_rate", "precision", "recall", "ndcg", "no_reco", "diversity", "popularity"]
LABELS = {"nrecall": "normalized hit-rate", "hit_rate": "hit-rate", "precision": "precision@n",
          "recall": "recall@n", "ndcg": "NDCG@n", "no_reco": "no reco", "diversity": "diversity",
          "popularity": "mean popularity"}
# metrics compared player by player
PAIRED = ["nrecall", "ndcg"]


def per_player(model, train, users, hidden, pop, n):
    """Metrics of `model` for every player of `users` -> {metric: array (one value per player)},
    the set of recommended games and the popularities of the recommended games."""
    disc = 1 / np.log2(np.arange(2, n + 2))
    out = {k: np.zeros(len(users)) for k in ["nrecall", "hit_rate", "precision", "recall", "ndcg", "no_reco"]}
    recommended, pops = set(), []
    for i, u in enumerate(users):
        visible = train.indices[train.indptr[u]:train.indptr[u + 1]]
        H = hidden[u]
        scores, _ = model.scores(visible, exclude=u)
        recs = lsh.top_n(scores, n, visible)
        # hits[i] = 1 if the game at rank i was hidden
        hits = np.array([g in H for g in recs.tolist()], dtype=float)
        h = hits.sum()
        out["nrecall"][i] = h / min(n, len(H))
        out["hit_rate"][i] = h > 0
        out["precision"][i] = h / n
        out["recall"][i] = h / len(H)
        out["ndcg"][i] = (hits * disc[:len(hits)]).sum() / disc[:min(n, len(H))].sum()
        out["no_reco"][i] = len(recs) == 0
        recommended.update(recs.tolist())
        pops.extend(pop[recs].tolist())
    return out, recommended, pops


def evaluate(model, train, samples, hidden, pop, n):
    """{slice: {"players": m, metric: value, "arrays": per-player arrays}} plus "mean" (unweighted over slices)."""
    res = {}
    for name, users in samples.items():
        arrays, recommended, pops = per_player(model, train, users, hidden, pop, n)
        m = len(users)
        r = {"players": m, "arrays": arrays, "diversity": len(recommended),
             "popularity": float(np.mean(pops)) if pops else np.nan}
        for k, v in arrays.items():
            r[k] = float(v.mean())
        r["nrecall_ci"] = 1.96 * arrays["nrecall"].std(ddof=1) / np.sqrt(m) if m > 1 else 0.0
        res[name] = r
    slices = list(samples)
    res["mean"] = {k: float(np.mean([res[s][k] for s in slices])) for k in METRICS}
    res["mean"]["players"] = sum(res[s]["players"] for s in slices)
    # 95% CI of the mean over the slices: the slices are independent samples
    res["mean"]["nrecall_ci"] = 1.96 * np.sqrt(sum((res[s]["arrays"]["nrecall"].var(ddof=1) / res[s]["players"])
                                                   for s in slices)) / len(slices)
    return res


def paired(a, b, slices, metric):
    """Difference a - b of `metric`, player by player -> {slice: (mean, CI half-width)} plus "mean"."""
    out, var = {}, 0.0
    for s in slices:
        d = a[s]["arrays"][metric] - b[s]["arrays"][metric]
        v = d.var(ddof=1) / len(d) if len(d) > 1 else 0.0
        out[s] = (float(d.mean()), 1.96 * np.sqrt(v))
        var += v
    out["mean"] = (float(np.mean([out[s][0] for s in slices])), 1.96 * np.sqrt(var) / len(slices))
    return out


def write_report(path, args, samples, results, info):
    slices = list(samples)
    n = args.n
    L = ["# Collaborative filtering: comparison of the recommenders", "",
         f"Generated on {datetime.now():%Y-%m-%d %H:%M}.", "", "## Setup", "",
         f"- data: {Path(args.data).name} (cleaned played games, the same for every method)",
         "- test players per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items())
         + f" (seed {args.seed}); {args.hide:.0%} of their played games hidden and removed before the models are built",
         f"- {n} recommendations per player; a hit = a recommended game that was hidden",
         *[f"- {label}: {txt}" for label, txt in info.items() if not label.startswith("_")], "",
         "## Metrics", "",
         f"For one player: n = {n} recommended games, H = hidden games, h = hits. Each metric is averaged over the "
         "players of the slice; *mean* = unweighted mean over the slices; ± = 95% confidence interval.", "",
         "- **normalized hit-rate** = h / min(n, |H|); **hit-rate** = 1 if h > 0",
         f"- **precision@{n}** = h / n; **recall@{n}** = h / |H|",
         f"- **NDCG@{n}** = Σ_i hit_i / log2(i + 1), divided by its best possible value (hits at the top count more)",
         "- **diversity** = number of distinct games recommended to the players of the slice",
         "- **mean popularity** = mean share of players who played the recommended games (lower = less mainstream)", ""]
    for name in [*slices, "mean"]:
        title = "Mean over the slices" if name == "mean" else f"Slice {name} played games"
        L += [f"## {title} ({results[next(iter(results))][name]['players']} players)", "",
              f"| method | normalized hit-rate | hit-rate | precision@{n} | recall@{n} | NDCG@{n} | no reco "
              "| diversity | mean popularity | time (s) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for label, res in results.items():
            r = res[name]
            L.append(f"| {label} | {r['nrecall']:.3f} ± {r['nrecall_ci']:.3f} | {r['hit_rate']:.3f} | {r['precision']:.3f} "
                     f"| {r['recall']:.3f} | {r['ndcg']:.3f} | {r['no_reco']:.1%} | {r['diversity']:.0f} "
                     f"| {r['popularity']:.3f} | {info.get('_time_' + label, 0):.0f} |")
        L.append("")
    L += ["## Paired differences (same players)", "",
          "Difference A - B, player by player, with its 95% confidence interval. If the interval contains 0, "
          "the two methods are not significantly different.", ""]
    for metric in PAIRED:
        L += [f"### {LABELS[metric].replace('@n', f'@{n}')}", "",
              "| A - B | " + " | ".join(slices) + " | mean |", "|---|" + "---|" * (len(slices) + 1)]
        # A = the more elaborate method, B = the simpler one (results is ordered from the simplest)
        for a, b in itertools.combinations(list(results)[::-1], 2):
            d = paired(results[a], results[b], slices, metric)
            cells = []
            for s in [*slices, "mean"]:
                mu, h = d[s]
                mark = "" if abs(mu) <= h else " *"
                cells.append(f"{mu:+.3f} [{mu - h:+.3f}, {mu + h:+.3f}]{mark}")
            L.append(f"| {a} - {b} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("\\* significant (the 95% confidence interval does not contain 0).")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nResults sheet written to {path}")


def write_csv(path, samples, results):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "slice", "players", *METRICS, "nrecall_ci"])
        for label, res in results.items():
            for name in [*samples, "mean"]:
                r = res[name]
                w.writerow([label, name, r["players"], *(f"{r[k]:.4f}" for k in METRICS), f"{r['nrecall_ci']:.4f}"])
    print(f"Results saved to {path}")


def write_paired_csv(path, samples, results):
    """Paired differences A - B (same players) of PAIRED metrics: one row per metric, pair and slice."""
    slices = list(samples)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "A", "B", "slice", "difference", "ci_low", "ci_high"])
        for metric in PAIRED:
            # A = the more elaborate method, B = the simpler one (results is ordered from the simplest)
            for a, b in itertools.combinations(list(results)[::-1], 2):
                d = paired(results[a], results[b], slices, metric)
                for s in [*slices, "mean"]:
                    mu, h = d[s]
                    w.writerow([metric, a, b, s, f"{mu:.4f}", f"{mu - h:.4f}", f"{mu + h:.4f}"])
    print(f"Paired differences saved to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DATA), help="cleaned data (players x played games)")
    p.add_argument("-n", type=int, default=N_RECS, help="number of recommended games")
    p.add_argument("--slices", nargs="+", default=lsh.DEFAULT_SLICES)
    p.add_argument("--eval-users", type=int, default=500, help="test players per slice")
    p.add_argument("--hide", type=float, default=0.2, help="share of played games that are hidden")
    p.add_argument("--seed", type=int, default=0, help="seed of the test split (the tuning used 1)")
    p.add_argument("--report", default=str(HERE / "reports" / "compare.md"), help="Markdown results sheet")
    p.add_argument("--csv", default=str(HERE / "reports" / "compare.csv"), help="CSV results file")
    # Windows console (λ, α)
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    X, _ = lsh.load_data(args.data, 0)
    print(f"{X.shape[0]} players, {X.shape[1]} games, {X.nnz} (player, played game) pairs")
    train, samples, hidden = lsh.holdout_split(X, args.slices, args.eval_users, args.hide, args.seed)
    print("Test players per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()) + "\n")

    popular = PopularRecommender(train)
    info, models = {}, {"most popular": popular}
    t = time.perf_counter()
    models[FREQUENT_ITEMSETS] = RulesRecommender(train, verbose=False)
    ar = models[FREQUENT_ITEMSETS]
    info[FREQUENT_ITEMSETS] = (f"{ar.label}, min confidence {ar.min_conf}, min lift {ar.min_lift}, itemsets up to "
                                 f"{ar.max_k} games: {len(ar.rules):,} rules (mined in {time.perf_counter() - t:.0f} s)")
    t = time.perf_counter()
    models[SIMILAR_ITEMS] = lsh.SimpleUserUser(train)
    uu = models[SIMILAR_ITEMS]
    info[SIMILAR_ITEMS] = (f"{uu.label}, {uu.lsh.n_hashes} hashes in {uu.lsh.bands} bands "
                             f"(built in {time.perf_counter() - t:.0f} s)")

    results = {}
    for label, model in models.items():
        t = time.perf_counter()
        results[label] = evaluate(model, train, samples, hidden, popular.pop, args.n)
        info["_time_" + label] = time.perf_counter() - t
        r = results[label]["mean"]
        print(f"evaluated {label} ({info['_time_' + label]:.0f} s): normalized hit-rate {r['nrecall']:.3f}, "
              f"NDCG@{args.n} {r['ndcg']:.3f}, diversity {r['diversity']:.0f}", flush=True)

    write_report(args.report, args, samples, results, info)
    write_csv(args.csv, samples, results)
    write_paired_csv(str(Path(args.csv).with_name(Path(args.csv).stem + "_paired.csv")), samples, results)


if __name__ == "__main__":
    main()
