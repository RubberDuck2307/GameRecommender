"""Step 1 of the tuning: model parameters of the LSH user-user model
(weighting w, λ, k, MIN_GAMES), judged on the quality of the recommendations.

  - Search: EXACT neighbors (brute force, no LSH), so that the approximation of the buckets
    does not influence the choice. The LSH parameters are tuned afterwards (tune_lsh.py).
  - Players: a VALIDATION split, drawn among players that are not in the test split of
    evaluate.py. The final figures must then be measured with evaluate.py (test split).
  - Grid: every combination of --weighting, --min-games, --lam and -k. The overlaps of a player
    (Σ w shared and Σ w union with every indexed player) do not depend on λ nor k: they are
    computed once per player, and all (λ, k) are derived from them.

Metrics per player (n recommendations, H hidden games, h hits):
  nrecall   : normalized hit-rate h / min(n, |H|): share of the games that could be found with n
              recommendations that were found. Between 0 and 1 for every library size; equal to
              the hit-rate when 1 game is hidden; rewards several good games for large libraries.
  hit_rate  : 1 if h > 0 (does not distinguish 1 good game from several)
  precision : h / n (capped at |H| / n for small libraries)
  recall    : h / |H| (capped at n / |H| for large libraries)

Decision rule (fixed in advance): the configuration with the highest mean of the --primary metric
(default nrecall) over the slices (each slice counts equally) wins. Configurations whose
difference with the winner is not significant (95% paired confidence interval containing 0) are
listed as equivalent.

Usage: python collaborative_filtering/similar_items/tune_model.py --n-users 0
       python collaborative_filtering/similar_items/tune_model.py --n-users 0 --lam 2 5 10 -k 20 50 --min-games 3 5 --weighting count
A results sheet is written to similar_items/reports/tune_model.md (--report to change it).
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluate import DEFAULT_SLICES, validation_split
from model import (K_NEIGHBORS, LAMBDA, MIN_GAMES, N_RECS, DATA, MIN_PLAYTIME, WEIGHTING, WEIGHTINGS, ExactUserUser, load_data,
                   top_k, top_n, vote_scores)

HERE = Path(__file__).resolve().parent
# values in model.py
DEFAULT = {"weighting": WEIGHTING, "min_games": MIN_GAMES, "lam": LAMBDA, "k": K_NEIGHBORS}
PARAMS = ("weighting", "min_games", "lam", "k")
METRICS = ("nrecall", "hit_rate", "precision", "recall")
METRIC_NAMES = {"nrecall": "normalized hit-rate", "hit_rate": "hit-rate", "precision": "precision@n",
                "recall": "recall@n"}


def run_grid(train, users, hidden, weighting, min_games, lams, ks, n):
    """All (λ, k) for one (weighting, min_games). Returns per config (λ, k): per-player arrays
    of every metric (see METRICS), empty (0/1, no recommendation), and the recommended games."""
    model = ExactUserUser(train, weighting, min_games=min_games)
    kmax = max(ks)
    out = {(lam, k): {**{m: np.zeros(len(users)) for m in METRICS}, "empty": np.zeros(len(users)),
                      "recs": [None] * len(users)} for lam in lams for k in ks}
    for i, u in enumerate(users):
        visible = train.indices[train.indptr[u]:train.indptr[u + 1]]
        players, inter, union = model.overlaps(visible, exclude=u)
        for lam in lams:
            sim = inter / (union + lam)
            top = top_k(sim, kmax)
            for k in ks:
                t = top[:k]
                recs = top_n(vote_scores(train, model.w, players[t], sim[t]), n, visible)
                h = len(hidden[u].intersection(recs.tolist()))
                r = out[(lam, k)]
                r["nrecall"][i] = h / min(n, len(hidden[u]))
                r["hit_rate"][i], r["precision"][i], r["recall"][i] = h > 0, h / n, h / len(hidden[u])
                r["empty"][i], r["recs"][i] = len(recs) == 0, recs
    return out


def slice_weighted(values, slice_of, names):
    """Mean of the per-slice means (each slice counts equally) and its 95% CI half-width."""
    means, var = [], 0.0
    for s in names:
        v = values[slice_of == s]
        means.append(v.mean())
        var += v.var(ddof=1) / len(v) if len(v) > 1 else 0.0
    return float(np.mean(means)), float(1.96 * np.sqrt(var) / len(names))


def summarize(cfg, r, slice_of, names, primary, pop):
    """score = per-player values of the primary metric; mean / ci = its slice-weighted mean;
    means[m] = slice-weighted mean of every metric; slices[s] = per-slice values.
    diversity = distinct games recommended in a slice; popularity = mean share of players who played the
    recommended games (pop: one value per game)."""
    res = {"cfg": cfg, "score": r[primary], "slices": {},
           "means": {m: slice_weighted(r[m], slice_of, names)[0] for m in METRICS}}
    for s in names:
        mask = slice_of == s
        recs = [x for x, keep in zip(r["recs"], mask) if keep]
        flat = np.concatenate(recs).astype(np.int64) if recs else np.empty(0, dtype=np.int64)
        res["slices"][s] = {**{m: r[m][mask].mean() for m in METRICS}, "primary": r[primary][mask].mean(),
                            "no_reco": r["empty"][mask].mean(), "diversity": len(set(flat.tolist())),
                            "popularity": float(pop[flat].mean()) if len(flat) else float("nan")}
    # mean over the slices (each slice counts equally), as for the other metrics
    for m in ("diversity", "popularity"):
        res["means"][m] = float(np.mean([res["slices"][s][m] for s in names]))
    res["mean"], res["ci"] = slice_weighted(r[primary], slice_of, names)
    return res


def label(cfg):
    return f"w = {cfg['weighting']}, MIN_GAMES = {cfg['min_games']}, λ = {cfg['lam']:g}, k = {cfg['k']}"


def paired(a, b, slice_of, names):
    """Slice-weighted mean of score(a) - score(b) with its 95% CI half-width (same players)."""
    return slice_weighted(a["score"] - b["score"], slice_of, names)


def write_report(path, args, samples, results, slice_of, names, seconds):
    best = max(results, key=lambda r: r["mean"])
    default = next((r for r in results if all(r["cfg"][p] == DEFAULT[p] for p in PARAMS)), None)
    hdr_slices = " | ".join(names)
    pm = METRIC_NAMES[args.primary].replace("@n", f"@{args.n}")
    # second metric shown for reference
    other = "hit_rate" if args.primary != "hit_rate" else "nrecall"
    om = METRIC_NAMES[other]
    L = ["# LSH user-user model: tuning of the model parameters (step 1)", "",
         f"Generated on {datetime.now():%Y-%m-%d %H:%M} ({seconds / 60:.0f} min).", "", "## Setup", "",
         f"- data: {args.data} ({'all players' if args.n_users == 0 else f'first {args.n_users} players'}); a game counts as played from {args.min_playtime} min (and > 0)",
         f"- VALIDATION players (seed {args.seed}), drawn outside the test split of evaluate.py: "
         + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()),
         f"- {args.hide:.0%} of their played games hidden (at least 1) and removed before the model is built; "
         f"{args.n} recommendations; hit = a recommended game that was hidden",
         "- exact neighbors (brute force, no LSH)",
         f"- grid: weighting {args.weighting}, MIN_GAMES {args.min_games}, λ {args.lam}, k {args.k} "
         f"({len(results)} configurations)",
         f"- current values in model.py: {label(DEFAULT)}", "",
         "## Metrics", "",
         f"With n = {args.n} recommendations, |H| hidden games and h hits for a player:", "",
         f"- **normalized hit-rate** = h / min(n, |H|): share of the games that could be found with n "
         "recommendations that were found (0 to 1 for every library size; = hit-rate when 1 game is hidden)",
         "- hit-rate = 1 if h > 0 (1 good game or 6 count the same)",
         "- precision@n = h / n (capped at |H| / n for small libraries); recall@n = h / |H| "
         "(capped at n / |H| for large libraries)", "",
         "## Decision rule (fixed in advance)", "",
         f"Highest mean **{pm}** over the slices (each slice counts equally). ± = 95% confidence interval. "
         "Δ = paired difference with the winner on the same players; if its interval contains 0, the "
         "difference is not significant and the configuration is listed as equivalent.", "",
         "## Decision", "",
         f"**Selected: {label(best['cfg'])}**, mean {pm} {best['mean']:.3f} ± {best['ci']:.3f} "
         f"({om} {best['means'][other]:.3f})."]
    if default is not None and default is not best:
        d, h = paired(best, default, slice_of, names)
        sig = "significant" if abs(d) > h else "not significant"
        L.append(f"- vs the current values ({label(DEFAULT)}): {pm} {default['mean']:.3f} -> {best['mean']:.3f}, "
                 f"Δ = {d:+.3f} [{d - h:+.3f}, {d + h:+.3f}] ({sig}).")
    elif default is best:
        L.append("- The selected configuration is the current one in model.py.")
    equiv = [r for r in results if r is not best and abs(paired(best, r, slice_of, names)[0])
             <= paired(best, r, slice_of, names)[1]]
    L.append(f"- {len(equiv)} other configurations are not significantly worse (see the ranking).")

    L += ["", f"## Ranking (top 20, {pm} per slice)", "",
          f"| # | configuration | mean {pm} | Δ vs winner [95% CI] | {hdr_slices} | mean {om} | no reco ({names[0]}) |",
          "|---|---|---|---|" + "---|" * len(names) + "---|---|"]
    ranked = sorted(results, key=lambda r: -r["mean"])
    shown = ranked[:20] + ([default] if default is not None and default not in ranked[:20] else [])
    for r in shown:
        d, h = paired(r, best, slice_of, names)
        tag = (" **[selected]**" if r is best else "") + (" *[current]*" if r is default else "")
        small = r["slices"].get(names[0], {}).get("no_reco", 0.0)
        L.append(f"| {ranked.index(r) + 1} | {label(r['cfg'])}{tag} | {r['mean']:.3f} ± {r['ci']:.3f} "
                 f"| {d:+.3f} [{d - h:+.3f}, {d + h:+.3f}] | "
                 + " | ".join(f"{r['slices'][s]['primary']:.3f}" for s in names)
                 + f" | {r['means'][other]:.3f} | {small:.1%} |")

    L += ["", "## Best configuration per slice", "",
          "Useful to choose different parameters by library size. Δ = paired difference with the global "
          "winner on the players of the slice.", "",
          f"| slice | best configuration | {pm} | global winner | Δ [95% CI] |", "|---|---|---|---|---|"]
    for s in names:
        m = slice_of == s
        rs = max(results, key=lambda r: r["slices"][s]["primary"])
        d = rs["score"][m] - best["score"][m]
        h = 1.96 * d.std(ddof=1) / np.sqrt(m.sum()) if m.sum() > 1 else 0.0
        L.append(f"| {s} | {label(rs['cfg'])} | {rs['slices'][s]['primary']:.3f} "
                 f"| {best['slices'][s]['primary']:.3f} | {d.mean():+.3f} [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}] |")

    L += ["", f"## Sensitivity (one parameter varies, the others at the selected values; {pm} per slice)", ""]
    for p in PARAMS:
        others = [r for r in results if all(r["cfg"][q] == best["cfg"][q] for q in PARAMS if q != p)]
        if len(others) < 2:
            continue
        others.sort(key=lambda r: r["cfg"][p])
        L += [f"### {p}", "", f"| {p} | mean {pm} | {hdr_slices} | mean {om} | no reco ({names[0]}) "
              f"| diversity ({names[0]}) |", "|---|---|" + "---|" * len(names) + "---|---|---|"]
        for r in others:
            L.append(f"| {r['cfg'][p]}{' **[selected]**' if r is best else ''} | {r['mean']:.3f} ± {r['ci']:.3f} | "
                     + " | ".join(f"{r['slices'][s]['primary']:.3f}" for s in names)
                     + f" | {r['means'][other]:.3f} | {r['slices'][names[0]]['no_reco']:.1%} "
                     f"| {r['slices'][names[0]]['diversity']} |")
        L.append("")
    L += ["## Next step", "",
          "Put the selected values in model.py, then run tune_lsh.py (N_HASHES, BANDS) with them, and "
          "measure the final figures on the test split with evaluate.py."]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nResults sheet written to {path}")
    print(f"Selected: {label(best['cfg'])} (mean {pm} {best['mean']:.3f} ± {best['ci']:.3f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--min-playtime", type=int, default=MIN_PLAYTIME,
                   help="minutes of playtime for a game to count as played (0 = launched at least once)")
    p.add_argument("--n-users", type=int, default=100, help="number of libraries loaded (0 = all)")
    p.add_argument("--weighting", nargs="+", choices=WEIGHTINGS, default=list(WEIGHTINGS))
    p.add_argument("--min-games", type=int, nargs="+", default=[2, 3, 5, 10])
    p.add_argument("--lam", type=float, nargs="+", default=[0, 2, 5, 7.5, 10, 15, 20])
    p.add_argument("-k", type=int, nargs="+", default=[10, 20, 30, 50, 100, 150, 200, 300])
    p.add_argument("-n", type=int, default=N_RECS, help="number of recommended games")
    p.add_argument("--primary", choices=METRICS, default="nrecall",
                   help="metric that decides (nrecall = normalized hit-rate)")
    p.add_argument("--slices", nargs="+", default=DEFAULT_SLICES)
    p.add_argument("--eval-users", type=int, default=500, help="validation players per slice")
    p.add_argument("--hide", type=float, default=0.2, help="share of played games that are hidden")
    p.add_argument("--seed", type=int, default=1, help="seed of the validation split (the test split uses 0)")
    p.add_argument("--report", default=str(HERE / "reports" / "tune_model.md"), help="Markdown results sheet")
    p.add_argument("--csv", help="save the results to this CSV file")
    # Windows console (λ)
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    t0 = time.perf_counter()
    X, _ = load_data(args.data, args.n_users, args.min_playtime)
    print(f"{X.shape[0]} players, {X.shape[1]} games, {X.nnz} (player, played game) pairs")
    train, samples, hidden = validation_split(X, args.slices, args.eval_users, args.hide, args.seed)
    names = list(samples)
    users = np.concatenate([samples[s] for s in names])
    slice_of = np.concatenate([[s] * len(samples[s]) for s in names])
    print("Validation players per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()) + "\n")

    # popularity of each game: share of the players (with at least one game) who played it
    pop = np.bincount(train.indices, minlength=train.shape[1]) / max(1, int((np.diff(train.indptr) > 0).sum()))
    results = []
    for weighting in args.weighting:
        for mg in args.min_games:
            t = time.perf_counter()
            grid = run_grid(train, users, hidden, weighting, mg, args.lam, args.k, args.n)
            for (lam, k), r in grid.items():
                cfg = {"weighting": weighting, "min_games": mg, "lam": lam, "k": k}
                results.append(summarize(cfg, r, slice_of, names, args.primary, pop))
            best = max(results[-len(grid):], key=lambda r: r["mean"])
            print(f"w = {weighting}, MIN_GAMES = {mg}: {len(grid)} (λ, k) in {time.perf_counter() - t:.0f} s; "
                  f"best {label(best['cfg'])}: {args.primary} {best['mean']:.3f}", flush=True)

    write_report(args.report, args, samples, results, slice_of, names, time.perf_counter() - t0)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([*PARAMS, *(f"mean {m}" for m in METRICS), "mean diversity", "mean popularity",
                        *(f"{m} {s}" for m in METRICS for s in names), *(f"no_reco {s}" for s in names),
                        *(f"diversity {s}" for s in names)])
            for r in results:
                w.writerow([*(r["cfg"][q] for q in PARAMS), *(f"{r['means'][m]:.4f}" for m in METRICS),
                            f"{r['means']['diversity']:.1f}", f"{r['means']['popularity']:.4f}",
                            *(f"{r['slices'][s][m]:.4f}" for m in METRICS for s in names),
                            *(f"{r['slices'][s]['no_reco']:.4f}" for s in names),
                            *(f"{r['slices'][s]['diversity']}" for s in names)])
        print(f"Results saved to {args.csv}")


if __name__ == "__main__":
    main()
