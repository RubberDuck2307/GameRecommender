"""Step 2 of the tuning: computational parameters of the LSH user-user model
(N_HASHES, BANDS, MAX_BUCKET), with the model parameters (w, λ, k, MIN_GAMES) already chosen
(step 1, tune_model.py; defaults = values in model.py).

These parameters do not change the model: they only change how many of its true neighbors the
LSH finds, and how fast. Each configuration is judged against the EXACT neighbors (brute force),
on validation players of EVERY slice, including the small libraries (2-4 games):

  recall@k     : share of the exact top-k neighbors that are found (ties counted as found)
  min slice    : lowest recall@k over the slices (the small libraries are the hardest)
  sim recall   : Σ sim of the found top-k / Σ sim of the exact top-k
  no neighbor  : share of queries that have exact neighbors but get none
  hit-rate     : hit-rate of the recommendations made with these neighbors (exact search: reference)
  candidates, build (s), query (ms), total (s) = build + (players with >= 1 game) x query time, memory

Decision rule (fixed in advance): among the configurations with recall@k >= target IN EVERY SLICE,
the one with the smallest total time. If none reaches it, the highest lowest-slice recall.

Usage: python collaborative_filtering/similar_items/tune_lsh.py --n-users 0
       python collaborative_filtering/similar_items/tune_lsh.py --n-users 0 --lam 5 -k 20 --min-games 3 --weighting idf
       python collaborative_filtering/similar_items/tune_lsh.py --n-users 0 --configs 120:60 120:40 --max-bucket 5000 0
A results sheet is written to similar_items/reports/tune_lsh.md (--report to change it).
"""
import argparse
import csv
import itertools
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluate import DEFAULT_SLICES, validation_split
from model import (BANDS, K_NEIGHBORS, LAMBDA, MAX_BUCKET, MIN_GAMES, N_HASHES, N_RECS, DATA, MIN_PLAYTIME, WEIGHTING,
                   WEIGHTINGS, ExactUserUser, SimpleUserUser, load_data, top_n, vote_scores)

HERE = Path(__file__).resolve().parent
MB = 1024 ** 2
DEFAULT_CONFIGS = ["60:60", "60:30", "60:20", "120:120", "120:60", "120:40", "120:30",
                   "240:120", "240:80", "240:60"]


def parse_configs(texts):
    """['120:60', ...] -> [(120, 60), ...] (n_hashes:bands)."""
    out = []
    for t in texts:
        h, b = (int(x) for x in t.split(":"))
        if h % b:
            raise SystemExit(f"invalid configuration {t}: n_hashes must be a multiple of bands")
        out.append((h, b))
    return out


def search(model, train, queries, hidden, n):
    """Neighbors and recommendations of every query -> (per query: (neighbors, sims, hit), mean ms per query)."""
    out, t0 = [], time.perf_counter()
    for u in queries:
        visible = train.indices[train.indptr[u]:train.indptr[u + 1]]
        nb, sims, info = model.neighbors(visible, exclude=u)
        recs = top_n(vote_scores(train, model.w, nb, sims), n, visible)
        out.append((nb, sims, float(len(hidden[u].intersection(recs.tolist())) > 0), info["candidates"]))
    return out, (time.perf_counter() - t0) / max(len(queries), 1) * 1000


def compare(exact, approx, mask):
    """recall@k, sim recall, no neighbor and hit-rate of `approx` vs `exact` on the queries `mask`."""
    recalls, found, total, lost = [], 0.0, 0.0, 0
    for (e_nb, e_sim, _, _), (a_nb, a_sim, _, _) in itertools.compress(zip(exact, approx), mask):
        if len(e_nb) == 0:
            # nothing to find
            continue
        # ties with the k-th exact neighbor count as found
        kth = e_sim.min() * (1 - 1e-9)
        recalls.append(min(int(np.sum(a_sim >= kth)), len(e_nb)) / len(e_nb))
        found += float(a_sim.sum())
        total += float(e_sim.sum())
        lost += len(a_nb) == 0
    hit = np.mean([a[2] for a, keep in zip(approx, mask) if keep])
    return {"recall": float(np.mean(recalls)) if recalls else 1.0, "sim_recall": found / total if total else 1.0,
            "no_neighbor": lost / max(len(recalls), 1), "hit_rate": float(hit)}


def pct(x):
    return f"{x:.1%}"


def write_report(path, args, names, rows, best, why, n_production):
    exact = rows[0]
    L = ["# LSH user-user model: tuning of the LSH parameters (step 2)", "",
         f"Generated on {datetime.now():%Y-%m-%d %H:%M}.", "", "## Setup", "",
         f"- data: {args.data} ({'all players' if args.n_users == 0 else f'first {args.n_users} players'}); a game counts as played from {args.min_playtime} min (and > 0)",
         f"- model (unchanged by these parameters): w = {args.weighting}, λ = {args.lam}, k = {args.k}, "
         f"MIN_GAMES = {args.min_games}",
         f"- queries: {args.queries} VALIDATION players per slice (seed {args.seed}, outside the test split), "
         f"slices {', '.join(names)}; {args.hide:.0%} of their games hidden",
         f"- reference: exact top-{args.k} neighbors by brute force",
         f"- production load: {n_production} queries (every player with >= 1 played game)",
         f"- current values in model.py: N_HASHES = {N_HASHES}, BANDS = {BANDS}, MAX_BUCKET = {MAX_BUCKET}", "",
         "## Decision rule (fixed in advance)", "",
         f"Among the configurations with recall@k >= {pct(args.target)} in every slice, the one with the smallest "
         "total time (build + production load x query time). If none reaches it, the highest lowest-slice recall.", "",
         "## Results", "",
         "| configuration | threshold | recall@k | min slice | " + " | ".join(f"recall {s}" for s in names)
         + " | sim recall | no neighbor | hit-rate | candidates | build (s) | query (ms) | total (s) | memory (MB) |",
         "|---|---|---|---|" + "---|" * len(names) + "---|---|---|---|---|---|---|---|"]
    for r in rows:
        tags = (" **[selected]**" if r is best else "") + (" *[current]*" if r.get("current") else "")
        L.append(f"| {r['name']}{tags} | {r['threshold']} | {pct(r['all']['recall'])} | {pct(r['min_recall'])} | "
                 + " | ".join(pct(r[s]['recall']) for s in names)
                 + f" | {pct(r['all']['sim_recall'])} | {pct(r['all']['no_neighbor'])} | {r['all']['hit_rate']:.3f} "
                 f"| {r['candidates']:.0f} | {r['build_s']:.1f} | {r['query_ms']:.2f} | {r['total_s']:.0f} "
                 f"| {r['memory_mb']:.0f} |")
    L += ["", "## Hit-rate per slice (recommendations made with the neighbors found)", "",
          "| configuration | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in rows:
        L.append(f"| {r['name']} | " + " | ".join(f"{r[s]['hit_rate']:.3f}" for s in names) + " |")
    L += ["", "## Decision", "", f"**Selected: {best['name']}** ({why}).", "",
          f"- recall@k {pct(best['all']['recall'])} (lowest slice {pct(best['min_recall'])}), hit-rate "
          f"{best['all']['hit_rate']:.3f} vs {exact['all']['hit_rate']:.3f} with the exact search, total time "
          f"{best['total_s']:.0f} s vs {exact['total_s']:.0f} s for the exact search."]
    current = next((r for r in rows if r.get("current")), None)
    if current is not None and current is not best:
        L.append(f"- vs the current values ({current['name']}): lowest-slice recall {pct(current['min_recall'])} -> "
                 f"{pct(best['min_recall'])}, total time {current['total_s']:.0f} s -> {best['total_s']:.0f} s.")
    L += ["", "## Sensitivity to the recall target", "", "| target | selected | lowest-slice recall | total (s) |",
          "|---|---|---|---|"]
    for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        sel, _ = select(rows, t)
        L.append(f"| {pct(t)} | {sel['name']} | {pct(sel['min_recall'])} | {sel['total_s']:.0f} |")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nResults sheet written to {path}")


def select(rows, target):
    ok = [r for r in rows if r["min_recall"] >= target]
    if ok:
        best = min(ok, key=lambda r: r["total_s"])
        return best, f"fastest of the {len(ok)} configurations with recall@k >= {pct(target)} in every slice"
    best = max(rows, key=lambda r: r["min_recall"])
    return best, f"no configuration reaches {pct(target)} in every slice: highest lowest-slice recall"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--min-playtime", type=int, default=MIN_PLAYTIME,
                   help="minutes of playtime for a game to count as played (0 = launched at least once)")
    p.add_argument("--n-users", type=int, default=100, help="number of libraries loaded (0 = all)")
    p.add_argument("--weighting", choices=WEIGHTINGS, default=WEIGHTING)
    p.add_argument("--lam", type=float, default=LAMBDA)
    p.add_argument("-k", type=int, default=K_NEIGHBORS)
    p.add_argument("--min-games", type=int, default=MIN_GAMES)
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="n_hashes:bands pairs")
    p.add_argument("--max-bucket", type=int, nargs="+", default=[MAX_BUCKET], help="0 = no limit")
    p.add_argument("--target", type=float, default=0.9, help="recall@k required in every slice")
    p.add_argument("-n", type=int, default=N_RECS, help="number of recommended games")
    p.add_argument("--slices", nargs="+", default=DEFAULT_SLICES)
    p.add_argument("--queries", type=int, default=200, help="validation players per slice used as queries")
    p.add_argument("--hide", type=float, default=0.2, help="share of played games that are hidden")
    p.add_argument("--seed", type=int, default=1, help="seed of the validation split (the test split uses 0)")
    p.add_argument("--report", default=str(HERE / "reports" / "tune_lsh.md"), help="Markdown results sheet")
    p.add_argument("--csv", help="save the results to this CSV file")
    # Windows console (λ)
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    X, _ = load_data(args.data, args.n_users, args.min_playtime)
    train, samples, hidden = validation_split(X, args.slices, args.queries, args.hide, args.seed)
    names = list(samples)
    queries = np.concatenate([samples[s] for s in names])
    slice_of = np.concatenate([[s] * len(samples[s]) for s in names])
    n_production = int(np.sum(np.diff(train.indptr) > 0))
    print(f"{X.shape[0]} players; model: w = {args.weighting}, λ = {args.lam}, k = {args.k}, "
          f"MIN_GAMES = {args.min_games}; queries per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()))

    def measure(name, model, build_s, threshold="-", memory=0.0, current=False):
        res, query_ms = search(model, train, queries, hidden, args.n)
        r = {"name": name, "threshold": threshold, "build_s": build_s, "query_ms": query_ms,
             "total_s": build_s + n_production * query_ms / 1000, "memory_mb": memory, "current": current,
             "candidates": float(np.mean([x[3] for x in res])), "res": res}
        return r

    exact_model = ExactUserUser(train, args.weighting, args.lam, args.k, args.min_games)
    rows = [measure("exact (brute force)", exact_model, 0.0)]
    exact = rows[0]["res"]
    for (h, b), cap in itertools.product(parse_configs(args.configs), args.max_bucket):
        t = time.perf_counter()
        model = SimpleUserUser(train, args.weighting, args.lam, args.k, h, b, args.min_games, cap, seed=args.seed)
        build_s = time.perf_counter() - t
        n_idx = len(model.lsh.rows)
        # random keys (float32) + per band: keys, starts, order
        memory = (h * X.shape[1] * 4 + b * n_idx * 3 * 8) / MB
        name = f"LSH {h} hashes, {b} bands x {h // b} rows, max bucket {cap if cap else 'none'}"
        current = (h, b, cap) == (N_HASHES, BANDS, MAX_BUCKET)
        rows.append(measure(name, model, build_s, f"{model.lsh.threshold:.2f}", memory, current))
        print(f"  {name}: build {build_s:.1f} s, query {rows[-1]['query_ms']:.2f} ms", flush=True)

    for r in rows:
        r["all"] = compare(exact, r["res"], np.ones(len(queries), bool))
        for s in names:
            r[s] = compare(exact, r["res"], slice_of == s)
        r["min_recall"] = min(r[s]["recall"] for s in names)
    best, why = select(rows, args.target)

    print(f"\n  {'configuration':<52} {'recall':>7} {'min sl.':>8} {'hit':>6} {'cands':>7} {'query ms':>9} {'total s':>8}")
    for r in rows:
        print(f"  {r['name']:<52} {r['all']['recall']:>7.1%} {r['min_recall']:>8.1%} {r['all']['hit_rate']:>6.3f} "
              f"{r['candidates']:>7.0f} {r['query_ms']:>9.2f} {r['total_s']:>8.0f}"
              + ("  <== selected" if r is best else "") + ("  (current)" if r["current"] else ""))
    print(f"\n  Selected: {best['name']} -> {why}")
    write_report(args.report, args, names, rows, best, why, n_production)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["configuration", "recall", "min_slice_recall", *(f"recall {s}" for s in names), "sim_recall",
                        "no_neighbor", "hit_rate", "candidates", "build_s", "query_ms", "total_s", "memory_mb"])
            for r in rows:
                w.writerow([r["name"], f"{r['all']['recall']:.4f}", f"{r['min_recall']:.4f}",
                            *(f"{r[s]['recall']:.4f}" for s in names), f"{r['all']['sim_recall']:.4f}",
                            f"{r['all']['no_neighbor']:.4f}", f"{r['all']['hit_rate']:.4f}", f"{r['candidates']:.1f}",
                            f"{r['build_s']:.2f}", f"{r['query_ms']:.3f}", f"{r['total_s']:.1f}", f"{r['memory_mb']:.1f}"])
        print(f"Results saved to {args.csv}")


if __name__ == "__main__":
    main()
