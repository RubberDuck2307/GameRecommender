"""Offline evaluation of the association-rule recommender, with the shared protocol of the project.

Protocol: the one of simple_user_user/evaluate.py, reused directly (holdout_split), so with the same seed the
SAME players and the SAME hidden games are used as for the LSH user-user model:
  - n players are drawn per slice of library size (2-4, 5-9, 10-19, 20-49, 50+ played games); a share `hide`
    of their played games is hidden (at least 1) and removed from the data before the model is built
    (the rules are mined on this training matrix, so they never see the hidden games);
  - N_RECS games are recommended; a hit = a recommended game that was hidden.
Data: association_rules/data/steam_played_clean.npz (association_rules/prepare_data_clean.py: played games, cleaned).

Metrics. For one player: n recommended games, H = set of hidden games, h = number of hits.
Each metric is averaged over the players of a slice; "mean" = unweighted mean over the slices.
  normalized hit-rate = h / min(n, |H|)   share of the findable hidden games that were found (main metric, ± 95% CI)
  hit-rate            = 1 if h > 0          share of players with at least one good recommendation
  precision@n         = h / n
  recall@n            = h / |H|
  NDCG@n              = DCG / ideal DCG, DCG = Σ_i hit_i / log2(i + 1) over the ranks i = 1..n
                        (like the normalized hit-rate, but hits at the top of the list count more)
  no reco             = share of players with no recommendation at all
  diversity           = number of distinct games recommended to the players of the slice
  mean popularity     = mean share of players who played the recommended games (lower = less mainstream)

Usage: python association_rules/evaluate.py                                (alpha = 0.8, test players, seed 0)
       python association_rules/evaluate.py --alpha 0 0.8 1 interest --no-fill
A results sheet is written to association_rules/reports/evaluate.md (--report to change it).
"""
import argparse
import csv
import importlib.util
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from association_rules.model import (ALPHA, MAX_K, MIN_CONF, MIN_LIFT, MIN_SUPPORT, N_RECS,  # noqa: E402
                                     PopularRecommender, RulesRecommender)

# ---- the cleaned data (association_rules/data, written by prepare_data_clean.py) ------------------------
CLEAN_DATA = HERE / "data" / "steam_played_clean.npz"
GAMES = HERE / "data" / "steam_games_clean.tsv"

# ---- the LSH folder: LSH user-user model and shared evaluation protocol ---------------------------------
LSH_DIR = next((p for p in [ROOT / "simple_user_user", ROOT / "project" / "simple_user_user"] if p.exists()),
               ROOT / "simple_user_user")


def _load(name, path):
    """Imports a file of the LSH folder under an explicit name (its files are also called model.py / evaluate.py)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# simple_user_user/evaluate.py does "from model import ...": its model.py is registered under that name first
_lsh_model = _load("model", LSH_DIR / "model.py")
_lsh_eval = _load("lsh_evaluate", LSH_DIR / "evaluate.py")
lsh = SimpleNamespace(load_data=_lsh_model.load_data, load_names=_lsh_model.load_names, top_n=_lsh_model.top_n,
                      SimpleUserUser=_lsh_model.SimpleUserUser, holdout_split=_lsh_eval.holdout_split,
                      validation_split=_lsh_eval.validation_split, DEFAULT_SLICES=_lsh_eval.DEFAULT_SLICES)

METRICS = ["nrecall", "hit_rate", "precision", "recall", "ndcg", "no_reco", "diversity", "popularity"]
LABELS = {"nrecall": "norm. hit-rate", "hit_rate": "hit-rate", "precision": "precision@n", "recall": "recall@n",
          "ndcg": "NDCG@n", "no_reco": "no reco", "diversity": "diversity", "popularity": "mean popularity"}


def parse_alpha(text):
    return "interest" if str(text) == "interest" else float(text)


def evaluate_configs(model, train, samples, hidden, pop, configs, n=N_RECS):
    """Metrics of `model` for several configurations at once ({label: keyword arguments of model.scores}).
    The players are the outer loop, so a rule model matches its rules once per player for all configurations.
    Returns {label: {slice: dict of metrics}}."""
    disc = 1 / np.log2(np.arange(2, n + 2))
    out = {}
    acc = {lab: {} for lab in configs}
    for name, users in samples.items():
        for lab in configs:
            acc[lab][name] = {k: [] for k in ["nrecall", "hit_rate", "precision", "recall", "ndcg", "no_reco", "pop"]}
            acc[lab][name]["recommended"] = set()
        for u in users:
            visible = train.indices[train.indptr[u]:train.indptr[u + 1]]
            H = hidden[u]
            ideal = disc[:min(n, len(H))].sum()
            for lab, kw in configs.items():
                scores, _ = model.scores(visible, exclude=u, **kw)
                recs = lsh.top_n(scores, n, visible)
                hits = np.array([g in H for g in recs.tolist()], dtype=float)
                h = hits.sum()
                a = acc[lab][name]
                a["nrecall"].append(h / min(n, len(H)))
                a["hit_rate"].append(float(h > 0))
                a["precision"].append(h / n)
                a["recall"].append(h / len(H))
                a["ndcg"].append((hits * disc[:len(hits)]).sum() / ideal)
                a["no_reco"].append(float(len(recs) == 0))
                if pop is not None:
                    a["pop"].extend(pop[recs].tolist())
                a["recommended"].update(recs.tolist())
    for lab in configs:
        res = {}
        for name, a in acc[lab].items():
            m = len(a["nrecall"])
            ci = lambda x: 1.96 * np.std(x, ddof=1) / np.sqrt(m) if m > 1 else 0.0
            res[name] = {"players": m, "nrecall": np.mean(a["nrecall"]), "nrecall_ci": ci(a["nrecall"]),
                         "hit_rate": np.mean(a["hit_rate"]), "hit_ci": ci(a["hit_rate"]),
                         "precision": np.mean(a["precision"]), "recall": np.mean(a["recall"]),
                         "ndcg": np.mean(a["ndcg"]), "ndcg_ci": ci(a["ndcg"]),
                         "no_reco": np.mean(a["no_reco"]), "diversity": len(a["recommended"]),
                         "popularity": np.mean(a["pop"]) if a["pop"] else np.nan}
        res["mean"] = {k: np.mean([r[k] for r in res.values()]) for k in METRICS}
        res["mean"]["players"] = sum(r["players"] for k, r in res.items() if k != "mean")
        out[lab] = res
    return out


def evaluate(model, train, samples, hidden, pop=None, n=N_RECS, **kw):
    """Metrics of `model` with one configuration -> {slice: dict of metrics, "mean": ...}."""
    return evaluate_configs(model, train, samples, hidden, pop, {"_": kw}, n)["_"]


def to_frame(results):
    """{slice: metrics} -> pandas DataFrame (one row per slice + mean), readable column names."""
    import pandas as pd
    df = pd.DataFrame(results).T
    cols = ["nrecall", "nrecall_ci", "hit_rate", "precision", "recall", "ndcg", "no_reco", "diversity", "popularity"]
    df = df[[c for c in cols if c in df.columns]].astype(float)
    return df.rename(columns={**LABELS, "nrecall_ci": "± 95% CI"})


def print_table(rows, n):
    for name in rows[0][1]:
        r0 = rows[0][1][name]
        print(f"\nSlice {name} played games ({r0['players']} players)")
        print(f"  {'configuration':<45} {'norm. hit-rate':>15} {'hit-rate':>9} {'prec@' + str(n):>8} {'rec@' + str(n):>7} "
              f"{'NDCG@' + str(n):>8} {'no reco':>8} {'divers.':>8} {'popul.':>7}")
        for label, res, _ in rows:
            r = res[name]
            ci = f" ± {r['nrecall_ci']:.3f}" if "nrecall_ci" in r else " " * 8
            print(f"  {label:<45} {r['nrecall']:>7.3f}{ci} {r['hit_rate']:>9.3f} {r['precision']:>8.3f} "
                  f"{r['recall']:>7.3f} {r['ndcg']:>8.3f} {r['no_reco']:>8.1%} {r['diversity']:>8.0f} "
                  f"{r['popularity']:>7.3f}")


def write_report(path, args, samples, rows, info):
    L = ["# Association-rule recommender: offline evaluation", "",
         f"Generated on {datetime.now():%Y-%m-%d %H:%M}.", "", "## Setup", "",
         f"- data: {Path(args.data).name} (all players; played games, cleaned by prepare_data_clean.py)",
         "- players evaluated per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()),
         f"- {args.hide:.0%} of each evaluated player's played games are hidden (at least 1) and removed from the "
         f"data before the rules are mined; same draws as simple_user_user/evaluate.py (seed {args.seed})",
         f"- {args.n} recommendations per player; a hit = a recommended game that was hidden",
         f"- rules: {info}", "",
         "## Metrics", "",
         f"For one player: n = {args.n} recommended games, H = hidden games, h = hits. Each metric is averaged over "
         "the players of the slice; ± = 95% confidence interval; *mean* = unweighted mean over the slices.", "",
         "- **normalized hit-rate** = h / min(n, |H|)",
         "- **hit-rate** = 1 if h > 0",
         f"- **precision@{args.n}** = h / n, **recall@{args.n}** = h / |H|",
         f"- **NDCG@{args.n}** = Σ_i hit_i / log2(i + 1) divided by its best possible value (hits at the top count more)",
         "- **diversity** = number of distinct games recommended to the players of the slice",
         "- **mean popularity** = mean share of players who played the recommended games", ""]
    for name in rows[0][1]:
        title = "Mean over the slices" if name == "mean" else f"Slice {name} played games"
        L += [f"## {title} ({rows[0][1][name]['players']} players)", "",
              f"| configuration | normalized hit-rate | hit-rate | precision@{args.n} | recall@{args.n} | NDCG@{args.n} "
              "| no reco | diversity | mean popularity | time (s) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for label, res, sec in rows:
            r = res[name]
            ci = f" ± {r['nrecall_ci']:.3f}" if "nrecall_ci" in r else ""
            L.append(f"| {label} | {r['nrecall']:.3f}{ci} | {r['hit_rate']:.3f} | {r['precision']:.3f} "
                     f"| {r['recall']:.3f} | {r['ndcg']:.3f} | {r['no_reco']:.1%} | {r['diversity']:.0f} "
                     f"| {r['popularity']:.3f} | {sec:.0f} |")
        L.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nResults sheet written to {path}")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "slice", "players", *METRICS, "nrecall_ci"])
        for label, res, _ in rows:
            for name, r in res.items():
                w.writerow([label, name, r["players"], *(f"{r[k]:.4f}" for k in METRICS),
                            f"{r['nrecall_ci']:.4f}" if "nrecall_ci" in r else ""])
    print(f"Results saved to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(CLEAN_DATA))
    p.add_argument("--alpha", type=parse_alpha, nargs="+", default=[ALPHA], help="numbers in [0, 1] or 'interest'")
    p.add_argument("--min-support", type=float, default=MIN_SUPPORT)
    p.add_argument("--min-conf", type=float, default=MIN_CONF)
    p.add_argument("--min-lift", type=float, default=MIN_LIFT)
    p.add_argument("--max-k", type=int, default=MAX_K)
    p.add_argument("--no-fill", action="store_true", help="also evaluate without the popular fill")
    p.add_argument("-n", type=int, default=N_RECS, help="number of recommended games")
    p.add_argument("--slices", nargs="+", default=lsh.DEFAULT_SLICES)
    p.add_argument("--eval-users", type=int, default=500, help="players evaluated per slice")
    p.add_argument("--hide", type=float, default=0.2, help="share of played games that are hidden")
    p.add_argument("--seed", type=int, default=0, help="seed of the test split (the validation split uses 1)")
    p.add_argument("--report", default=str(HERE / "reports" / "evaluate.md"), help="Markdown results sheet")
    p.add_argument("--csv", default=str(HERE / "reports" / "evaluate.csv"), help="CSV results file")
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    X, _ = lsh.load_data(args.data, 0)
    print(f"{X.shape[0]} players, {X.shape[1]} games, {X.nnz} (player, played game) pairs")
    train, samples, hidden = lsh.holdout_split(X, args.slices, args.eval_users, args.hide, args.seed)
    print("Players evaluated per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items())
          + f" ({args.hide:.0%} of their games hidden)\n")

    popular = PopularRecommender(train)
    t = time.perf_counter()
    rules = RulesRecommender(train, args.min_support, args.min_conf, args.min_lift, args.max_k)
    info = (f"min support {args.min_support}, min confidence {args.min_conf}, min lift {args.min_lift}, "
            f"itemsets up to {args.max_k} games: {len(rules.rules):,} rules, mined in {time.perf_counter() - t:.0f} s")

    rows = []
    t = time.perf_counter()
    rows.append(("most popular", evaluate(popular, train, samples, hidden, popular.pop, args.n),
                 time.perf_counter() - t))
    for fill in [True, False] if args.no_fill else [True]:
        rules.fill = fill
        configs = {}
        for a in args.alpha:
            rules.alpha = a
            configs[rules.label] = {"alpha": a}
        t = time.perf_counter()
        res = evaluate_configs(rules, train, samples, hidden, popular.pop, configs, args.n)
        sec = (time.perf_counter() - t) / len(configs)
        rows += [(lab, r, sec) for lab, r in res.items()]
        print(f"evaluated {len(configs)} configuration(s) with fill = {fill} ({sec * len(configs):.0f} s)", flush=True)

    print_table(rows, args.n)
    write_report(args.report, args, samples, rows, info)
    write_csv(args.csv, rows)


if __name__ == "__main__":
    main()
