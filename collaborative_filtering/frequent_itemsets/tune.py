"""Choice of the parameters of the association-rule recommender on VALIDATION players.

Same tuning protocol as the LSH user-user model (similar_items/tune_model.py): the players are drawn with
validation_split (seed 1) among those that are NOT in the test split of evaluate.py (seed 0, 500 per slice), so the
test players are never used to choose a parameter. 20% of their games are hidden, 10 games are recommended.

Tuned:
  - alpha in score = conf^alpha * lift^(1-alpha) = conf / support(b)^(1-alpha)
    (how much popular games are penalised: 1 = confidence, 0 = lift), and the "interest" score conf - support(b);
  - optionally min support (--min-support 0.01 0.02 0.03 0.05): the rules are mined again for each value.
Selection: best mean (over the slices) of the primary metric, normalized hit-rate by default (as for the LSH model).

Usage: python collaborative_filtering/frequent_itemsets/tune.py
       python collaborative_filtering/frequent_itemsets/tune.py --min-support 0.01 0.02 0.03 0.05 --primary ndcg
A results sheet is written to frequent_itemsets/reports/tune.md (--report to change it).
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from frequent_itemsets.evaluate import CLEAN_DATA, METRICS, evaluate_configs, lsh, parse_alpha  # noqa: E402
from frequent_itemsets.model import (MAX_K, MIN_CONF, MIN_LIFT, MIN_SUPPORT, N_RECS,  # noqa: E402
                                     PopularRecommender, RulesRecommender)

DEFAULT_ALPHAS = [round(a, 1) for a in np.linspace(0, 1, 11)] + ["interest"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(CLEAN_DATA))
    p.add_argument("--alpha", type=parse_alpha, nargs="+", default=DEFAULT_ALPHAS)
    p.add_argument("--min-support", type=float, nargs="+", default=[MIN_SUPPORT])
    p.add_argument("--min-conf", type=float, default=MIN_CONF)
    p.add_argument("--min-lift", type=float, default=MIN_LIFT)
    p.add_argument("--max-k", type=int, default=MAX_K)
    p.add_argument("--primary", choices=["nrecall", "ndcg"], default="nrecall", help="metric used to choose")
    p.add_argument("-n", type=int, default=N_RECS)
    p.add_argument("--slices", nargs="+", default=lsh.DEFAULT_SLICES)
    p.add_argument("--eval-users", type=int, default=500, help="validation players per slice")
    p.add_argument("--hide", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1, help="seed of the validation split (the test split uses 0)")
    p.add_argument("--report", default=str(HERE / "reports" / "tune.md"))
    p.add_argument("--csv", default=str(HERE / "reports" / "tune.csv"))
    sys.stdout.reconfigure(encoding="utf-8")
    args = p.parse_args()

    X, _ = lsh.load_data(args.data, 0)
    train, samples, hidden = lsh.validation_split(X, args.slices, args.eval_users, args.hide, args.seed)
    print("VALIDATION players per slice: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()))
    pop = PopularRecommender(train).pop

    table = []          # (min support, alpha, n frequent games, n rules, mean metrics)
    for ms in args.min_support:
        t = time.perf_counter()
        model = RulesRecommender(train, ms, args.min_conf, args.min_lift, args.max_k)
        n_games, n_rules = len(model.rule_games), len(model.rules)
        configs = {f"alpha={a}": {"alpha": a} for a in args.alpha}
        res = evaluate_configs(model, train, samples, hidden, pop, configs, args.n)
        for a in args.alpha:
            table.append((ms, a, n_games, n_rules, res[f"alpha={a}"]["mean"]))
        print(f"min support {ms}: {n_rules:,} rules over {n_games} games, "
              f"{len(configs)} alphas evaluated in {time.perf_counter() - t:.0f} s", flush=True)

    best = max(table, key=lambda r: r[4][args.primary])
    print(f"\n{'min sup':>8} {'alpha':>9} {'rules':>9} {'norm. hit-rate':>15} {'NDCG@' + str(args.n):>8} "
          f"{'divers.':>8} {'popul.':>7}")
    for ms, a, ng, nr, m in table:
        mark = "  <- best" if (ms, a) == best[:2] else ""
        print(f"{ms:>8} {str(a):>9} {nr:>9,} {m['nrecall']:>15.4f} {m['ndcg']:>8.4f} {m['diversity']:>8.1f} "
              f"{m['popularity']:>7.3f}{mark}")
    print(f"\nbest on validation ({args.primary}): min support = {best[0]}, alpha = {best[1]}")

    L = ["# Association-rule recommender: parameter choice on validation players", "",
         f"Generated on {datetime.now():%Y-%m-%d %H:%M}.", "", "## Setup", "",
         f"- data: {Path(args.data).name}; VALIDATION players (seed {args.seed}), drawn outside the test split of "
         "evaluate.py: " + ", ".join(f"{k}: {len(v)}" for k, v in samples.items()),
         f"- {args.hide:.0%} of their games hidden, {args.n} recommendations; values = unweighted mean over the slices",
         f"- min confidence {args.min_conf}, min lift {args.min_lift}, itemsets up to {args.max_k} games",
         f"- selection metric: {args.primary}", "",
         f"**Best: min support = {best[0]}, alpha = {best[1]}** "
         f"(normalized hit-rate {best[4]['nrecall']:.4f}, NDCG@{args.n} {best[4]['ndcg']:.4f})", "",
         "| min support | alpha | frequent games in rules | rules | normalized hit-rate | hit-rate | "
         f"precision@{args.n} | recall@{args.n} | NDCG@{args.n} | diversity | mean popularity |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ms, a, ng, nr, m in table:
        b = "**" if (ms, a) == best[:2] else ""
        L.append(f"| {ms} | {b}{a}{b} | {ng} | {nr:,} | {m['nrecall']:.4f} | {m['hit_rate']:.4f} | {m['precision']:.4f} "
                 f"| {m['recall']:.4f} | {m['ndcg']:.4f} | {m['diversity']:.1f} | {m['popularity']:.3f} |")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(args.csv, "w", encoding="utf-8") as f:
        f.write("min_support,alpha,rule_games,rules," + ",".join(METRICS) + "\n")
        for ms, a, ng, nr, m in table:
            f.write(f"{ms},{a},{ng},{nr}," + ",".join(f"{m[k]:.4f}" for k in METRICS) + "\n")
    print(f"Results sheet written to {args.report} and {args.csv}")


if __name__ == "__main__":
    main()
