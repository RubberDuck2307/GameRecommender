"""Figures of the collaborative-filtering comparison, made from the result files (no model is trained here,
except the most-popular baseline on the validation players, which takes a few seconds).

Figures (collaborative_filtering/figures/, .png and .pdf):
  comparison_by_slice      normalized hit-rate of the 3 methods per slice of library size (test players, 95% CI)
  diversity_by_slice       distinct games recommended by the 3 methods per slice of library size (test players)
  paired_differences       similar items (LSH user-user) minus the other methods, player by player (test players, 95% CI)
  accuracy_vs_diversity    accuracy against diversity and popularity of the recommendations, for every k of
                           similar items (LSH user-user) and every alpha of frequent itemsets (validation players)
  k_sensitivity            similar items: accuracy and diversity against the number of neighbors k (validation)
  lsh_tradeoff             LSH settings: share of the exact neighbors' similarity found, and accuracy, against the
                           query time (validation)
  lambda_in_buckets        effect of keeping the penalty λ out of the LSH buckets, for players with 2-4 games

Inputs: reports/compare.csv and reports/compare_paired.csv (compare.py), similar_items/reports/tune_k.csv
(tune_model.py with the k grid) and tune_lsh.csv, frequent_itemsets/reports/tune.csv.

Usage: python collaborative_filtering/plots.py
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
FIG_DIR = HERE / "figures"
REPORTS = HERE / "reports"
SI_REPORTS = HERE / "similar_items" / "reports"
FI_REPORTS = HERE / "frequent_itemsets" / "reports"

# ---- style: one color per method, the same in every figure (validated categorical palette, slots 1-3) ----
# names of the methods, as written by compare.py
SIMILAR_ITEMS = "similar items (LSH user-user)"
FREQUENT_ITEMSETS = "frequent itemsets (association rules)"
POPULAR = "most popular"
COLORS = {SIMILAR_ITEMS: "#257de0", FREQUENT_ITEMSETS: "#f47230", POPULAR: "#00b894"}
# neutral gray for a superseded variant (not a method)
GRAY = "#9c9c9c"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#c9c9c9"
SLICE_LABELS = {"2-4": "2-4", "5-9": "5-9", "10-19": "10-19", "20-49": "20-49", "50-": "50+", "mean": "mean"}
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": AXIS,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linestyle": "-", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 6, "figure.dpi": 100,
    "savefig.facecolor": "white", "axes.facecolor": "white", "axes.titlesize": 11, "axes.titleweight": "bold",
})


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chosen_k():
    """Number of neighbors k of the LSH user-user model (K_NEIGHBORS in similar_items/model.py)."""
    # frequent_itemsets.evaluate loads similar_items/model.py under the module name "model"
    from frequent_itemsets.evaluate import lsh  # noqa: F401
    return sys.modules["model"].K_NEIGHBORS


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.png / .pdf")


def comparison_by_slice():
    rows = read_csv(REPORTS / "compare.csv")
    methods = [POPULAR, FREQUENT_ITEMSETS, SIMILAR_ITEMS]
    slices = [r["slice"] for r in rows if r["method"] == methods[0] and r["slice"] != "mean"]
    val = {(r["method"], r["slice"]): (float(r["nrecall"]), float(r["nrecall_ci"])) for r in rows}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(slices))
    width = 0.26
    for i, m in enumerate(methods):
        y = [val[(m, s)][0] for s in slices]
        ci = [val[(m, s)][1] for s in slices]
        # 2 px gap between adjacent bars: bars slightly narrower than their slot
        ax.bar(x + (i - 1) * width, y, width * 0.94, color=COLORS[m], label=m)
        ax.errorbar(x + (i - 1) * width, y, yerr=ci, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2.5)
    ax.set_xticks(x, [f"{SLICE_LABELS[s]} games" for s in slices])
    ax.set_ylabel("normalized hit-rate (test)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(v[0] + v[1] for v in val.values()) * 1.08)
    ax.set_title("Accuracy per library size (95% confidence intervals)", loc="left")
    # legend below the plot: the method names are long
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "comparison_by_slice")


def diversity_by_slice():
    rows = read_csv(REPORTS / "compare.csv")
    methods = [POPULAR, FREQUENT_ITEMSETS, SIMILAR_ITEMS]
    slices = [r["slice"] for r in rows if r["method"] == methods[0] and r["slice"] != "mean"]
    val = {(r["method"], r["slice"]): float(r["diversity"]) for r in rows}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(slices))
    width = 0.26
    for i, m in enumerate(methods):
        y = [val[(m, s)] for s in slices]
        # 2 px gap between adjacent bars: bars slightly narrower than their slot
        bars = ax.bar(x + (i - 1) * width, y, width * 0.94, color=COLORS[m], label=m)
        # the counts differ by a factor of more than 20: each bar carries its value
        ax.bar_label(bars, [f"{v:.0f}" for v in y], padding=2, fontsize=8, color=TEXT2)
    ax.set_xticks(x, [f"{SLICE_LABELS[s]} games" for s in slices])
    ax.set_ylabel("distinct games recommended (test)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(val.values()) * 1.12)
    ax.set_title("Diversity per library size (distinct games in the top-10 lists of 500 players)", loc="left")
    # legend below the plot: the method names are long
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "diversity_by_slice")


def paired_differences():
    rows = read_csv(REPORTS / "compare_paired.csv")
    pairs = [(SIMILAR_ITEMS, FREQUENT_ITEMSETS), (SIMILAR_ITEMS, POPULAR)]
    metrics = [("nrecall", "normalized hit-rate"), ("ndcg", "NDCG@10")]
    slices = list(dict.fromkeys(r["slice"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (metric, mname) in zip(axes, metrics):
        for j, (a, b) in enumerate(pairs):
            d = {r["slice"]: r for r in rows if r["metric"] == metric and r["A"] == a and r["B"] == b}
            # rows from top (2-4) to bottom (mean), the two comparisons slightly offset
            y = np.arange(len(slices))[::-1] + (0.15 if j == 0 else -0.15)
            mu = np.array([float(d[s]["difference"]) for s in slices])
            lo = np.array([float(d[s]["ci_low"]) for s in slices])
            hi = np.array([float(d[s]["ci_high"]) for s in slices])
            ax.hlines(y, lo, hi, color=COLORS[b], linewidth=2)
            ax.plot(mu, y, "o", color=COLORS[b], markersize=6, label=f"similar items − {b.split(' (')[0]}")
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.set_xlabel(f"difference of {mname}")
        ax.grid(axis="y", visible=False)
        ax.set_title(mname, loc="left")
    axes[0].set_yticks(np.arange(len(slices))[::-1], [f"{SLICE_LABELS[s]} games" if s != "mean" else "mean"
                                                       for s in slices])
    # legend below the panels, so that it never hides a row
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=9)
    fig.suptitle("Similar items (LSH user-user) minus the other methods, player by player (test, 95% CI)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "paired_differences")


def popular_on_validation():
    """Most-popular baseline on the validation players (mean over the slices): nrecall, diversity, popularity."""
    from data_preparation.dataset import DATA
    from frequent_itemsets.evaluate import evaluate, lsh
    from frequent_itemsets.model import PopularRecommender
    X, _ = lsh.load_data(DATA, 0)
    train, samples, hidden = lsh.validation_split(X, lsh.DEFAULT_SLICES, 500, 0.2, 1)
    pop = PopularRecommender(train)
    return evaluate(pop, train, samples, hidden, pop.pop, 10)["mean"]


def accuracy_vs_diversity(k_rows, popular):
    rules = [r for r in read_csv(FI_REPORTS / "tune.csv") if r["min_support"] == "0.02" and r["alpha"] != "interest"]
    rules.sort(key=lambda r: float(r["alpha"]))
    uu = sorted(k_rows, key=lambda r: int(r["k"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (xcol_uu, xcol_ru, popkey, xlabel) in zip(axes, [
            ("mean diversity", "diversity", "diversity", "distinct games recommended (mean per slice)"),
            ("mean popularity", "popularity", "popularity", "mean popularity of the recommended games")]):
        xu = [float(r[xcol_uu]) for r in uu]
        yu = [float(r["mean nrecall"]) for r in uu]
        ax.plot(xu, yu, "-o", color=COLORS[SIMILAR_ITEMS], label="similar items (k)")
        xr = [float(r[xcol_ru]) for r in rules]
        yr = [float(r["nrecall"]) for r in rules]
        ax.plot(xr, yr, "-o", color=COLORS[FREQUENT_ITEMSETS], label="frequent itemsets (α)")
        ax.plot(popular[popkey], popular["nrecall"], "X", color=COLORS[POPULAR], markersize=9,
                label="most popular")
        # selective direct labels: a few k and α values, the chosen ones in bold (offsets avoid the plateau points)
        ck = str(chosen_k())
        k_offsets = {"10": (6, -4), "30": (6, -12), ck: (0, -16), "800": (-6, 8)}
        for r, xv, yv in zip(uu, xu, yu):
            if r["k"] in k_offsets:
                dx, dy = k_offsets[r["k"]]
                ax.annotate(f"k={r['k']}", (xv, yv), textcoords="offset points", xytext=(dx, dy), fontsize=8,
                            color=TEXT, ha="center" if r["k"] in (ck, "800") else "left",
                            fontweight="bold" if r["k"] == ck else "normal")
                if r["k"] == ck:
                    ax.plot(xv, yv, "o", markersize=11, markerfacecolor="none", markeredgecolor=TEXT,
                            markeredgewidth=1.3)
        for r, xv, yv in zip(rules, xr, yr):
            if r["alpha"] in ("0.0", "0.5", "0.8", "1.0"):
                # α = 1 is next to α = 0.8: its label goes above-left (left panel, where the most-popular
                # marker is below) or below (right panel)
                if r["alpha"] == "1.0":
                    dxy, ha = ((-6, 6), "right") if ax is axes[0] else ((0, -14), "center")
                else:
                    dxy, ha = (5, 4), "left"
                ax.annotate(f"α={float(r['alpha']):g}", (xv, yv), textcoords="offset points", xytext=dxy,
                            fontsize=8, color=TEXT, ha=ha, fontweight="bold" if r["alpha"] == "0.8" else "normal")
                if r["alpha"] == "0.8":
                    ax.plot(xv, yv, "o", markersize=11, markerfacecolor="none", markeredgecolor=TEXT,
                            markeredgewidth=1.3)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("normalized hit-rate (validation)")
    axes[0].set_title("more varied →", loc="right")
    axes[1].set_title("← less mainstream", loc="left")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Accuracy against diversity of the recommendations (chosen settings circled)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "accuracy_vs_diversity")


def k_sensitivity(k_rows):
    rows = sorted(k_rows, key=lambda r: int(r["k"]))
    k = [int(r["k"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for ax, col, ylabel, title in [
            (axes[0], "mean nrecall", "normalized hit-rate (validation)", "Accuracy"),
            (axes[1], "mean diversity", "distinct games recommended", "Diversity (mean per slice)")]:
        y = [float(r[col]) for r in rows]
        ax.plot(k, y, "-o", color=COLORS[SIMILAR_ITEMS])
        i = k.index(chosen_k())
        ax.plot(k[i], y[i], "o", markersize=11, markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.5)
        ax.annotate(f"k = {k[i]} (chosen)", (k[i], y[i]), textcoords="offset points", xytext=(8, -14 if col ==
                    "mean nrecall" else 8), fontsize=8, color=TEXT)
        ax.set_xscale("log")
        # labeled ticks only where they do not collide on the log scale
        ticks = [v for v in k if v in (10, 20, 50, 150, 500)]
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.minorticks_off()
        ax.set_xlabel("number of neighbors k (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
    fig.suptitle("Similar items (LSH user-user): more neighbors, more accurate up to a plateau, but less varied", x=0.01,
                 ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "k_sensitivity")


def lsh_tradeoff():
    rows = read_csv(SI_REPORTS / "tune_lsh.csv")

    def short(name):
        if name.startswith("exact"):
            return "exact"
        h, b = name.split(" hashes, ")[0].split()[-1], name.split(" bands")[0].split()[-1]
        r = name.split(" x ")[1].split()[0]
        return f"{h}/{b} (r={r})"

    # label positions (offset in points, alignment) for the crowded top-right corner; the others go to the right
    offsets = {"exact": ((0, -14), "center"), "240/120 (r=2)": ((0, 10), "center"),
               "120/60 (r=2)": ((4, -13), "left"), "60/60 (r=1)": ((0, 8), "center"),
               "120/120 (r=1)": ((0, -14), "center")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, col, ylabel, title in [
            (axes[0], "sim_recall", "share of the exact neighbors' similarity found", "Neighbors found"),
            (axes[1], "hit_rate", "hit-rate of the recommendations (validation)", "Accuracy")]:
        for r in rows:
            t, y, lab = float(r["query_ms"]), float(r[col]), short(r["configuration"])
            chosen = lab.startswith("240/120")
            exact = lab == "exact"
            ax.plot(t, y, "s" if exact else "o", color=TEXT if exact else COLORS[SIMILAR_ITEMS],
                    markersize=8 if chosen else 6)
            if chosen:
                ax.plot(t, y, "o", markersize=12, markerfacecolor="none", markeredgecolor=TEXT,
                        markeredgewidth=1.5)
            (dx, dy), ha = offsets.get(lab, ((6, -3), "left"))
            ax.annotate(lab, (t, y), textcoords="offset points", xytext=(dx, dy), fontsize=7.5, color=TEXT, ha=ha,
                        fontweight="bold" if chosen else "normal")
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_xlabel("query time per player (ms, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle("LSH settings (hashes/bands): 240/120 finds the strong neighbors, with the accuracy of the "
                 "exact search", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "lsh_tradeoff")


def lambda_in_buckets():
    # Test players with 2-4 games, uncleaned data, same parameters otherwise (k = 30, λ = 7.5, 120 hashes in
    # 60 bands, at least 5 games to be indexed). "λ in the buckets": first version of the model (a private
    # element of weight λ/2 added to every set before MinHash); "λ only in the ranking": final version.
    # Source: the evaluations of both versions, run on the same 500 players and hidden games.
    weightings = ["count", "idf"]
    old = {"no reco": [0.092, 0.220], "hit-rate": [0.378, 0.274]}
    new = {"no reco": [0.008, 0.004], "hit-rate": [0.450, 0.406]}
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    x = np.arange(len(weightings))
    w = 0.36
    for ax, key, ylabel, fmt in [(axes[0], "no reco", "players without any recommendation", "{:.1%}"),
                                 (axes[1], "hit-rate", "hit-rate", "{:.3f}")]:
        b1 = ax.bar(x - w / 2, old[key], w * 0.94, color=GRAY, label="λ in the buckets (first version)")
        b2 = ax.bar(x + w / 2, new[key], w * 0.94, color=COLORS[SIMILAR_ITEMS],
                    label="λ only in the ranking (final)")
        for bars in (b1, b2):
            for bar in bars:
                ax.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(x, [f"{w_} weights" for w_ in weightings])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(old[key] + new[key]) * 1.2)
        if key == "no reco":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_title("No recommendation", loc="left")
    axes[1].set_title("Accuracy", loc="left")
    # legend below the panels, so that it never hides a bar or its value
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=9)
    fig.suptitle("Players with 2-4 games: keeping λ out of the LSH buckets", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "lambda_in_buckets")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("Writing figures to", FIG_DIR)
    comparison_by_slice()
    diversity_by_slice()
    paired_differences()
    k_rows = read_csv(SI_REPORTS / "tune_k.csv")
    accuracy_vs_diversity(k_rows, popular_on_validation())
    k_sensitivity(k_rows)
    lsh_tradeoff()
    lambda_in_buckets()


if __name__ == "__main__":
    main()
