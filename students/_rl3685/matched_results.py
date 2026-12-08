import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(71, 79))
CONDITIONS = {"cyclic": "One rotation", "stationary": "Fixed labels", "swap": "Two-label swap"}
POLICIES = {"nb2": "NB2", "nb3": "NB3", "aligned_nb2": "Aligned NB2", "h4": "H4"}
BASELINES = ("nb2", "nb3")
BLOCK_SIZE = 1_000
ROUNDS = 1_000_000
BLOCKS = ROUNDS // BLOCK_SIZE
MIDPOINT = BLOCKS // 2
WINDOWS = {
    "whole": (0, BLOCKS),
    "first_9k": (0, 9),
    "first_half": (0, MIDPOINT),
    "last_10k_before_midpoint": (MIDPOINT - 10, MIDPOINT),
    "first_10k_after_midpoint": (MIDPOINT, MIDPOINT + 10),
    "second_half": (MIDPOINT, BLOCKS),
    "final_100k": (BLOCKS - 100, BLOCKS),
}


def save_csv(path, rows):
    with path.open("w", encoding = "utf-8", newline = "") as handle:
        writer = csv.DictWriter(handle, fieldnames = rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_seed(study, h4_records, seed):
    results = study / "results"
    streams = {}
    expected_order = None
    for condition in CONDITIONS:
        records = {
            "nb2": (results / "evaluation" / f"{condition}_nb2_{seed}.npz", "rew"),
            "nb3": (results / "nb3_followup" / f"long_{condition}_{seed}.npz", "nb3"),
            "aligned_nb2": (results / "evaluation" / f"{condition}_offset_{seed}.npz", "rew"),
            "h4": (h4_records / f"{condition}_{seed}.npz", "rew"),
        }
        streams[condition] = {}
        for method, (path, field) in records.items():
            with np.load(path, allow_pickle= False) as saved:
                order = (str(saved["order_sha"].item()), int(saved["start"].item()))
                if expected_order is not None and order != expected_order:
                    raise ValueError(f"different row order/starting index in {path}")
                expected_order = order
                if "seed" in saved and int(saved["seed"]) != seed:
                    raise ValueError(f"seed mismatch at {path}")
                if method == "h4" and "condition" in saved and str(saved["condition"].item()) != condition:
                    raise ValueError(f"condition mismatch at {path}")
                counts = saved[field]
                if counts.shape != (BLOCKS,) or not np.issubdtype(counts.dtype, np.integer):
                    raise ValueError(f"expecte {BLOCKS} block at {path}")
                if np.any(counts < 0) or np.any(counts > BLOCK_SIZE):
                    raise ValueError(f"reward count outside 0–{BLOCK_SIZE} ar {path}")
                streams[condition][method] = counts.astype(np.int64)

    for condition in CONDITIONS:
        for method in POLICIES:
            np.testing.assert_array_equal(
                streams[condition][method][:MIDPOINT], streams["stationary"][method][:MIDPOINT],
                err_msg = f"Seed {seed}, {method}: the {condition} prefix differs from fixed labels",
            )
    return streams


def paired_interval(points, family_size=1):
    mean = np.mean(points)
    sem = np.std(points, ddof = 1) / np.sqrt(len(points))
    half = t.ppf(1 - 0.05 / (2 * family_size), len(points) - 1) * sem
    return float(mean - half), float(mean + half)


def summarize(study, h4_records):
    seed_rows = []
    curve_totals = {c: {m: np.zeros(BLOCKS // 10, dtype=np.int64) for m in POLICIES}
                    for c in CONDITIONS}
    for seed in SEEDS:
        streams = load_seed(study, h4_records, seed)
        for condition, methods in streams.items():
            for method, blocks in methods.items():
                curve_totals[condition][method] += blocks.reshape(-1, 10).sum(axis=1)
            for window, (start, stop) in WINDOWS.items():
                row = dict(condition = condition, seed = seed, window = window,
                           start_round = start * BLOCK_SIZE + 1, end_round = stop * BLOCK_SIZE,
                           decisions = (stop - start) * BLOCK_SIZE)
                for method, blocks in methods.items():
                    row[f"{method}_correct"] = int(blocks[start:stop].sum())
                seed_rows.append(row)

    accuracy, gains = [], []
    for condition in CONDITIONS:
        for window in WINDOWS:
            rows = [r for r in seed_rows if r["condition"] == condition and r["window"] == window]
            denominator = rows[0]["decisions"]
            counts = {m: np.array([r[f"{m}_correct"] for r in rows], dtype=np.int64) for m in POLICIES}
            common = dict(condition  = condition, window= window, rounds_per_seed = denominator, seeds = len(rows))
            accuracy.append({**common, **{f"{m}_accuracy_pct": 100 * values.mean() / denominator for m, values in counts.items()}})
            for comparison in (*BASELINES, "aligned_nb2"):
                differences = counts["h4"] - counts[comparison]
                pp = 100 * differences / denominator
                low, high = paired_interval(pp)
                family_size = len(BASELINES) * len(CONDITIONS)
                family = window == "whole" and comparison in BASELINES
                tail_family = window == "final_100k" and comparison in BASELINES
                adjusted = paired_interval(pp, family_size) if family else ("", "")
                tail_adjusted = paired_interval(pp, family_size) if tail_family else ("", "")
                gains.append({**common, "comparison": comparison, "mean_additional_correct": differences.mean(),
                              "gain_pp": pp.mean(), "ci95_low_pp": low, "ci95_high_pp": high,
                              "simultaneous_family_size": family_size if family else "",
                              "simultaneous95_low_pp": adjusted[0], "simultaneous95_high_pp": adjusted[1],
                              "tail_simultaneous_family_size": family_size if tail_family else "",
                              "tail_simultaneous95_low_pp": tail_adjusted[0],
                              "tail_simultaneous95_high_pp": tail_adjusted[1],
                              "wins": int(np.count_nonzero(differences > 0)),
                              "ties": int(np.count_nonzero(differences == 0))})
                
    curve = []
    bin_size = 10 * BLOCK_SIZE
    for condition, methods in curve_totals.items():
        for index in range(ROUNDS // bin_size):
            row = dict(condition = condition, start_round = index * bin_size + 1,
                       end_round = (index + 1) * bin_size, rounds_per_seed = bin_size, seeds = len(SEEDS))
            for method, totals in methods.items():
                row[f"{method}_accuracy_pct"] = 100 * totals[index] / (len(SEEDS) * bin_size)
            curve.append(row)
    return seed_rows, accuracy, gains, curve


def write_tables(paper, accuracy, gains):
    means = {(r["condition"], r["window"]): r for r in accuracy}
    differences = {(r["condition"], r["comparison"]): r for r in gains if r["window"] == "whole"}
    for window, filename in (("whole", "matched_accuracy_rows.tex"), ("final_100k", "matched_tail_rows.tex")):
        lines = []
        for condition, label in CONDITIONS.items():
            row = means[condition, window]
            cells = [label] + [f"{row[m + '_accuracy_pct']:.2f}" for m in POLICIES]
            lines.append(" & ".join(cells) + r" \\")
        (paper / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")

    gain_lines = []
    for condition, label in CONDITIONS.items():
        cells = [label]
        for comparison in BASELINES:
            diff = differences[condition, comparison]
            low, high = diff["simultaneous95_low_pp"], diff["simultaneous95_high_pp"]
            cells.extend([f"{diff['gain_pp']:+.2f} [{low:+.2f}, {high:+.2f}]", f"{diff['wins']}/{diff['seeds']}"])
        gain_lines.append(" & ".join(cells) + r" \\")
    (paper / "matched_gain_rows.tex").write_text("\n".join(gain_lines) + "\n", encoding = "utf-8")


def plot_learning(paper, summary, curve):
    fig, axes = plt.subplots(1, 3, sharex = True, sharey = True, figsize = (7.05, 2.35), layout = "constrained")
    styles = {
        "nb2": ("#455d83", "-"), "nb3": ("#575757", (0, (3, 1.6))),
        "aligned_nb2": ("#178172", (0, (4.5, 1.5, 1.2, 1.5))), "h4": ("#ad4816", "-"),
    }
    for ax, condition in zip(axes, ("stationary", "cyclic", "swap")):
        rows = [r for r in curve if r["condition"] == condition]
        x = [(r["start_round"] + r["end_round"]) / (2 * ROUNDS) for r in rows]
        for method, (color, linestyle) in styles.items():
            y = [r[f"{method}_accuracy_pct"] for r in rows]
            ax.plot(x, y, color = color, 
                    linestyle = linestyle, 
                    linewidth = 1.15, 
                    label = POLICIES[method],
                    marker = "o" if method == "h4" else None, 
                    markevery = 10, 
                    markersize = 2.3)
        ax.axvline(.5, color = "#777777", dashes = (2, 2), linewidth = .8, zorder = 0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .5, 1], ["0", "0.5", "1.0"])
        ax.set_title({"stationary": "(a) Fixed labels", "cyclic": "(b) Single label rotation", "swap": "(c) Two-label swap"}[condition], loc = "left", fontsize = 9, fontweight = "bold", pad= 5)
        ax.tick_params(labelsize = 7, length = 2, pad = 3)
        ax.grid(axis = "y", color = "#e0e1e5", linewidth = .55)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Classification accuracy (%)", fontsize = 8)
    fig.supxlabel("Decision round (millions)", fontsize = 8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc = "outside upper center", ncols = 4, frameon = False, fontsize = 7, columnspacing = 1.8)
    fig.savefig(paper / "matched_learning.pdf", bbox_inches = "tight", pad_inches = .04, metadata = {"CreationDate": None})
    fig.savefig(summary / "matched_learning.png", dpi = 200, bbox_inches = "tight", pad_inches = .04)
    plt.close(fig)


