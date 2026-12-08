import re
import shutil
import tempfile
import zipfile

import matched_results
import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
METHODS = {"random":"Random", "banditron":"Banditron", "linucb":"LinUCB",
           "cts":"CTS", "nb2":"NB2", "nb3":"NB3", "offset":"Aligned NB2", "nb2_exp3s":"NB2 + EXP3.S"}
PALETTE = {"random":"#727981","banditron":"#8f6226","linucb":"#4586a3","cts":"#846ea5",
           "nb2":"#153b62","nb3":"#db6b32","offset":"#007e72","nb2_exp3s":"#ba6533"}
STYLE = {"random":":","banditron":"--","linucb":"-.","cts":(0,(4,1,1,1,1,1)),"nb2":"-","nb3":"-"}
CONDITIONS = {"stationary":"Fixed labels","cyclic":"One rotation","swap":"Two-label swap"}
PUBLISHED = {"banditron":57., "linucb":72., "cts":73., "nb2":76., "nb3":73.}
WONG = {"banditron":59.6, "linucb":71.9, "cts":71.9, "nb2":75.2, "nb3":73.0}

def write_csv(name, rows):
    with (OUT / name).open("w", newline = "", encoding = "utf8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def write_table(name, rows):
    (PAPER / name).write_text("\n".join(" & ".join(row) + r" \\" for row in rows) + "\n")

def checked_counts(a, rounds):
    a = np.asarray(a)
    assert a.shape == (rounds // BLOCK,)
    assert np.all((a >= 0) & (a <= BLOCK) & (a == a.astype(int)))
    return a.astype(np.int64)

def macro_text(numbers):
    return "".join(r"\newcommand{" + "\\" + k + "}{" + str(v) + "}\n" for k,v in numbers.items())

def paired_interval(x):
    x = np.asarray(x, dtype=float)
    margin = student.ppf(.975, len(x) - 1) * x.std(ddof = 1) / np.sqrt(len(x))
    return x.mean() - margin, x.mean() + margin

def signflip(x):
    x = np.asarray(x, dtype = np.int64)
    draws = [abs(np.dot(x,s)) for s in itertools.product((-1, 1),repeat = len(x))]
    return float(np.mean(np.asarray(draws) >= abs(x.sum())))

def save_figure(fig, name):
    fig.savefig(PAPER / (name + ".pdf"), bbox_inches= "tight", pad_inches = .06)
    fig.savefig(OUT / (name + ".png"),dpi = 190, bbox_inches = "tight", pad_inches = .06)
    plt.close(fig)

def reproduction(runs = None):
    source = HERE / "reconstruction"
    cfg = json.loads((source / "config.json").read_text())
    total, seeds = cfg["rounds"], cfg["seeds"]
    assert cfg["reference_accuracy"] == RHO and cfg["record_every"] == BLOCK
    series, rows, totals = {}, [], []
    with np.load(source / "block_rewards.npz", allow_pickle=False) as saved:
        for condition in cfg["scenarios"]:
            for method in cfg["methods"]:
                if runs is None:
                    matrix = saved[f"{condition}_{method}"].astype(np.int64)
                else:
                    rows_by_seed = []
                    for seed in seeds:
                        with np.load(runs/f"{condition}_{method}_{seed}.npz", allow_pickle=False) as fresh:
                            assert int(fresh["rounds"]) == total and int(fresh["seed"]) == seed
                            assert str(fresh["condition"]) == condition and str(fresh["method"]) == method
                            rows_by_seed.append(checked_counts(fresh["counts"], total))

                    matrix = np.stack(rows_by_seed)
                assert matrix.shape == (len(seeds), total // BLOCK)
                assert np.all((matrix >= 0) & (matrix <= BLOCK))
                series[condition, method] = matrix
                for seed, counts in zip(seeds, matrix):
                    rows.append(dict(condition = condition, method = method, seed = seed, rounds = total,
                                     total_correct = int(counts.sum()), tail_accuracy = 100 * counts[-100:].mean()/BLOCK,
                                     shortfall = RHO * total - counts.sum()))
                totals.append(dict(condition = condition, method = method,
                                   tail_accuracy = 100 * matrix[:, -100:].mean()/BLOCK,
                                   shortfall = RHO * total - matrix.sum(axis = 1).mean()))
                
    write_csv("reproduction_seeds.csv",rows)
    write_csv("reproduction_means.csv",totals)
    table = []

    for method in cfg["methods"]:
        stat = series["stationary", method]
        drift = series["cyclic",method]
        np.testing.assert_array_equal(stat[:,:500], drift[:,:500])
        table.append([METHODS[method],f"{PUBLISHED[method]:.0f}" if method in PUBLISHED else "--",
                      f"{WONG[method]:.1f}" if method in WONG else "--",
                      f"{stat[:,-100:].mean()/10:.1f}", f"{(RHO*total-stat.sum(axis=1).mean())/1000:.1f}",
                      f"{(RHO*total-drift.sum(axis=1).mean())/1000:.1f}"])
        
    write_table("reproduction_rows.tex",table)
    readings_path = source / "published_pixels.csv"
    with readings_path.open() as f:
        published = list(csv.DictReader(f))
    comparisons = []
    fig, axes = plt.subplots(1, 2, figsize = (7.1,2.74), sharey = True, layout = "constrained")
    t = np.arange(total//BLOCK + 1) * BLOCK
    for ax, condition in zip(axes,["stationary","cyclic"]):
        ax.set_title("(a) Fixed labels" if condition == "stationary" else "(b) Repeated label rotations", loc="left")
        if condition=="cyclic":
            for x in np.arange(cfg["drift_period"], total, cfg["drift_period"]):
                ax.axvline(x/1e6, color ="#d4d8da",lw = .7,zorder = 0)

        for method in cfg["methods"]:
            reward = np.r_[0,series[condition,method].mean(axis = 0).cumsum()]
            regret = RHO * t - reward
            ax.plot(t / 1e6, regret / 1e6, label = "Uniform random" if method == "random" else METHODS[method], c = PALETTE[method], ls = STYLE[method], lw = 1.6 if method in ("nb2","nb3") else 1.)
            for row in published:
                if row["scenario"] == condition and method in ("nb2", "nb3"):
                    zero, top = (202, 9) if condition == "stationary" else (200, 10)
                    n = int(row["rounds"])
                    value = 2_000_000 * (zero - float(row[method + "_y"])) / (zero-top)
                    ax.scatter(n / 1e6, value / 1e6, s = 20, marker = "o" if method == "nb2" else "s",
                               edgecolor = PALETTE[method], facecolor = "white", linewidth = .9, zorder = 8, clip_on = False)
                    comparisons.append(dict(condition = condition, method = method, rounds = n, paper_approx = value,
                                            reconstructed_shortfall = regret[n//BLOCK], difference = regret[n//BLOCK] - value))
        ax.set(xlim = (0,2.53), ylim = (0,2.03), xlabel = "Decision round (millions)", xticks = [0,.5,1,1.5,2,2.5])
        ax.grid(axis = "y", alpha = .22)

    axes[0].set_ylabel("Cumulative reward shortfall (millions)")
    handles,labels = axes[0].get_legend_handles_labels()
    for method,marker in [("nb2","o"), ("nb3","s")]:
        handles.append(Line2D([], [], marker = marker, ls = "none", markerfacecolor = "white", markeredgecolor = PALETTE[method], markersize = 4))
        labels.append(METHODS[method] + " (2014 study)")
    fig.legend(handles, labels, loc = "outside lower center", ncol = 4, frameon = False)
    save_figure(fig, "figure1")
    write_csv("published_comparison.csv", comparisons)
    errors=[]
    for condition in ("stationary","cyclic", "both"):
        group=[r for r in comparisons if condition == "both" or r["condition"] == condition]
        errors.append(dict(condition = condition, points = len(group),
                           mean_absolute_gap = np.mean([abs(r["difference"]) for r in group])))
    write_csv("curve_agreement.csv", errors)
  
    published_tail = {
        "stationary": {"nb2": 75.2, "nb3": 73.0, "linucb": 71.9, "cts": 71.9, "banditron": 59.6},
        "cyclic": {"nb2": 68.3, "nb3": 61.6, "linucb": 67.8, "cts": 62.5, "banditron": 57.7},
    }
    paired, report = [], []
    block_matches = block_total = 0
    with np.load(source/"wong_reference.npz", allow_pickle=False) as reference:
        for (condition, method), matrix in series.items():
            ref = reference[f"{condition}_{method}"].astype(np.int64)
            assert ref.shape == matrix.shape
            for seed, our, wong in zip(seeds, matrix, ref):
                delta = our-wong
                count = int(np.count_nonzero(delta == 0))
                block_matches += count
                block_total += len(delta)
                paired.append(dict(condition = condition, method = method, seed = seed,
                                   matching_blocks = count, blocks = len(delta),
                                   cumulative_correct_difference = int(delta.sum()),
                                   whole_accuracy_gap_pp = 100 * delta.sum() / total,
                                   final_100k_gap_pp= delta[-100:].sum() / 1000,
                                   first_different_block =(int(np.flatnonzero(delta)[0]) + 1 if np.any(delta) else ""),
                                   max_abs_cumulative_difference = int(np.max(np.abs(delta.cumsum())))))
                
            tail = matrix[:, -100:].mean()/10
            published_value = published_tail[condition].get(method)
            report.append(dict(condition = condition, method = method, our_three_seed_tail_pct = tail,
                               wong_same_three_seed_tail_pct = ref[:, -100:].mean()/10,
                               wong_published_ten_seed_tail_pct = published_value,
                               published_gap_pp = tail - published_value if published_value is not None else ""))
            
    write_csv("same_seed_implementation_check.csv", paired)
    write_csv("wong_report_comparison.csv", report)
    neural = {method: RHO * total - series["cyclic",method].sum(axis = 1).mean() for method in ("nb2","nb3")}
    numbers = {("baseTwo" if m == "nb2" else "baseThree"):f"{series['stationary', m][:, -100:].mean() / 10:.1f}" for m in ("nb2", "nb3")}
    neural_pairs = [r for r in paired if r["method"] in ("nb2","nb3")]
    numbers.update(ownRotTwo=f"{neural['nb2']:,.0f}", ownRotThree = f"{neural['nb3']:,.0f}",
                   neuralMatches=f"{sum(r['matching_blocks'] for r in neural_pairs):,}",
                   neuralBlocks=f"{sum(r['blocks'] for r in neural_pairs):,}",
                   matchedBlockCount=f"{block_matches:,}", totalBlockCount=f"{block_total:,}",
                   largestWholeGap=f"{max(abs(r['whole_accuracy_gap_pp']) for r in paired):.3f}",
                   originalMeanGap=f"{errors[-1]['mean_absolute_gap']:,.0f}",
                   rotLateTwo=f"{series['cyclic','nb2'][:,-100:].mean() / 10:.1f}",
                   rotLateThree=f"{series['cyclic','nb3'][:,-100:].mean() / 10:.1f}")
    return numbers


def eval_data():
    cfg = CFG["evaluation"]
    all_data, short, rows = {},[],[]
    for seed in cfg["seeds"]:
        common_order = None
        for cond in cfg["conditions"]:
            for method in cfg["policies"] + (["nb2_exp3s"] if cond == "cyclic" else []):
                with np.load(HERE / f"results/evaluation/{cond}_{method}_{seed}.npz") as z:
                    r = checked_counts(z["rew"], cfg["rounds"])
                    order = (str(z["order_sha"]), int(z["start"]))
                    if common_order is None:
                        common_order = order
                    assert common_order == order
                    if method == "offset":
                        assert z["actions"].shape == z["offsets"].shape == (cfg["rounds"],)
                        assert np.max(z["actions"]) < 7 and np.max(z["offsets"]) < 7
                all_data.setdefault((cond,method),[]).append(r)
                rows.append(dict(condition = cond, method = method, seed = seed, rounds = cfg["rounds"],
                                 correct = int(r.sum()) ,correct_before = int(r[:500].sum()), first_10000_after = int(r[500:510].sum()),
                                 correct_after = int(r[500:].sum()), tail_100k_correct = int(r[-100:].sum())))
                
        with np.load(HERE / f"results/evaluation/short_h4_{seed}.npz") as z:
            assert (str(z["order_sha"]), int(z["start"])) == common_order
            pair = [checked_counts(z[k], CFG["memory_transfer"]["rounds"]) for k in ("reference","rew")]
        common_blocks = CFG["memory_transfer"]["period"]//BLOCK
        np.testing.assert_array_equal(pair[0][:common_blocks], all_data["stationary", "nb2"][-1][:common_blocks])
        short.append(pair)

    for k, value in all_data.items():
        all_data[k] = np.stack(value)

    for meth in cfg["policies"]:
        prefix = all_data["stationary" , meth][:,:500]
        for cond in ("cyclic","swap"):
            np.testing.assert_array_equal(prefix, all_data[cond,meth][:,:500])
    write_csv("evaluation_seeds.csv", rows)
    return all_data, np.stack(short)

def evaluate():
    a,short = eval_data()
    rows,table = [],[]
    setups = [("cyclic", "nb2"), ("cyclic", "nb2_exp3s"), ("stationary", "nb2"), ("swap", "nb2")]
    macros = {}
    point_rows = []
    for cond, base in setups:
        ref, ext = a[cond, base], a[cond, "offset"]
        d = (ext - ref).sum(axis = 1)
        low, high = paired_interval(d)
        p = signflip(d)
        rows.append(dict(condition = cond,baseline = base, reference_accuracy_pct = ref.mean() / 10, aligned_accuracy_pct= ext.mean() / 10,
                         mean_additional_correct = d.mean(), ci_low = low, ci_high = high, positive_seeds = int((d>0).sum()),
                         signflip_p = p if (cond,base) == setups[0] else "", ref_10k_pct = ref[:,500:510].mean() / 10,
                         aligned_10k_pct = ext[:,500:510].mean() / 10))
        table.append([CONDITIONS[cond], METHODS[base], f"{ref.mean()/10:.2f}", f"{ext.mean()/10:.2f}", f"{d.mean()/1000:+.1f}", f"[{low/1000:+.1f}, {high/1000:+.1f}]"])
        if base == "nb2":
            for seed, value in zip(CFG["evaluation"]["seeds"],d):
                point_rows.append(dict(condition = cond, seed = seed, additional_correct = int(value)))
        if (cond, base) == setups[0]:
            macros.update(gain = f"{d.mean():,.0f}", gainLo = f"{low:,.0f}", gainHi= f"{high:,.0f}" , wins = str(sum(d>0)),
                          pval = f"{p:.4f}", refAcc = f"{ref.mean()/10:.2f}" , extAcc = f"{ext.mean()/10:.2f}",
                          refEarly = f"{ref[:,500:510].mean()/10:.1f}", extEarly = f"{ext[:,500:510].mean()/10:.1f}")
            
    write_csv("evaluation_contrasts.csv", rows)
    write_csv("seed_differences.csv", point_rows)
    write_table("contrast_rows.tex", table)
    sr = short.sum(axis=2)
    d = sr[:,1]-sr[:,0]
    low,high = paired_interval(d)
    short_rows = [dict(seed = s, nb2_correct = int(i), h4_correct = int(j), difference = int(j - i)) for s, (i,j) in zip(CFG["evaluation"]["seeds"], sr)]
    write_csv("memory_transfer.csv", short_rows)
    macros.update(hFour = f"{100 * sr[:,1].mean()/9000:.1f}", shortNb = f"{100*sr[:,0].mean()/9000:.1f}", shortGain = f"{d.mean():+,.0f}", shortLo = f"{low:+,.0f}", shortHi = f"{high:+,.0f}")
    fig,ax = plt.subplots(1,2,figsize = (7.1,2.85), layout = "constrained")
    ticks = np.arange(1001)
    for method in ["nb2", "nb2_exp3s", "offset"]:
        mean = a["cyclic", method].mean(axis=0)
        ax[0].plot(np.arange(10, 1001, 10) - 5, 
                   mean.reshape(-1, 10).mean(axis=1)/10, 
                   label = METHODS[method],
                   c = PALETTE[method], 
                   ls = {"nb2":"--", "nb2_exp3s":":", "offset":"-"}[method],
                   lw = 1.55)
        
    for cond, c, ls in [("stationary", "#777f89", "--"), ("swap", "#b27731", "-."), ("cyclic", PALETTE["offset"], "-")]:
        diff = (a[cond,"offset"] - a[cond,"nb2"]).cumsum(axis = 1) / 1000
        ax[1].plot(ticks,
                   np.r_[0,diff.mean(axis=0)],
                   label = {"stationary": "Fixed labels", "cyclic": "Single label rotation", "swap": "Two-label swap"}[cond], c = c, ls = ls, lw = 1.6)
    ax[0].set(title = "(a) Accuracy under a single rotation", ylabel = "Classification accuracy (%)", ylim = (0,100))
    ax[1].set(title = "(b) Cumulative effect of label alignment", ylabel = "Difference in correct predictions (thousands)")

    for axis in ax:
        axis.axvline(500, c = "#555", lw = .9, ls = "--", zorder = 0)
        axis.grid(axis = "y", alpha= .22)
        axis.set(xlabel = "Decision round (thousands)", xlim = (0, 1000), xticks = [0, 250, 500, 750, 1000])
        axis.legend(frameon = False, loc = "best", fontsize = 7)
    save_figure(fig, "alignment")
    return macros


def short_table():
    with (HERE / "short_runs.csv").open(newline = "") as f:
        rows = list(csv.DictReader(f))
    designs = [("repeated_short", "cyclic", "Two rotations"), ("single_short", "cyclic", "One rotation"), ("single_short", "swap", "Two-label swap")]
    lines = []
    for design, condition, label in designs:
        runs = [r for r in rows if (r["design"], r["condition"]) == (design, condition)]
        assert len({r["seed"] for r in runs}) == len(runs) == 8
        cells = [label]
        for method in ("nb2", "nb3", "aligned_nb2", "h4"):
            value = np.mean([100 * int(r[method + "_correct"]) / int(r["rounds"]) for r in runs])
            cell = f"{value:.2f}"
            cells.append(r"\textbf{" + cell + "}" if method == "h4" else cell)
        lines.append(cells)
    write_table("short_four_rows.tex", lines)


def build(figure1_runs=None):
    global HERE, CFG, OUT, PAPER, BLOCK, RHO
    root = Path(__file__).resolve().parent
    destination = root / "rebuilt"
    destination.mkdir(exist_ok = True)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(root/"records.zip") as records:
        HERE = Path(tmp)
        records.extractall(HERE)
        CFG = json.loads((HERE/"protocol.json").read_text())
        BLOCK, RHO = CFG["metrics"]["block"], CFG["metrics"]["paper_proxy_reference"]
        OUT = destination / "results"
        OUT.mkdir(exist_ok = True)
        PAPER = HERE / "generated"
        PAPER.mkdir()
        plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.titleweight":"semibold",
                             "axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans",
                             "pdf.fonttype":42,"legend.fontsize":7})
        numbers = reproduction(figure1_runs)
        numbers.update(evaluate())
        (PAPER/"numbers.tex").write_text(macro_text(numbers))
        _, means, gains, curve = matched_results.summarize(HERE, HERE/"results/h4_long")
        matched_results.write_tables(PAPER, means, gains)
        matched_results.save_csv(OUT/"matched_accuracy.csv", means)
        matched_results.save_csv(OUT/"matched_gains.csv", gains)
        with plt.rc_context({"font.family":"DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}):
            matched_results.plot_learning(PAPER, OUT, curve)
        short_table()
        tables = destination / "tables"
        tables.mkdir(exist_ok = True)
        for table in PAPER.glob("*.tex"):
            shutil.copyfile(table, tables/table.name)
        for figure in PAPER.glob("*.pdf"):
            shutil.copyfile(figure, destination/figure.name)
        manuscript = root/"paper/main.tex"
        if manuscript.exists():
            source = manuscript.read_text(encoding="utf8")
            for table in PAPER.glob("*.tex"):
                marker = rf"(?ms)(^% BEGIN {table.stem}$).*?(^% END {table.stem}$)"
                body = table.read_text(encoding="utf8").rstrip()
                source, count = re.subn(marker, lambda m: m[1] + "\n" + body + "\n" + m[2], source)
                assert count == 1, table.name
            (destination/"main.tex").write_text(source, encoding="utf8")
            shutil.copyfile(root/"paper/references.bib", destination/"references.bib")
    print("Rebuilt the result tables and three figures in", destination)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--figure1-runs", type = Path, help = "Rebuild from simulated Figure 1 record")
    build(cli.parse_args().figure1_runs)
