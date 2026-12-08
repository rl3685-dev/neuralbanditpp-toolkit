import argparse
import csv
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import t


def initialize(study, checkout, destination):
    global STUDY, OUT, DATA
    STUDY, OUT = study, destination
    sys.path.insert(0, str(study))
    from prepare import use_upstream
    use_upstream(checkout)
    from nbplus.data import load
    DATA = load("covtype")


def replay_rows(rows, targets, seed, block):
    from nbplus import algos, committee
    settings = algos.resolve({"algo": "nb3"})
    assert (settings["explore"], settings["prop"], settings["nb3_reward"])== ("eps", "own", "all")
    rewards, _, _, _ = committee.run_committee(
        DATA["idx"][rows], targets.astype(DATA["y"].dtype), np.arange(len(rows)), 0,
        len(rows), 0, DATA["K"], DATA["D"], np.array(settings["hidden"]),
        np.array(settings["lr"]), 2, 0,settings["gamma"], settings["gamma_model"],
        settings["alpha"], settings["ips_clip"], settings["p_drop"],
        settings["min_h_drop"], settings["S"], 0, 2, block, 7919 * seed + 17)
    return rewards


def simulate(seed, design):
    from nbplus import algos, data
    order, start = data.stream_order(len(DATA["y"]), seed)
    order_sha = hashlib.sha256(order.tobytes()).hexdigest()

    if design.startswith("long_"):
        condition = design.removeprefix("long_")
        with np.load(STUDY / f"results/evaluation/{condition}_offset_{seed}.npz") as z:
            assert str(z["order_sha"]) == order_sha and int(z["start"]) == start
            if condition == "swap":
                rows = np.take(order, np.arange(start, start + 1_000_000), mode = "wrap")
                targets = DATA["y"][rows].copy()
                targets[500_000:] = np.take([1, 0, 2, 3, 4, 5, 6], targets[500_000:])
                counts = (targets==z["actions"]).reshape(-1, 1000).sum(axis = 1)
                np.testing.assert_array_equal(counts, z["rew"])

        if condition == "swap":
            rr = {"nb3": replay_rows(rows, targets, seed, 1000)}
        else:
            drift = "none" if condition == "stationary" else "abrupt"
            settings = {"algo": "nb3", "T": 1_000_000, "period": 500_000,"drift": drift}
            rr = {"nb3": algos.run(settings, seed, DATA)["rew"]}

    elif design == "repeated_short":
        with np.load(STUDY / f"results/evaluation/short_h4_{seed}.npz") as z:
            assert str(z["order_sha"]) == order_sha and int(z["start"]) == start
        rr = {"nb3": algos.run({"algo": "nb3", "T": 9000, "period": 3000}, seed, DATA)["rew"]}
    else:
        rows = np.take(order, np.arange(start, start + 9000), mode= "wrap")
        rr = {}
        with np.load(STUDY / f"results/h4_followup/{seed}.npz") as z:
            np.testing.assert_array_equal(rows, z["rows"])
            for condition, permutation in (("cyclic", [1, 2, 3, 4, 5, 6, 0]), ("swap", [1, 0, 2, 3, 4, 5, 6])):
                targets = DATA["y"][rows].copy()
                targets[4500:] = np.take(permutation, targets[4500:])
                np.testing.assert_array_equal(targets, z[f"{condition}_targets"])
                rr[condition] = replay_rows(rows, targets, seed, 500)

        native = algos.run({"algo": "nb3", "T": 9000, "period": 4500, "block": 500}, seed, DATA)["rew"]
        np.testing.assert_array_equal(rr["cyclic"], native)
        np.testing.assert_array_equal(rr["cyclic"][:9], rr["swap"][ :9])
    dest = OUT / f"{design}_{seed}.npz"
    tmp = dest.with_name(f".{dest.stem}.{os.getpid()}.tmp.npz" )
    np.savez_compressed(tmp, order_sha = order_sha, start = start, **rr)
    os.replace(tmp, dest)
    return dest.name


def write_csv(path, records):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding = "utf-8", newline = "") as f:
        writer = csv.DictWriter(f, fieldnames = list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


DESIGNS = {
    "long_cyclic": (("cyclic",), range(71, 79), 1_000_000, 500_000, 1000, "aligned NB2"),
    "long_stationary": (("stationary",), range(71, 79), 1_000_000, 500_000, 1000, "aligned NB2"),
    "long_swap": (("swap",), range(71, 79), 1_000_000, 500_000, 1000, "aligned NB2"),
    "repeated_short": (("cyclic",), range(71, 79), 9000, 3000, 1000, "H4"),
    "single_short": (("cyclic", "swap"), range(171, 179), 9000, 4500, 500, "H4"),
}


def check_stream(original, nb3_record):
    assert str(original["order_sha"]) == str(nb3_record["order_sha"])
    assert int(original["start"]) == int(nb3_record["start"])


def matched_counts(study, directory, design, condition, seed):
    evaluation = study / "results/evaluation"
    with np.load(directory / f"{design}_{seed}.npz") as record:
        if design == "single_short":
            np.testing.assert_array_equal(record["cyclic"][:9], record["swap"][:9])
            with np.load(study / f"results/h4_followup/{seed}.npz") as orig:
                target = orig[f"{condition}_targets"]
                h4 = (orig[f"{condition}_h4"] == target).reshape(-1, 500).sum(axis=1)
                nb2 = (orig[f"{condition}_nb2"] == target).reshape(-1, 500).sum(axis=1)
            return h4, nb2, record[condition]

        nb3 = record["nb3"]
        if design == "repeated_short":
            with np.load(evaluation / f"short_h4_{seed}.npz") as orig:
                check_stream(orig, record)
                return orig["rew"], orig["reference"], nb3

        with np.load(evaluation / f"{condition}_offset_{seed}.npz") as aligned:
            check_stream(aligned, record)
            proposal = aligned["rew"]
        with np.load(evaluation / f"{condition}_nb2_{seed}.npz") as original_nb2:
            check_stream(original_nb2, record)
            nb2 = original_nb2["rew"]
        if condition != "cyclic":
            with np.load(directory / f"long_cyclic_{seed}.npz") as cyclic:
                np.testing.assert_array_equal(cyclic["nb3"][:500], nb3[:500])
        with np.load(directory / f"repeated_short_{seed}.npz") as shorter:
            np.testing.assert_array_equal(shorter["nb3"][:3], nb3[:3])
        return proposal, nb2, nb3


def summarize(study, directory, designs):
    rows, aggregates = [], []
    for design in designs:
        conditions, seeds, rounds, change, block, method = DESIGNS[design]
        for condition in conditions:
            paired = []
            for seed in seeds:
                counts = matched_counts(study, directory, design, condition, seed)
                row = dict(design = design, condition = condition, proposed_method = method, seed = seed, rounds = rounds, first_phase_rounds = change)
                for name, values in zip(("proposed", "nb2", "nb3"), counts):
                    assert values.shape == (rounds // block,)
                    assert np.issubdtype(values.dtype, np.integer)
                    assert np.all((values >= 0) & (values <= block))
                    row[f"{name}_correct"] = int(values.sum())
                    row[f"{name}_correct_after_first_phase"] = int(values[change // block:].sum())
                row["additional_correct"] = row["proposed_correct"] - row["nb3_correct"]
                paired.append(row)
            rows.extend(paired)
            differences = np.array([r["additional_correct"] for r in paired])
            mean = differences.mean()
            half = t.ppf(.975, len(paired) - 1) * differences.std(ddof= 1) / np.sqrt(len(paired))
            estimate = dict(design = design, condition = condition, proposed_method = method, rounds = rounds, seeds = len(paired))

            for name in ("proposed", "nb2", "nb3"):
                estimate[f"{name}_accuracy_pct"] = 100 * np.mean([r[f"{name}_correct"] for r in paired]) / rounds
            estimate.update(mean_additional_correct = mean, ci_low = mean-half, ci_high = mean+half, positive_seeds = int((differences > 0).sum()))
            aggregates.append(estimate)

    if set(designs) == set(DESIGNS):
        write_csv(directory / "nb3_paired_seeds.csv", rows)
        write_csv(directory / "nb3_contrasts.csv", aggregates)
    return aggregates


def main():
    parser = argparse.ArgumentParser(description= __doc__)
    parser.add_argument("--study", type = Path, default = Path(__file__).resolve().parent)
    parser.add_argument("--out", type = Path)
    parser.add_argument("--checkout", type = Path, help = "Pinned Wong checkout with prepared data")
    parser.add_argument("--workers", type = int, default = 4)
    parser.add_argument("--design", choices = ("all", "long_controls", *DESIGNS), default = "all")
    parser.add_argument("--summarize", action = "store_true", help = "Rebuild tables from completed records")
    args = parser.parse_args()
    study = args.study.resolve()
    out = (args.out or study / "results/nb3_followup").resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.design == "all":
        designs = tuple(DESIGNS)
    elif args.design == "long_controls":
        designs = ("long_stationary", "long_swap")
    else:
        designs = (args.design,)

    if args.summarize:
        for item in summarize(study, out, designs):
            print(item)
        return
    if args.checkout is None:
        parser.error("checkout is needed for simulate")
    if args.workers < 1:
        parser.error("worker must be positive")

    jobs = [(seed, design) for design in designs for seed in DESIGNS[design][1]]

    if args.workers == 1:
        initialize(study, args.checkout.resolve(), out)
        for job in jobs:
            print(simulate(*job), flush = True)
        return
    
    with ProcessPoolExecutor(args.workers, initializer = initialize, initargs = (study, args.checkout.resolve(), out)) as pool:
        pending = [pool.submit(simulate, *job) for job in jobs]
        for future in as_completed(pending):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
