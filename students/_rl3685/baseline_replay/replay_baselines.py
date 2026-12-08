import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import nb3_followup
import run_study
from nbplus import algos, committee, data, jit
from offset_nb2 import run_nb2

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("stationary", "cyclic", "swap")
DATA_SHA256 = "c60233749c658b732d660a00e6b4941985d8df736d7563543380b09cb68287e0"


def setup(out=None):

    forest = data.load("covtype")
    if out is not None:
        run_study.HERE = out
        run_study.DATA = forest
        nb3_followup.STUDY = out
        nb3_followup.OUT = out / "results/nb3_followup"
        nb3_followup.DATA = forest
        nb3_followup.OUT.mkdir(parents = True, exist_ok = True)
    return forest


def check_prefix():
    forest = setup()
    seed, rounds, block = 71, 2000, 1000
    cfg = run_study.CFG
    period = cfg["evaluation"]["period"]
    order, start = data.stream_order(len(forest["y"]), seed)
    order_sha = hashlib.sha256(order.tobytes()).hexdigest()
    common = dict(T = rounds, period = period, drift = "abrupt", block = block)
    widths, rates = committee.default_grid()
    settings = cfg["mapping"]
    args = (forest["idx"], forest["y"], order, start, rounds, period, 7, 94, widths, rates, block, 7919*seed + 17)
    reference = ROOT / "reference"

    for policy in ("nb2", "offset", "nb3"):
        filename = f"long_cyclic_{seed}.npz" if policy == "nb3" else f"cyclic_{policy}_{seed}.npz"
        with np.load(reference / filename, allow_pickle=False) as saved:
            assert str(saved["order_sha"]) == order_sha and int(saved["start"]) == start
            if policy == "nb3":
                counts = algos.run({"algo": "nb3", **common}, seed, forest)["rew"]
                np.testing.assert_array_equal(counts, saved["nb3"][:2])
            else:
                rr, actions, offsets, _ = run_nb2(*args, policy == "offset",
                    settings["switch_probability"], settings["likelihood_power"], 0)
                counts = rr.reshape(2, block).sum(axis=1)
                np.testing.assert_array_equal(counts, saved["rew"][:2])
                if policy == "nb2":
                    native = algos.run({"algo": "nb2", **common} , seed, forest)
                    np.testing.assert_array_equal(native["rew"], counts)
                    for field in ("sel", "corr"):
                        np.testing.assert_array_equal(native[field], saved[field][:2])
                else:
                    np.testing.assert_array_equal(actions, saved["actions"][:rounds])
                    np.testing.assert_array_equal(offsets, saved["offsets"][:rounds])
            print(f"{policy}: reward blocks {counts.tolist()} match", flush = True)
    print(f"Seed {seed}: start={start}, order_sha={order_sha}")


def run_pair(job):
    seed, condition = job
    for policy in ("nb2", "offset"):
        print(run_study.run_job((seed, condition, policy)), flush=True)
    print(nb3_followup.simulate(seed, "long_" + condition), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action= "store_true", help = "verify seed71 ")
    parser.add_argument("--seeds", type = int, nargs="+", help="run seedID")
    parser.add_argument("--out", type = Path, help="new directory for generate evaluation record")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.check:
        if args.seeds or args.out is not None:
            parser.error("--check uses only the included seed-71 files")
        check_prefix()
        return
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use a positive worker count and distinct seeds")
    out = args.out.resolve()
    jobs = [(seed, condition) for seed in args.seeds for condition in CONDITIONS]
    if args.workers == 1:
        setup(out)
        for job in jobs:
            run_pair(job)
    else:
        with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(out,)) as executor:
            list(executor.map(run_pair, jobs))


if __name__ == "__main__":
    main()
