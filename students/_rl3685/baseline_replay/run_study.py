import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
from prepare import HERE, use_upstream

CFG=json.loads((HERE/"protocol.json").read_text())

def env_labels(y,order,start,t,condition,period):
    true = y[order[(start + t) % len(order)]].copy()
    if condition == "cyclic":
        return (true+t // period) % 7
    if condition == "swap":
        mask = (t >= period)&(true < 2)
        true[mask] = 1 - true[mask]
    return true

def setup(checkout):
    use_upstream(checkout)
    from nbplus import data
    global DATA
    DATA=data.load("covtype")

def short_transfer(seed, order, start):
    from nbplus.algos import run
    sys.path.insert(0,str(HERE.parent/"memory-improvement-study"))
    from src.memory import MemoryBandit
    ecfg = json.loads((HERE.parent/"memory-improvement-study/configs/evaluate.json").read_text())
    ecfg.update(ecfg["method_configs"]["proposed"]["parameters"])
    mc = CFG["memory_transfer"]
    model = MemoryBandit(7, 94, seed, "memory_prior", ecfg)
    idx, y = DATA["idx"], DATA["y"]
    rounds,period = mc["rounds"], mc["period"]
    baseline = run(dict(algo = "nb2", data = "covtype", T =rounds, period = period), seed, DATA)["rew"]
    rr= np.zeros(rounds,np.uint8)

    for t in range(rounds):
        row = order[(start + t) % len(y)]
        x = np.zeros(94)
        x[idx[row]] = 1.
        a,p = model.act(x)
        rr[t] = int(a == (int(y[row]) + t // period) % 7)
        model.learn(a, int(rr[t]))
    return dict(rew = rr.reshape(-1, 1000).sum(axis=1),reference = baseline)

def run_job(job):
    from nbplus import algos,data,committee
    from offset_nb2 import run_nb2
    seed,condition,method=job
    name = f"{condition}_{method}_{seed}"
    out = HERE/"results"/"evaluation"
    out.mkdir(parents=True,exist_ok=True)
    target = out/(name + ".npz")
    cfg = CFG["evaluation"]
    order, start = data.stream_order(len(DATA["y"]),seed)
    kwargs = dict(algo = "nb2",
                  data = "covtype",
                  T = cfg["rounds"],
                  period = cfg["period"],
                  drift = "none" if condition == "stationary" else "abrupt",
                  alpha = cfg["alpha"] if method == "nb2_exp3s" else 0.)
    if condition == "short":
        result = short_transfer(seed,order,start)
    elif method in ("nb2","nb2_exp3s") and condition != "swap":
        result = algos.run(kwargs,seed,DATA)
    else:
        widths,rates = committee.default_grid()
        settings = CFG["mapping"]
        period = 0 if condition == "stationary" else cfg["period"]
        rr, actions, offsets, weights = run_nb2(DATA["idx"], DATA["y"], order, start, cfg["rounds"], 
                                                period, 7, 94, widths, rates, 1000, 7919*seed+17, method=="offset", 
                                                settings["switch_probability"], settings["likelihood_power"], 
                                                int(condition=="swap"))
        truth = env_labels(DATA["y"], order, start, np.arange(len(rr)), condition,cfg["period"])
        np.testing.assert_array_equal(rr, actions == truth)
        result = dict(rew = rr.reshape(-1, 1000).sum(axis = 1),actions = actions,offsets = offsets, w = weights)
    result["order_sha"] = hashlib.sha256(order.tobytes()).hexdigest()
    result["start"] = start
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**result)
    os.replace(temp,target)
    return name

def check_parity():
    from nbplus import algos,data,committee
    from offset_nb2 import run_nb2,update_mapping
    d = data.make_synthetic(3000)
    widths,rates = committee.default_grid()
    for seed in [0,11]:
        for period in [0,3000]:
            order,start = data.stream_order(len(d["y"]),seed)
            args = (d["idx"], d["y"], order, start, 20000, period, 7, 94, widths, rates, 1000, 7919*seed + 17)
            rew, act, shift, w = run_nb2(*args, False, 1e-5, .35, 0)
            base = algos.run(dict(algo = "nb2", T = 20000, drift = "abrupt" if period else "none",period = period), seed, d)
            np.testing.assert_array_equal(rew.reshape(-1, 1000).sum(axis = 1),base["rew"])
            np.testing.assert_array_equal(w, base["w"][0])
            np.testing.assert_array_equal(shift, 0)
            labels= env_labels(d["y"], order, start, np.arange(20000), "cyclic" if period else "stationary", period)
            np.testing.assert_array_equal(act == labels,rew)

    weights = np.array([1.,0,0,0,0,0,0])
    scores = np.array([.95,.05,.05,.05,.05,.05,.05])
    for i in range(1000):
        arm=i % 7
        update_mapping(weights,scores,arm,int(arm == 3) ,1e-5, .35)
    assert np.argmax(weights) == 3 and np.isclose(weights.sum(),1)
    print("checks passed")

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkout",type = Path)
    p.add_argument("--workers",type = int,default = 4)
    p.add_argument("--check",action = "store_true")
    args = p.parse_args()
    checkout = use_upstream(args.checkout)
    if args.check:
        check_parity()
        sys.exit()
    c = CFG["evaluation"]
    jobs = [(s,cond,m) for s in c["seeds"] for cond in c["conditions"] for m in c["policies"]]
    jobs += [(s,"cyclic","nb2_exp3s") for s in c["seeds"]]
    jobs += [(s,"short","h4") for s in c["seeds"]]
    with ProcessPoolExecutor(args.workers, initializer = setup, initargs = (str(checkout),)) as pool:
        for name in pool.map(run_job,jobs,chunksize = 1):
            print(name,flush = True)
