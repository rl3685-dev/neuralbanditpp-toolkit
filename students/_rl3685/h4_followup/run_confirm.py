import json, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent/'baseline_replay'
OUT = HERE.parent/'confirmatory'
P = json.loads((HERE/'confirmatory_protocol.json').read_text())
ENV = dict(os.environ, OMP_NUM_THREADS = '1', OPENBLAS_NUM_THREADS = '1', MKL_NUM_THREADS = '1')
BASELINE = ("import sys; from pathlib import Path; import replay_baselines as r; "
            "r.setup(Path(sys.argv[1])); r.run_pair((int(sys.argv[2]), sys.argv[3]))")

def job(task):
    kind, c, s = task
    t0 = time.time()
    if kind == 'baseline':
        cmd, cwd = [sys.executable, '-c', BASELINE, str(OUT), str(s), c], BUNDLE
    else:
        cmd, cwd = [sys.executable, str(HERE/'run.py'), kind, c, str(s)], HERE
    p = subprocess.run(cmd, cwd = cwd, capture_output = True, text = True, env = ENV)
    return task, p.returncode, time.time() - t0, p.stdout.strip().replace('\n', ' | '), p.stderr.strip()[-800:]

if __name__ == '__main__':
    (OUT/'results'/'nb3_followup').mkdir(parents = True, exist_ok = True)
    tasks = [('baseline', c, s) for s in P['seeds'] for c in P['conditions']]
    tasks += [(v, c, s) for v in ('long', 'orig') for s in P['seeds'] for c in P['conditions']]
    with Pool(os.cpu_count()) as pool:
        for task, rc, dt, out, err in pool.imap_unordered(job, tasks):
            print(f'{time.strftime("%H:%M:%S")} {task} rc={rc} {dt/60:.1f}min {out} {err if rc else ""}', flush = True)
