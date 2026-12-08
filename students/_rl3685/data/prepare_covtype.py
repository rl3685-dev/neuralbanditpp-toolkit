import argparse
import gzip
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baseline_replay"))
from nbplus.data import covtype_to_idx 

ARCHIVE_SHA256 = "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"
SHIPPED = ROOT / "baseline_replay" / "data" / "covtype.npz"


def prepare(raw):
    idx, dim = covtype_to_idx(raw[:, :54])
    classes, y = np.unique(raw[:, -1], return_inverse=True)
    return dict(idx=idx.astype(np.int32), y=y.astype(np.int32), D=np.int64(dim),
                K=np.int64(len(classes)), classes=classes.astype(str))


def main():
    cli = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    cli.add_argument("archive", type =Path, help = "from UCI repository")
    cli.add_argument("--out", type = Path, default = Path(__file__).resolve().parent / "covtype.npz")
    args = cli.parse_args()
    with zipfile.ZipFile(args.archive) as z, gzip.open(z.open("covtype.data.gz"), "rt") as f:
        raw = np.loadtxt(f, delimiter=",", dtype=np.int32)
    assert raw.shape == (581012, 55), raw.shape
    arrays = prepare(raw)
    np.savez_compressed(args.out, **arrays)
    print(f"wrote {args.out}: idx {arrays['idx'].shape}, D = {int(arrays['D'])}, K = {int(arrays['K'])}")
    if SHIPPED.exists():
        shipped = np.load(SHIPPED)
        same = all(np.array_equal(arrays[k], shipped[k]) for k in shipped.files)
        print("matches shipped baseline_replay/data/covtype.npz:", same)


if __name__ == "__main__":
    main()
