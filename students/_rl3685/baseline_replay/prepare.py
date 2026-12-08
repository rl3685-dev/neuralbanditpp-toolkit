import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "60dfd1e15b7098a232b9fc84bb1cbd6a550d0cc4"
ARCHIVE = "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"

def use_upstream(path):
    path = Path(path).resolve()
    subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD", "--", "nbplus", "configs"], check = True)
    sys.path.insert(0, str(path))
    return path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkout", type = Path)
    p.add_argument("archive", type = Path)
    args =p.parse_args()
    use_upstream(args.checkout)
    from nbplus.data import covtype_to_idx, save
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == ARCHIVE
    with zipfile.ZipFile(args.archive) as z:
        with gzip.open(z.open("covtype.data.gz"),"rt") as f:
            raw=np.loadtxt(f, delimiter = ",", dtype = np.int32)
    assert raw.shape == (581012,55)
    idx, dim = covtype_to_idx(raw[: , :54])
    dest=save("covtype", idx, raw[: , -1] , dim)
    print(dest, idx.shape, dim)
