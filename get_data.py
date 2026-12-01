"""Download the shared data for Project 2 into the right folders.

Run once from the repo root:  python get_data.py
(or in a notebook:            %run get_data.py)
Files already present are skipped, so running it again is harmless.
"""
import hashlib
import urllib.request
from pathlib import Path

FILES = {
    # ResNet-18 features, extracted once on Elyes's MacBook Air M4 (seed 0, 2.1 min)
    "features/train.npy": "https://www.dropbox.com/scl/fi/fu9x54akav2nz6ru5jlpg/train.npy?rlkey=csy5ptsoahtt2gn42rp87l9ef&st=amy6f789&dl=1",
    "features/test.npy":  "https://www.dropbox.com/scl/fi/qaxhfg8xbyuzparbm4t0f/test.npy?rlkey=zuib3rrjo4exakm2dks62lf5z&st=aa8garon&dl=1",
    # Official CIFAR-10 archive (a copy, to skip the slow Toronto server)
    "data/cifar-10-python.tar.gz": "https://www.dropbox.com/scl/fi/fnyjybxuuisdsvzthai0u/cifar-10-python.tar.gz?rlkey=ynkn1jaj2zfxbjn1uke9kkr0i&st=xadot9u2&dl=1",
}
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"  # official checksum, same as torchvision


def main():
    for rel, url in FILES.items():
        path = Path(rel)
        if path.exists():
            print(f"[skip] {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")   # unfinished downloads never look complete
        print(f"[get ] {path} ...", flush=True)
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)

    md5 = hashlib.md5(Path("data/cifar-10-python.tar.gz").read_bytes()).hexdigest()
    assert md5 == CIFAR_MD5, "CIFAR-10 archive is corrupted: delete it and run again"

    import numpy as np
    X_train_all, X_test = np.load("features/train.npy"), np.load("features/test.npy")
    assert X_train_all.shape == (50000, 512) and X_test.shape == (10000, 512), "wrong feature shapes"
    print("[done] features and CIFAR-10 archive ok")


if __name__ == "__main__":
    main()