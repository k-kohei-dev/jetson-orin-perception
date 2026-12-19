"""Pick and download the INT8 calibration images (COCO train2017).

The calibration set is a seeded random sample of train2017 image ids, so it
cannot overlap with the val2017 images used for evaluation. The id lists are
committed (data/coco_train2017_calib512.txt for seed 0,
data/coco_train2017_calib512_seed<N>.txt for other seeds); the images go to
datasets/coco/train2017/ (git-ignored) and are fetched one by one from
images.cocodataset.org, only the ones in the list.

  python scripts/make_calib_set.py                       # download images in the seed 0 list
  python scripts/make_calib_set.py --seed 1              # same for the seed 1 list
  python scripts/make_calib_set.py --make-list --seed 1  # (re)generate a list, then download
"""

import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

from download_coco import ANN_ZIP, download

REPO = Path(__file__).resolve().parent.parent
TRAIN_URL = "http://images.cocodataset.org/train2017/{:012d}.jpg"
# captions_train2017.json lists the same 118287 train2017 images as the
# instances file but is ~5x smaller.
TRAIN_IMAGE_INFO = "annotations/captions_train2017.json"
DEFAULT_LIST = REPO / "data" / "coco_train2017_calib512.txt"
VAL_IDS = REPO / "data" / "coco_val2017_ids.txt"


def list_for_seed(seed, size=512):
    """Committed id list for a seed (seed 0 keeps its experiment-001 name)."""
    if seed == 0 and size == 512:
        return DEFAULT_LIST
    return REPO / "data" / f"coco_train2017_calib{size}_seed{seed}.txt"


def read_ids(path):
    ids = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(int(line))
    return ids


def train_ids(root):
    info = root / TRAIN_IMAGE_INFO
    if not info.exists():
        zpath = root / "annotations_trainval2017.zip"
        download(ANN_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extract(TRAIN_IMAGE_INFO, root)
    return sorted(img["id"] for img in json.loads(info.read_text())["images"])


def sample_ids(ids, size, seed):
    return sorted(random.Random(seed).sample(sorted(ids), size))


def write_list(path, ids, size, seed):
    header = f"# COCO train2017 image ids: random.Random({seed}).sample(sorted ids, {size}), sorted\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n".join(map(str, ids)) + "\n")
    print(f"wrote {path} ({len(ids)} ids)")


def fetch_images(ids, img_dir):
    img_dir.mkdir(parents=True, exist_ok=True)
    got = 0
    for i in ids:
        dst = img_dir / f"{i:012d}.jpg"
        if dst.exists():
            continue
        tmp = dst.with_suffix(".jpg.part")
        with urllib.request.urlopen(TRAIN_URL.format(i)) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dst)
        got += 1
    print(f"{img_dir}: {len(ids)} images ({got} downloaded)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=REPO / "datasets" / "coco")
    p.add_argument("--list", type=Path, help="id list; default: the committed list for --seed")
    p.add_argument("--make-list", action="store_true")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.list = args.list or list_for_seed(args.seed, args.size)

    if args.make_list:
        write_list(args.list, sample_ids(train_ids(args.root), args.size, args.seed), args.size, args.seed)
    ids = read_ids(args.list)
    overlap = set(ids) & set(read_ids(VAL_IDS))
    if overlap:
        raise SystemExit(f"calibration ids overlap val2017: {sorted(overlap)[:5]}")
    fetch_images(ids, args.root / "train2017")


if __name__ == "__main__":
    main()
