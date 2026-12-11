"""Download COCO val2017 images and instance annotations (~1 GB).

Files go to datasets/coco/ (git-ignored). Already-present files are skipped,
so the script is safe to re-run. Optionally (re)generates the fixed evaluation
subset list (seeded random sample of image ids).

Layout:
  datasets/coco/val2017/*.jpg
  datasets/coco/annotations/instances_val2017.json
"""

import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASE_URL = "http://images.cocodataset.org"
IMAGES_ZIP = f"{BASE_URL}/zips/val2017.zip"
ANN_ZIP = f"{BASE_URL}/annotations/annotations_trainval2017.zip"
ANN_MEMBER = "annotations/instances_val2017.json"
NUM_VAL_IMAGES = 5000
DEFAULT_SUBSET = REPO / "data" / "coco_val2017_subset500.txt"


def download(url, dst):
    if dst.exists():
        print(f"skip download (exists): {dst}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dst)


def fetch_annotations(root):
    out = root / ANN_MEMBER
    if out.exists():
        print(f"skip (exists): {out}")
        return out
    zpath = root / "annotations_trainval2017.zip"
    download(ANN_ZIP, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extract(ANN_MEMBER, root)
    zpath.unlink()
    return out


def fetch_images(root):
    img_dir = root / "val2017"
    if img_dir.is_dir() and sum(1 for _ in img_dir.glob("*.jpg")) == NUM_VAL_IMAGES:
        print(f"skip (exists): {img_dir}")
        return img_dir
    zpath = root / "val2017.zip"
    download(IMAGES_ZIP, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    zpath.unlink()
    n = sum(1 for _ in img_dir.glob("*.jpg"))
    if n != NUM_VAL_IMAGES:
        raise SystemExit(f"expected {NUM_VAL_IMAGES} images, found {n}")
    return img_dir


def make_subset(ann_path, out, size, seed):
    ids = sorted(img["id"] for img in json.loads(ann_path.read_text())["images"])
    picked = sorted(random.Random(seed).sample(ids, size))
    out.parent.mkdir(parents=True, exist_ok=True)
    header = f"# COCO val2017 image ids: random.Random({seed}).sample(sorted ids, {size}), sorted\n"
    out.write_text(header + "\n".join(map(str, picked)) + "\n")
    print(f"wrote {out} ({size} ids)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=REPO / "datasets" / "coco")
    p.add_argument("--make-subset", action="store_true",
                   help=f"regenerate the subset list (default {DEFAULT_SUBSET.relative_to(REPO)})")
    p.add_argument("--subset-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    ann = fetch_annotations(args.root)
    fetch_images(args.root)
    if args.make_subset:
        make_subset(ann, DEFAULT_SUBSET, args.subset_size, args.seed)


if __name__ == "__main__":
    main()
