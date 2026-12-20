"""Generate the C++ unit-test fixtures from the Python reference (experiment 003).

The C++ tests (cpp/trt_runner/tests) check that the C++ preprocessing and
post-processing give the same results as yolox_common for the same input.
The inputs are synthetic and defined identically on both sides, so only the
Python results are stored:

  preprocess_<case>.txt   letterbox output of synthetic_image(h, w) for a small target size
  postprocess_<case>.txt  sparse raw head output (anchor, x, y, w, h, obj, class, class score)
                          and the expected eval_postprocess rows

  python scripts/make_cpp_fixtures.py           # write the fixtures
  python scripts/make_cpp_fixtures.py --check   # fail if the committed fixtures are stale
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import yolox_common as yc

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "cpp" / "trt_runner" / "tests" / "fixtures"
NUM_ANCHORS = 8400

# (name, image h, image w, target h, target w)
PREPROCESS_CASES = [
    ("downscale_landscape", 75, 100, 64, 64),
    ("downscale_portrait", 97, 41, 64, 64),
    ("upscale", 20, 30, 64, 64),
    ("exact", 64, 64, 64, 64),
]
# (name, number of candidate anchors, seed): <= 1000 candidates take torchvision's
# coordinate-offset NMS path, > 1000 the per-class path.
POSTPROCESS_CASES = [
    ("few_candidates", 300, 0),
    ("many_candidates", 1500, 1),
]


def synthetic_image(h, w):
    """Deterministic BGR uint8 test image; the C++ tests build the same one."""
    y, x, c = np.meshgrid(np.arange(h), np.arange(w), np.arange(3), indexing="ij")
    return ((x * 7 + y * 13 + c * 29 + (x * y) % 17) % 256).astype(np.uint8)


def preprocess_fixture(h, w, th, tw):
    blob, ratio = yc.preprocess(synthetic_image(h, w), (th, tw))
    vals = blob.astype(np.int64).ravel()  # integer-valued floats (uint8 pixels)
    assert np.array_equal(vals, blob.ravel())
    return f"{h} {w} {th} {tw}\n{ratio!r}\n" + " ".join(map(str, vals)) + "\n"


def candidates(n, seed):
    """Sparse raw head output: clustered boxes so NMS has overlaps to suppress."""
    rng = np.random.default_rng(seed)
    # a dense square window of the stride-8 grid (neighbouring cells overlap), plus
    # a few stride-16/32 anchors so the decode of every level is exercised
    side = int(np.ceil(np.sqrt(n * 1.1)))
    window = np.array([gy * 80 + gx for gy in range(10, 10 + side) for gx in range(10, 10 + side)])
    coarse = rng.choice(np.arange(80 * 80, NUM_ANCHORS), n // 20, replace=False)
    anchors = np.sort(np.concatenate([rng.choice(window, n - len(coarse), replace=False), coarse]))
    rows = []
    for a in anchors:
        rows.append((
            int(a),
            float(np.float32(rng.uniform(0.0, 1.0))),    # x offset in cells
            float(np.float32(rng.uniform(0.0, 1.0))),    # y offset
            float(np.float32(rng.uniform(2.0, 2.6))),    # log w / stride: large, similar sizes overlap
            float(np.float32(rng.uniform(2.0, 2.6))),    # log h / stride
            float(np.float32(rng.uniform(0.0, 1.0))),    # objectness
            int(rng.integers(0, 3)),                     # few classes -> many same-class overlaps
            float(np.float32(rng.uniform(0.0, 1.0))),    # class score
        ))
    return rows


def raw_from_candidates(rows):
    raw = np.zeros((1, NUM_ANCHORS, 85), np.float32)
    for a, x, y, w, h, obj, cls, score in rows:
        raw[0, a, :5] = (x, y, w, h, obj)
        raw[0, a, 5 + cls] = score
    return raw


def postprocess_fixture(n, seed):
    rows = candidates(n, seed)
    dets = yc.eval_postprocess(raw_from_candidates(rows), 0.01, 0.65)
    lines = [f"{len(rows)}"]
    lines += [f"{a} {x!r} {y!r} {w!r} {h!r} {obj!r} {cls} {score!r}" for a, x, y, w, h, obj, cls, score in rows]
    lines.append(f"{len(dets)}")
    lines += [" ".join(repr(float(np.float32(v))) for v in d) for d in dets]
    return "\n".join(lines) + "\n"


def fixtures():
    out = {f"preprocess_{n}.txt": preprocess_fixture(*args) for n, *args in PREPROCESS_CASES}
    out.update({f"postprocess_{n}.txt": postprocess_fixture(k, s) for n, k, s in POSTPROCESS_CASES})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    stale = []
    for name, text in fixtures().items():
        path = FIXTURES / name
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path.relative_to(REPO)}")
    if stale:
        sys.exit(f"stale fixtures: {stale}")


if __name__ == "__main__":
    main()
