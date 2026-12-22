"""The NumPy ports must match the original YOLOX / torchvision functions (needs PyTorch)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import yolox_numpy as yn

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def random_predictions(n_boxes, seed):
    """Decoded predictions in which n_boxes overlapping, multi-class boxes pass the threshold."""
    rng = np.random.default_rng(seed)
    pred = np.zeros((8400, 85), np.float32)
    idx = rng.choice(8400, n_boxes, replace=False)
    centres = rng.uniform(50, 590, (12, 2))
    pred[idx, :2] = centres[rng.integers(0, 12, n_boxes)] + rng.normal(0, 8, (n_boxes, 2))
    pred[idx, 2:4] = rng.uniform(40, 120, (n_boxes, 2))
    pred[idx, 4] = rng.uniform(0.3, 1, n_boxes)
    pred[idx, 5 + rng.integers(0, 5, n_boxes)] = rng.uniform(0.3, 1, n_boxes)
    return pred


# 1000 boxes is where torchvision switches from shifted boxes to a loop over classes.
@pytest.mark.parametrize("n_boxes", [0, 1, 50, 1000, 1001, 3000])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_postprocess_matches_original(n_boxes, seed):
    torch = pytest.importorskip("torch")
    yolox_utils = pytest.importorskip("yolox.utils")
    pred = random_predictions(n_boxes, seed)

    want = yolox_utils.postprocess(torch.from_numpy(pred[None].copy()), 80, 0.01, 0.65)[0]
    got = yn.postprocess(pred, 80, 0.01, 0.65)

    want = np.zeros((0, 7), np.float32) if want is None else want.numpy()
    assert len(want) < n_boxes or n_boxes <= 1  # NMS had something to suppress
    np.testing.assert_array_equal(got, want)


def test_batched_nms_keeps_overlapping_boxes_of_other_classes():
    boxes = np.array([[0, 0, 100, 100], [2, 0, 102, 100], [1, 0, 101, 100]], np.float32)
    scores = np.array([0.8, 0.9, 0.7], np.float32)

    keep = yn.batched_nms(boxes, scores, np.array([0, 0, 1], np.float32), 0.65)

    assert keep.tolist() == [1, 2]


def test_evaluation_helpers_do_not_import_torch_or_yolox():
    code = ("import sys; sys.modules['torch'] = None; sys.modules['yolox'] = None; "
            "import numpy as np, yolox_common as yc; "
            "blob, _ = yc.preprocess(np.zeros((32, 32, 3), np.uint8)); "
            "assert yc.eval_postprocess(np.zeros((1, 8400, 85), np.float32)).shape == (0, 7)")
    subprocess.run([sys.executable, "-c", code], cwd=SCRIPTS, check=True)
