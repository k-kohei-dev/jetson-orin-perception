"""Shared YOLOX pre/post-processing helpers (Megvii YOLOX, Apache-2.0).

Requires the Megvii YOLOX source to be importable as ``yolox``
(e.g. a ``.pth`` file in the venv pointing at a local clone).
"""

import cv2
import numpy as np
from yolox.data.data_augment import preproc
from yolox.data.datasets import COCO_CLASSES
from yolox.utils import demo_postprocess, multiclass_nms, vis

INPUT_SIZE = (640, 640)


def preprocess(img_bgr, input_size=INPUT_SIZE):
    """Letterbox to input_size; returns (1x3xHxW float32, scale ratio)."""
    blob, ratio = preproc(img_bgr, input_size)
    return blob[None], ratio


def postprocess(raw, ratio, input_size=INPUT_SIZE, score_thr=0.3, nms_thr=0.45):
    """Decode raw head output (1xNx85) and run NMS.

    Returns a list of dicts: class, score, box (x1, y1, x2, y2) in source-image pixels.
    """
    pred = demo_postprocess(raw.astype(np.float32).copy(), input_size)[0]
    boxes = pred[:, :4]
    scores = pred[:, 4:5] * pred[:, 5:]
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    xyxy /= ratio
    dets = multiclass_nms(xyxy, scores, nms_thr=nms_thr, score_thr=score_thr)
    if dets is None:
        return []
    out = []
    for x1, y1, x2, y2, score, cls in dets:
        out.append(
            {
                "class": COCO_CLASSES[int(cls)],
                "class_id": int(cls),
                "score": float(score),
                "box": [float(x1), float(y1), float(x2), float(y2)],
            }
        )
    out.sort(key=lambda d: -d["score"])
    return out


def draw(img_bgr, dets, path):
    if dets:
        boxes = np.array([d["box"] for d in dets])
        scores = np.array([d["score"] for d in dets])
        cls_ids = np.array([d["class_id"] for d in dets])
        img_bgr = vis(img_bgr.copy(), boxes, scores, cls_ids, conf=0.0, class_names=COCO_CLASSES)
    cv2.imwrite(str(path), img_bgr)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0
