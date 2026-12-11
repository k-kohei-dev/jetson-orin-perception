"""Unit tests for YOLOX pre/post-processing and COCO conversion (CPU only)."""

import math

import numpy as np
import pytest

import yolox_common as yc

STRIDE8_CELLS = 80 * 80
NUM_ANCHORS = 80 * 80 + 40 * 40 + 20 * 20  # 8400 for 640x640


def raw_output():
    """Raw head output with every anchor at zero confidence."""
    return np.zeros((1, NUM_ANCHORS, 85), np.float32)


def put_box(raw, gx, gy, w, h, obj, cls_idx, cls_score, stride=8):
    """Encode a box centred on stride-8 grid cell (gx, gy) as raw head output."""
    assert stride == 8
    idx = gy * 80 + gx
    raw[0, idx, 0:2] = 0.5  # centre at the middle of the cell
    raw[0, idx, 2] = math.log(w / stride)
    raw[0, idx, 3] = math.log(h / stride)
    raw[0, idx, 4] = obj
    raw[0, idx, 5 + cls_idx] = cls_score
    return idx


class TestPreprocess:
    def test_landscape_image_is_scaled_to_width_and_padded_at_bottom(self):
        img = np.full((320, 480, 3), 7, np.uint8)
        blob, ratio = yc.preprocess(img)

        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32
        assert ratio == pytest.approx(640 / 480)
        resized_h = int(320 * ratio)  # 426
        assert np.all(blob[0, :, :resized_h, :] == 7)
        assert np.all(blob[0, :, resized_h:, :] == 114)

    def test_portrait_image_is_padded_on_the_right(self):
        img = np.full((800, 400, 3), 200, np.uint8)
        blob, ratio = yc.preprocess(img)

        assert ratio == pytest.approx(640 / 800)
        resized_w = int(400 * ratio)  # 320
        assert np.all(blob[0, :, :, :resized_w] == 200)
        assert np.all(blob[0, :, :, resized_w:] == 114)

    def test_channels_stay_bgr_without_normalization(self):
        img = np.zeros((640, 640, 3), np.uint8)
        img[..., 0], img[..., 1], img[..., 2] = 10, 20, 30  # B, G, R
        blob, ratio = yc.preprocess(img)

        assert ratio == 1.0
        assert [float(blob[0, c, 0, 0]) for c in range(3)] == [10.0, 20.0, 30.0]


class TestEvalPostprocess:
    def test_decodes_grid_offset_and_size_to_input_pixels(self):
        raw = raw_output()
        put_box(raw, gx=10, gy=20, w=64, h=32, obj=0.9, cls_idx=3, cls_score=0.8)

        dets = yc.eval_postprocess(raw)

        assert dets.shape == (1, 7)
        cx, cy = (10 + 0.5) * 8, (20 + 0.5) * 8
        np.testing.assert_allclose(dets[0, :4], [cx - 32, cy - 16, cx + 32, cy + 16], rtol=1e-5)
        assert dets[0, 6] == 3

    def test_decodes_anchor_in_stride16_level(self):
        raw = raw_output()
        idx = STRIDE8_CELLS + 2 * 40 + 1  # stride-16 level, grid (1, 2)
        raw[0, idx, 4], raw[0, idx, 5] = 0.9, 0.9  # zero offsets, size exp(0) * 16

        dets = yc.eval_postprocess(raw)

        np.testing.assert_allclose(dets[0, :4], [16 - 8, 32 - 8, 16 + 8, 32 + 8], rtol=1e-5)

    def test_drops_detections_below_confidence_threshold(self):
        raw = raw_output()
        put_box(raw, 10, 10, 40, 40, obj=0.1, cls_idx=0, cls_score=0.05)  # 0.005 < 0.01
        put_box(raw, 50, 50, 40, 40, obj=0.5, cls_idx=0, cls_score=0.1)  # 0.05 kept

        dets = yc.eval_postprocess(raw, conf_thre=0.01)

        assert len(dets) == 1
        assert dets[0, 4] * dets[0, 5] == pytest.approx(0.05)

    def test_nms_suppresses_overlapping_box_of_same_class(self):
        raw = raw_output()
        put_box(raw, 30, 30, 80, 80, obj=0.9, cls_idx=2, cls_score=0.9)
        put_box(raw, 31, 30, 80, 80, obj=0.8, cls_idx=2, cls_score=0.9)  # IoU ~0.82

        dets = yc.eval_postprocess(raw, nms_thre=0.65)

        assert len(dets) == 1
        assert dets[0, 4] == pytest.approx(0.9)

    def test_nms_is_class_aware(self):
        raw = raw_output()
        put_box(raw, 30, 30, 80, 80, obj=0.9, cls_idx=2, cls_score=0.9)
        put_box(raw, 31, 30, 80, 80, obj=0.8, cls_idx=5, cls_score=0.9)

        dets = yc.eval_postprocess(raw, nms_thre=0.65)

        assert sorted(dets[:, 6].tolist()) == [2, 5]

    def test_empty_output_returns_empty_array(self):
        dets = yc.eval_postprocess(raw_output())

        assert dets.shape == (0, 7)


class TestDemoPostprocess:
    def test_returns_class_name_score_and_box_scaled_to_source_image(self):
        raw = raw_output()
        put_box(raw, 10, 20, 64, 32, obj=0.9, cls_idx=16, cls_score=0.8)  # 16 = dog

        dets = yc.postprocess(raw, ratio=0.5, score_thr=0.3)

        assert len(dets) == 1
        assert dets[0]["class"] == "dog"
        assert dets[0]["score"] == pytest.approx(0.72)
        cx, cy = (10 + 0.5) * 8, (20 + 0.5) * 8
        np.testing.assert_allclose(dets[0]["box"], [(cx - 32) * 2, (cy - 16) * 2, (cx + 32) * 2, (cy + 16) * 2], rtol=1e-5)


class TestIou:
    def test_identical_boxes(self):
        assert yc.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0

    def test_disjoint_boxes(self):
        assert yc.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    def test_partial_overlap(self):
        # intersection 5x10 = 50, union 100 + 100 - 50 = 150
        assert yc.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)

    def test_degenerate_boxes(self):
        assert yc.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


class TestToCoco:
    def test_converts_to_xywh_in_source_pixels_with_coco_category(self):
        class_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]  # COCO ids skip 12
        dets = np.array([[64, 32, 192, 160, 0.9, 0.5, 11]], np.float32)

        res = yc.to_coco(dets, ratio=0.5, image_id=139, class_ids=class_ids)

        assert res == [
            {"image_id": 139, "category_id": 13, "bbox": [128.0, 64.0, 256.0, 256.0],
             "score": pytest.approx(0.45)}
        ]

    def test_empty_detections(self):
        assert yc.to_coco(np.zeros((0, 7), np.float32), 1.0, 1, list(range(80))) == []
