// YOLOX evaluation post-processing on the CPU, matching
// yolox_common.eval_postprocess (demo_postprocess decode + yolox.utils.postprocess
// with torchvision.ops.batched_nms).
#pragma once

#include <cstdint>
#include <vector>

namespace trt_runner {

// One detection row: [x1, y1, x2, y2, obj, cls_conf, cls_idx] in network-input pixels.
struct Detection {
  float x1, y1, x2, y2;
  float obj;
  float cls_conf;
  int cls;
  float score() const { return obj * cls_conf; }
};

struct PostprocessParams {
  int input_h = 640;
  int input_w = 640;
  int num_classes = 80;
  float conf_thre = 0.01f;  // compared as float32, like torch
  double nms_thre = 0.65;   // compared as double, like torchvision's nms kernel
};

// Decodes grid offsets and sizes in place: raw is num_anchors x (5 + num_classes).
void decode(std::vector<float>& raw, const PostprocessParams& p);

// torchvision.ops.nms on the CPU: indices of kept boxes in decreasing score order.
// boxes is n x 4 (x1, y1, x2, y2).
std::vector<int64_t> nms(const std::vector<float>& boxes, const std::vector<float>& scores, double iou_thre);

// torchvision.ops.batched_nms, including its choice between the coordinate-offset
// path (<= 1000 boxes on the CPU) and the per-class path (> 1000 boxes).
std::vector<int64_t> batched_nms(const std::vector<float>& boxes, const std::vector<float>& scores,
                                 const std::vector<int>& classes, double iou_thre);

// decode + confidence filter + class-aware NMS. `raw` is consumed (decoded in place).
std::vector<Detection> postprocess(std::vector<float>& raw, const PostprocessParams& p);

}  // namespace trt_runner
