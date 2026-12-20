#include "trt_runner/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace trt_runner {

void decode(std::vector<float>& raw, const PostprocessParams& p) {
  const int stride_vals[3] = {8, 16, 32};
  const size_t width = 5 + static_cast<size_t>(p.num_classes);
  size_t a = 0;
  for (int stride : stride_vals) {
    const int hs = p.input_h / stride;
    const int ws = p.input_w / stride;
    for (int gy = 0; gy < hs; ++gy) {
      for (int gx = 0; gx < ws; ++gx, ++a) {
        if ((a + 1) * width > raw.size()) throw std::invalid_argument("decode: raw output too small");
        float* r = raw.data() + a * width;
        // NumPy promotes float32 + int64 to float64, then stores back as float32.
        r[0] = static_cast<float>((static_cast<double>(r[0]) + gx) * stride);
        r[1] = static_cast<float>((static_cast<double>(r[1]) + gy) * stride);
        // np.exp of a float32 array stays float32; the product with the int64 strides is float64.
        r[2] = static_cast<float>(static_cast<double>(std::exp(r[2])) * stride);
        r[3] = static_cast<float>(static_cast<double>(std::exp(r[3])) * stride);
      }
    }
  }
  if (a * width != raw.size()) throw std::invalid_argument("decode: raw output size does not match the grid");
}

std::vector<int64_t> nms(const std::vector<float>& boxes, const std::vector<float>& scores, double iou_thre) {
  const size_t n = scores.size();
  std::vector<int64_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  // torchvision sorts with stable=true, descending.
  std::stable_sort(order.begin(), order.end(), [&](int64_t i, int64_t j) { return scores[i] > scores[j]; });
  std::vector<float> areas(n);
  for (size_t i = 0; i < n; ++i) {
    areas[i] = (boxes[4 * i + 2] - boxes[4 * i]) * (boxes[4 * i + 3] - boxes[4 * i + 1]);
  }
  std::vector<char> suppressed(n, 0);
  std::vector<int64_t> keep;
  for (size_t oi = 0; oi < n; ++oi) {
    const int64_t i = order[oi];
    if (suppressed[i]) continue;
    keep.push_back(i);
    const float ix1 = boxes[4 * i], iy1 = boxes[4 * i + 1], ix2 = boxes[4 * i + 2], iy2 = boxes[4 * i + 3];
    for (size_t oj = oi + 1; oj < n; ++oj) {
      const int64_t j = order[oj];
      if (suppressed[j]) continue;
      const float xx1 = std::max(ix1, boxes[4 * j]);
      const float yy1 = std::max(iy1, boxes[4 * j + 1]);
      const float xx2 = std::min(ix2, boxes[4 * j + 2]);
      const float yy2 = std::min(iy2, boxes[4 * j + 3]);
      const float w = std::max(0.0f, xx2 - xx1);
      const float h = std::max(0.0f, yy2 - yy1);
      const float inter = w * h;
      const float ovr = inter / (areas[i] + areas[j] - inter);
      if (ovr > iou_thre) suppressed[j] = 1;
    }
  }
  return keep;
}

std::vector<int64_t> batched_nms(const std::vector<float>& boxes, const std::vector<float>& scores,
                                 const std::vector<int>& classes, double iou_thre) {
  const size_t n = scores.size();
  if (n == 0) return {};
  if (n * 4 <= 4000) {
    // Coordinate trick: offset every box by class * (max coordinate + 1), all in float32.
    const float max_coord = *std::max_element(boxes.begin(), boxes.end());
    std::vector<float> shifted(boxes);
    for (size_t i = 0; i < n; ++i) {
      const float off = static_cast<float>(classes[i]) * (max_coord + 1.0f);
      for (int k = 0; k < 4; ++k) shifted[4 * i + k] = boxes[4 * i + k] + off;
    }
    return nms(shifted, scores, iou_thre);
  }
  // Per-class NMS, then all kept indices sorted by decreasing score.
  std::map<int, std::vector<int64_t>> by_class;
  for (size_t i = 0; i < n; ++i) by_class[classes[i]].push_back(static_cast<int64_t>(i));
  std::vector<int64_t> keep;
  for (const auto& [cls, idx] : by_class) {
    std::vector<float> b, s;
    b.reserve(idx.size() * 4);
    s.reserve(idx.size());
    for (int64_t i : idx) {
      b.insert(b.end(), boxes.begin() + 4 * i, boxes.begin() + 4 * i + 4);
      s.push_back(scores[i]);
    }
    for (int64_t k : nms(b, s, iou_thre)) keep.push_back(idx[k]);
  }
  std::sort(keep.begin(), keep.end());  // torch.where order
  std::stable_sort(keep.begin(), keep.end(), [&](int64_t i, int64_t j) { return scores[i] > scores[j]; });
  return keep;
}

std::vector<Detection> postprocess(std::vector<float>& raw, const PostprocessParams& p) {
  decode(raw, p);
  const size_t width = 5 + static_cast<size_t>(p.num_classes);
  const size_t anchors = raw.size() / width;
  std::vector<Detection> cand;
  for (size_t a = 0; a < anchors; ++a) {
    const float* r = raw.data() + a * width;
    // torch.max returns the first maximum.
    int best = 0;
    for (int c = 1; c < p.num_classes; ++c) {
      if (r[5 + c] > r[5 + best]) best = c;
    }
    const float cls_conf = r[5 + best];
    if (!(r[4] * cls_conf >= p.conf_thre)) continue;
    const float hw = r[2] / 2.0f, hh = r[3] / 2.0f;
    cand.push_back({r[0] - hw, r[1] - hh, r[0] + hw, r[1] + hh, r[4], cls_conf, best});
  }
  std::vector<float> boxes, scores;
  std::vector<int> classes;
  boxes.reserve(cand.size() * 4);
  for (const auto& d : cand) {
    boxes.insert(boxes.end(), {d.x1, d.y1, d.x2, d.y2});
    scores.push_back(d.score());
    classes.push_back(d.cls);
  }
  std::vector<Detection> out;
  for (int64_t i : batched_nms(boxes, scores, classes, p.nms_thre)) out.push_back(cand[i]);
  return out;
}

}  // namespace trt_runner
