// YOLOX letterbox preprocessing, matching yolox.data.data_augment.preproc
// (ValTransform, legacy=False): resize with the aspect ratio kept, pad with 114
// at the bottom/right, BGR, HWC -> CHW float32, no normalization.
#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace trt_runner {

struct InputSize {
  int height = 640;
  int width = 640;
};

// Writes 3 x height x width floats into `chw` (resized if needed) and returns
// the scale ratio r = min(height / rows, width / cols).
double preprocess(const cv::Mat& bgr, InputSize size, std::vector<float>& chw);

}  // namespace trt_runner
