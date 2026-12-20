#include "trt_runner/preprocess.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace trt_runner {

double preprocess(const cv::Mat& bgr, InputSize size, std::vector<float>& chw) {
  if (bgr.empty() || bgr.type() != CV_8UC3) {
    throw std::invalid_argument("preprocess: expected a non-empty 8-bit 3-channel image");
  }
  // Same arithmetic as Python: r is a double, the resized size is truncated.
  const double r = std::min(static_cast<double>(size.height) / bgr.rows,
                            static_cast<double>(size.width) / bgr.cols);
  const int rw = static_cast<int>(bgr.cols * r);
  const int rh = static_cast<int>(bgr.rows * r);

  cv::Mat padded(size.height, size.width, CV_8UC3, cv::Scalar(114, 114, 114));
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);
  resized.copyTo(padded(cv::Rect(0, 0, rw, rh)));

  const size_t plane = static_cast<size_t>(size.height) * size.width;
  chw.resize(3 * plane);
  for (int y = 0; y < size.height; ++y) {
    const auto* row = padded.ptr<cv::Vec3b>(y);
    for (int x = 0; x < size.width; ++x) {
      const size_t i = static_cast<size_t>(y) * size.width + x;
      chw[i] = row[x][0];
      chw[plane + i] = row[x][1];
      chw[2 * plane + i] = row[x][2];
    }
  }
  return r;
}

}  // namespace trt_runner
