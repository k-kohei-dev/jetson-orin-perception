// SC-003-5: C++ preprocessing equals yolox_common.preprocess for the same image
// (fixtures from scripts/make_cpp_fixtures.py).
#include <gtest/gtest.h>

#include <fstream>
#include <string>
#include <vector>

#include "trt_runner/preprocess.hpp"

using namespace trt_runner;

namespace {

// Same formula as make_cpp_fixtures.synthetic_image.
cv::Mat synthetic_image(int h, int w) {
  cv::Mat img(h, w, CV_8UC3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) img.at<cv::Vec3b>(y, x)[c] = static_cast<uchar>((x * 7 + y * 13 + c * 29 + (x * y) % 17) % 256);
  return img;
}

struct Fixture {
  int h, w, th, tw;
  double ratio;
  std::vector<float> blob;
};

Fixture load(const std::string& name) {
  std::ifstream f(std::string(FIXTURE_DIR) + "/preprocess_" + name + ".txt");
  if (!f) throw std::runtime_error("missing fixture " + name);
  Fixture fx;
  f >> fx.h >> fx.w >> fx.th >> fx.tw >> fx.ratio;
  for (int v; f >> v;) fx.blob.push_back(static_cast<float>(v));
  return fx;
}

class PreprocessMatchesPython : public ::testing::TestWithParam<std::string> {};

TEST_P(PreprocessMatchesPython, GivenSameImageWhenPreprocessedThenBlobAndRatioAreIdentical) {
  const Fixture fx = load(GetParam());
  std::vector<float> chw;
  const double r = preprocess(synthetic_image(fx.h, fx.w), InputSize{fx.th, fx.tw}, chw);

  EXPECT_EQ(r, fx.ratio);
  ASSERT_EQ(chw.size(), fx.blob.size());
  size_t differing = 0;
  for (size_t i = 0; i < chw.size(); ++i) differing += chw[i] != fx.blob[i];
  EXPECT_EQ(differing, 0u);
}

INSTANTIATE_TEST_SUITE_P(Cases, PreprocessMatchesPython,
                         ::testing::Values("downscale_landscape", "downscale_portrait", "upscale", "exact"));

TEST(Preprocess, GivenLandscapeImageThenPaddingIs114AtTheBottom) {
  cv::Mat img(320, 480, CV_8UC3, cv::Scalar(7, 7, 7));
  std::vector<float> chw;
  preprocess(img, InputSize{}, chw);

  ASSERT_EQ(chw.size(), 3u * 640 * 640);
  EXPECT_EQ(chw[0], 7.0f);                         // top-left, B plane
  EXPECT_EQ(chw[426 * 640 - 1], 7.0f);             // last resized row
  EXPECT_EQ(chw[426 * 640], 114.0f);               // first padding row
  EXPECT_EQ(chw[2 * 640 * 640 + 639 * 640], 114.0f);  // R plane, bottom-left
}

TEST(Preprocess, GivenInvalidImageThenThrows) {
  std::vector<float> chw;
  EXPECT_THROW(preprocess(cv::Mat(), InputSize{}, chw), std::invalid_argument);
  EXPECT_THROW(preprocess(cv::Mat(10, 10, CV_8UC1), InputSize{}, chw), std::invalid_argument);
}

}  // namespace
