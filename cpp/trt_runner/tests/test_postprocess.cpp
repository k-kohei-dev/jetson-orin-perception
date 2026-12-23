// SC-003-5: C++ decode + NMS equals yolox_common.eval_postprocess for the same raw
// output (fixtures from scripts/make_cpp_fixtures.py), on both of torchvision's
// batched_nms paths.
#include <gtest/gtest.h>

#include <fstream>
#include <string>
#include <vector>

#include "trt_runner/postprocess.hpp"

using namespace trt_runner;

namespace {

constexpr size_t kAnchors = 8400, kWidth = 85;

struct Fixture {
  std::vector<float> raw;
  size_t candidates = 0;
  std::vector<std::vector<float>> expected;  // rows of 7
};

Fixture load(const std::string& name) {
  std::ifstream f(std::string(FIXTURE_DIR) + "/postprocess_" + name + ".txt");
  if (!f) throw std::runtime_error("missing fixture " + name);
  Fixture fx;
  fx.raw.assign(kAnchors * kWidth, 0.0f);
  f >> fx.candidates;
  for (size_t i = 0; i < fx.candidates; ++i) {
    size_t a;
    int cls;
    float x, y, w, h, obj, score;
    f >> a >> x >> y >> w >> h >> obj >> cls >> score;
    float* r = fx.raw.data() + a * kWidth;
    r[0] = x, r[1] = y, r[2] = w, r[3] = h, r[4] = obj, r[5 + cls] = score;
  }
  size_t n;
  f >> n;
  fx.expected.assign(n, std::vector<float>(7));
  for (auto& row : fx.expected)
    for (auto& v : row) f >> v;
  if (!f) throw std::runtime_error("bad fixture " + name);
  return fx;
}

class PostprocessMatchesPython : public ::testing::TestWithParam<std::string> {};

TEST_P(PostprocessMatchesPython, GivenSameRawOutputWhenPostprocessedThenDetectionsAreIdentical) {
  Fixture fx = load(GetParam());
  const auto dets = postprocess(fx.raw, PostprocessParams{});

  ASSERT_EQ(dets.size(), fx.expected.size());
  for (size_t i = 0; i < dets.size(); ++i) {
    const auto& d = dets[i];
    const auto& e = fx.expected[i];
    SCOPED_TRACE("row " + std::to_string(i));
    // Box sizes come from exp(): NumPy's float32 exp (SIMD) is up to 2 ulp off the
    // correctly rounded value, glibc's expf is (almost always) correctly rounded, so
    // coordinates may differ in the last bits. 2 ulp of a 600 px box is ~1.2e-4 px.
    // Which boxes survive, their order, class and scores must be identical.
    // On aarch64 NumPy uses another exp() implementation, so the tolerance is wider there.
#if defined(__aarch64__)
    constexpr float kCoordTol = 1e-3f;
#else
    constexpr float kCoordTol = 2e-4f;
#endif
    EXPECT_NEAR(d.x1, e[0], kCoordTol);
    EXPECT_NEAR(d.y1, e[1], kCoordTol);
    EXPECT_NEAR(d.x2, e[2], kCoordTol);
    EXPECT_NEAR(d.y2, e[3], kCoordTol);
    EXPECT_EQ(d.obj, e[4]);
    EXPECT_EQ(d.cls_conf, e[5]);
    EXPECT_EQ(static_cast<float>(d.cls), e[6]);
  }
}

INSTANTIATE_TEST_SUITE_P(Cases, PostprocessMatchesPython, ::testing::Values("few_candidates", "many_candidates"));

TEST(Nms, GivenOverlapAboveThresholdThenLowerScoreIsSuppressed) {
  // IoU of the first two = 90 / 110 ~ 0.82; the third does not overlap.
  const std::vector<float> boxes = {0, 0, 10, 10, 1, 0, 11, 10, 20, 20, 30, 30};
  const std::vector<float> scores = {0.9f, 0.8f, 0.7f};

  EXPECT_EQ(nms(boxes, scores, 0.65), (std::vector<int64_t>{0, 2}));
  EXPECT_EQ(nms(boxes, scores, 0.9), (std::vector<int64_t>{0, 1, 2}));
}

TEST(Nms, GivenDifferentClassesThenBatchedNmsKeepsBoth) {
  const std::vector<float> boxes = {0, 0, 10, 10, 1, 0, 11, 10};
  const std::vector<float> scores = {0.9f, 0.8f};

  EXPECT_EQ(batched_nms(boxes, scores, {0, 1}, 0.65), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(batched_nms(boxes, scores, {2, 2}, 0.65), (std::vector<int64_t>{0}));
}

TEST(Postprocess, GivenEmptyOutputThenNoDetections) {
  std::vector<float> raw(kAnchors * kWidth, 0.0f);
  EXPECT_TRUE(postprocess(raw, PostprocessParams{}).empty());
}

TEST(Postprocess, GivenWrongSizeThenThrows) {
  std::vector<float> raw(100, 0.0f);
  EXPECT_THROW(postprocess(raw, PostprocessParams{}), std::invalid_argument);
}

}  // namespace
