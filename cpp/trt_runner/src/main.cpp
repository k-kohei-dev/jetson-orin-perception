// trt_runner: YOLOX-S TensorRT inference in C++ with per-stage timing (experiment 003).
//
// Benchmark mode: reads every image of a manifest (written by
// scripts/stage_bench.py manifest) before timing, runs warmup images untimed,
// then times preprocess / h2d / infer / d2h / postprocess per image and writes
//   <out-dir>/<label>_timings.json     per-image stage times (ms)
//   <out-dir>/<label>_detections.json  COCO results (scored by stage_bench.py score)
//
// Raw mode (--raw-dir): for each <id> <path> in <raw-dir>/list.txt, runs the engine
// on the Python-preprocessed input <raw-dir>/input/<id>.bin and writes the output to
// <raw-dir>/cpp_output/<id>.bin, and the C++ preprocessing of the image to
// <raw-dir>/cpp_preprocess/<id>.bin.
//
//   trt_runner --engine E --manifest M --out-dir D --label L [--warmup 20]
//   trt_runner --engine E --raw-dir D

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "trt_runner/postprocess.hpp"
#include "trt_runner/preprocess.hpp"
#include "trt_runner/trt_engine.hpp"

namespace fs = std::filesystem;
using namespace trt_runner;

namespace {

struct Args {
  fs::path engine, manifest, out_dir, raw_dir;
  std::string label;
  int warmup = 20;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + k);
      return argv[++i];
    };
    if (k == "--engine") a.engine = next();
    else if (k == "--manifest") a.manifest = next();
    else if (k == "--out-dir") a.out_dir = next();
    else if (k == "--label") a.label = next();
    else if (k == "--warmup") a.warmup = std::stoi(next());
    else if (k == "--raw-dir") a.raw_dir = next();
    else throw std::invalid_argument("unknown argument: " + k);
  }
  if (a.engine.empty()) throw std::invalid_argument("--engine is required");
  if (a.raw_dir.empty() && (a.manifest.empty() || a.out_dir.empty() || a.label.empty())) {
    throw std::invalid_argument("benchmark mode needs --manifest, --out-dir and --label");
  }
  return a;
}

struct Item {
  int64_t id;
  fs::path path;
};

// Lines: "<id> <path>", optional "categories <80 ids>", '#' comments.
std::vector<Item> read_list(const fs::path& file, std::vector<int>* categories) {
  std::ifstream f(file);
  if (!f) throw std::runtime_error("cannot open " + file.string());
  std::vector<Item> items;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string first;
    ss >> first;
    if (first == "categories") {
      if (!categories) continue;
      for (int c; ss >> c;) categories->push_back(c);
      continue;
    }
    std::string rest;
    std::getline(ss >> std::ws, rest);
    items.push_back({std::stoll(first), rest});
  }
  return items;
}

cv::Mat read_image(const fs::path& p) {
  cv::Mat img = cv::imread(p.string(), cv::IMREAD_COLOR);
  if (img.empty()) throw std::runtime_error("cannot read image: " + p.string());
  return img;
}

std::string id_name(int64_t id) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%012lld.bin", static_cast<long long>(id));
  return buf;
}

void write_floats(const fs::path& p, const std::vector<float>& v) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
  if (!f) throw std::runtime_error("cannot write " + p.string());
}

std::vector<float> read_floats(const fs::path& p, size_t n) {
  std::vector<float> v(n);
  std::ifstream f(p, std::ios::binary);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
  if (!f || f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("bad input size: " + p.string());
  return v;
}

int run_raw(const Args& a) {
  TrtEngine engine(a.engine);
  const auto items = read_list(a.raw_dir / "list.txt", nullptr);
  fs::create_directories(a.raw_dir / "cpp_output");
  fs::create_directories(a.raw_dir / "cpp_preprocess");
  std::vector<float> out, pre;
  for (const auto& it : items) {
    const auto name = id_name(it.id);
    engine.upload(read_floats(a.raw_dir / "input" / name, engine.input_elements()));
    engine.execute();
    engine.download(out);
    write_floats(a.raw_dir / "cpp_output" / name, out);
    preprocess(read_image(it.path), InputSize{}, pre);
    write_floats(a.raw_dir / "cpp_preprocess" / name, pre);
  }
  std::cout << "raw mode: " << items.size() << " images\n";
  return 0;
}

const char* kStages[] = {"preprocess", "h2d", "infer", "d2h", "postprocess"};

int run_bench(const Args& a) {
  std::vector<int> categories;
  const auto items = read_list(a.manifest, &categories);
  PostprocessParams params;
  if (static_cast<int>(categories.size()) != params.num_classes) {
    throw std::runtime_error("manifest must list 80 categories");
  }
  std::vector<cv::Mat> images;
  images.reserve(items.size());
  for (const auto& it : items) images.push_back(read_image(it.path));

  TrtEngine engine(a.engine);
  std::vector<float> input, output;
  using clock = std::chrono::steady_clock;
  auto ms = [](clock::time_point t0, clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  auto one = [&](const cv::Mat& img, double& ratio, std::vector<Detection>& dets, double* stage_ms) {
    const auto t0 = clock::now();
    ratio = preprocess(img, InputSize{}, input);
    const auto t1 = clock::now();
    engine.upload(input);
    const auto t2 = clock::now();
    engine.execute();
    const auto t3 = clock::now();
    engine.download(output);
    const auto t4 = clock::now();
    dets = postprocess(output, params);
    const auto t5 = clock::now();
    const clock::time_point ts[] = {t0, t1, t2, t3, t4, t5};
    for (int s = 0; s < 5; ++s) stage_ms[s] = ms(ts[s], ts[s + 1]);
  };

  double ratio = 0, stage_ms[5];
  std::vector<Detection> dets;
  for (int i = 0; i < a.warmup && i < static_cast<int>(images.size()); ++i) one(images[i], ratio, dets, stage_ms);

  std::vector<std::vector<double>> stages(5);
  fs::create_directories(a.out_dir);
  std::ofstream det_json(a.out_dir / (a.label + "_detections.json"));
  det_json << std::setprecision(9) << '[';
  bool first = true;
  for (size_t n = 0; n < images.size(); ++n) {
    one(images[n], ratio, dets, stage_ms);
    for (int s = 0; s < 5; ++s) stages[s].push_back(stage_ms[s]);
    // Same arithmetic as yolox_common.to_coco under NumPy 2: float32 / ratio stays float32.
    const float r = static_cast<float>(ratio);
    for (const auto& d : dets) {
      const float x1 = d.x1 / r, y1 = d.y1 / r, x2 = d.x2 / r, y2 = d.y2 / r;
      det_json << (first ? "" : ",") << "{\"image_id\":" << items[n].id
               << ",\"category_id\":" << categories[d.cls] << ",\"bbox\":[" << static_cast<double>(x1) << ','
               << static_cast<double>(y1) << ',' << static_cast<double>(x2 - x1) << ','
               << static_cast<double>(y2 - y1) << "],\"score\":" << static_cast<double>(d.score()) << '}';
      first = false;
    }
  }
  det_json << "]\n";
  if (!det_json) throw std::runtime_error("cannot write detections");

  std::ofstream t(a.out_dir / (a.label + "_timings.json"));
  t << std::setprecision(9) << "{\"label\":\"" << a.label << "\",\"impl\":\"cpp\",\"engine\":\""
    << a.engine.filename().string() << "\",\"warmup\":" << a.warmup << ",\"num_images\":" << images.size()
    << ",\"stages\":{";
  for (int s = 0; s < 5; ++s) {
    t << (s ? "," : "") << '"' << kStages[s] << "\":[";
    for (size_t i = 0; i < stages[s].size(); ++i) t << (i ? "," : "") << stages[s][i];
    t << ']';
  }
  t << "}}\n";
  if (!t) throw std::runtime_error("cannot write timings");
  std::cout << "benchmark: " << images.size() << " images, label " << a.label << '\n';
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = parse_args(argc, argv);
    return a.raw_dir.empty() ? run_bench(a) : run_raw(a);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
