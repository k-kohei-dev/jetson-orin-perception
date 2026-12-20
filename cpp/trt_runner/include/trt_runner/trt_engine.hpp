// A deserialized TensorRT engine with one execution context, one input and one
// output tensor, and device buffers for both.
//
// Ownership: runtime, engine and context are std::unique_ptr members declared in
// creation order, so they are destroyed in reverse (context -> engine -> runtime).
// The logger is declared first because the runtime keeps a reference to it.
#pragma once

#include <NvInfer.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "trt_runner/cuda_raii.hpp"

namespace trt_runner {

class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override;
};

class TrtEngine {
 public:
  explicit TrtEngine(const std::filesystem::path& engine_file);
  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  size_t input_elements() const noexcept { return input_elems_; }
  size_t output_elements() const noexcept { return output_elems_; }

  // Each step ends with a stream synchronize so it can be timed on its own.
  void upload(const std::vector<float>& host_input);   // host -> device
  void execute();                                       // enqueueV3
  void download(std::vector<float>& host_output);      // device -> host

 private:
  Logger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  CudaStream stream_;
  DeviceBuffer input_;
  DeviceBuffer output_;
  size_t input_elems_ = 0;
  size_t output_elems_ = 0;
};

}  // namespace trt_runner
