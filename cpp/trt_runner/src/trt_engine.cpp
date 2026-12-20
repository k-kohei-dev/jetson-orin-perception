#include "trt_runner/trt_engine.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace trt_runner {

void Logger::log(Severity severity, const char* msg) noexcept {
  if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << '\n';
}

namespace {

std::vector<char> read_file(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open engine file: " + path.string());
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

size_t volume(const nvinfer1::Dims& d) {
  size_t v = 1;
  for (int i = 0; i < d.nbDims; ++i) {
    if (d.d[i] <= 0) throw std::runtime_error("dynamic or empty tensor shapes are not supported");
    v *= static_cast<size_t>(d.d[i]);
  }
  return v;
}

}  // namespace

TrtEngine::TrtEngine(const std::filesystem::path& engine_file) {
  const auto blob = read_file(engine_file);
  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  if (!runtime_) throw std::runtime_error("createInferRuntime failed");
  engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine_) throw std::runtime_error("deserializeCudaEngine failed: " + engine_file.string());
  context_.reset(engine_->createExecutionContext());
  if (!context_) throw std::runtime_error("createExecutionContext failed");

  if (engine_->getNbIOTensors() != 2) throw std::runtime_error("expected exactly one input and one output tensor");
  for (int i = 0; i < 2; ++i) {
    const char* name = engine_->getIOTensorName(i);
    if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(std::string("tensor is not float32: ") + name);
    }
    const size_t elems = volume(engine_->getTensorShape(name));
    DeviceBuffer buf(elems * sizeof(float));
    if (!context_->setTensorAddress(name, buf.get())) {
      throw std::runtime_error(std::string("setTensorAddress failed: ") + name);
    }
    if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
      input_ = std::move(buf);
      input_elems_ = elems;
    } else {
      output_ = std::move(buf);
      output_elems_ = elems;
    }
  }
  if (input_elems_ == 0 || output_elems_ == 0) throw std::runtime_error("engine needs one input and one output");
}

void TrtEngine::upload(const std::vector<float>& host_input) {
  if (host_input.size() != input_elems_) throw std::invalid_argument("upload: input size mismatch");
  cuda_check(cudaMemcpyAsync(input_.get(), host_input.data(), input_.bytes(), cudaMemcpyHostToDevice, stream_.get()),
             "cudaMemcpyAsync H2D");
  stream_.synchronize();
}

void TrtEngine::execute() {
  if (!context_->enqueueV3(stream_.get())) throw std::runtime_error("enqueueV3 failed");
  stream_.synchronize();
}

void TrtEngine::download(std::vector<float>& host_output) {
  host_output.resize(output_elems_);
  cuda_check(cudaMemcpyAsync(host_output.data(), output_.get(), output_.bytes(), cudaMemcpyDeviceToHost,
                             stream_.get()),
             "cudaMemcpyAsync D2H");
  stream_.synchronize();
}

}  // namespace trt_runner
