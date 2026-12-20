// RAII owners for CUDA resources. Every CUDA call is checked; failures throw.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <utility>
#include <memory>
#include <stdexcept>
#include <string>

namespace trt_runner {

class CudaError : public std::runtime_error {
 public:
  CudaError(cudaError_t err, const char* what)
      : std::runtime_error(std::string(what) + ": " + cudaGetErrorName(err) + " (" + cudaGetErrorString(err) + ")") {}
};

inline void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw CudaError(err, what);
}

// Device memory owned by a unique_ptr whose deleter calls cudaFree. Move-only.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
    void* p = nullptr;
    cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
    ptr_.reset(p);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::move(other.ptr_)), bytes_(std::exchange(other.bytes_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    ptr_ = std::move(other.ptr_);
    bytes_ = std::exchange(other.bytes_, 0);
    return *this;
  }
  ~DeviceBuffer() = default;

  void* get() const noexcept { return ptr_.get(); }
  size_t bytes() const noexcept { return bytes_; }

 private:
  struct Free {
    // A destructor must not throw; a failed cudaFree at teardown cannot be recovered from.
    void operator()(void* p) const noexcept { cudaFree(p); }
  };
  std::unique_ptr<void, Free> ptr_;
  size_t bytes_ = 0;
};

// A CUDA stream owned by a unique_ptr whose deleter calls cudaStreamDestroy. Move-only.
class CudaStream {
 public:
  CudaStream() {
    cudaStream_t s = nullptr;
    cuda_check(cudaStreamCreate(&s), "cudaStreamCreate");
    stream_.reset(s);
  }
  CudaStream(CudaStream&&) noexcept = default;
  CudaStream& operator=(CudaStream&&) noexcept = default;
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  cudaStream_t get() const noexcept { return stream_.get(); }
  void synchronize() const { cuda_check(cudaStreamSynchronize(stream_.get()), "cudaStreamSynchronize"); }

 private:
  struct Destroy {
    void operator()(cudaStream_t s) const noexcept { cudaStreamDestroy(s); }
  };
  std::unique_ptr<CUstream_st, Destroy> stream_;
};

}  // namespace trt_runner
