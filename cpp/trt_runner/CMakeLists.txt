# trt_runner: YOLOX-S TensorRT inference in C++ (experiments 003 and 006).
#
# Jetson (JetPack 6.2): the TensorRT and CUDA dev files of JetPack are used when both
# are installed (TRT_RUNNER_SYSTEM_TRT, detected at the first configure):
#   cmake -S cpp/trt_runner -B cpp/trt_runner/build -DCMAKE_BUILD_TYPE=Release
#
# PC: no CUDA Toolkit or TensorRT dev package is needed:
#   - libnvinfer.so.10 and the CUDA runtime (headers + libcudart.so.12) come from
#     the pip packages of the Python venv (tensorrt-cu12, nvidia-cuda-runtime-cu12);
#   - the TensorRT C++ headers are fetched at configure time from the public
#     NVIDIA/TensorRT repository, tag v10.3.0 (include/ only, Apache-2.0) into
#     <repo>/third_party/ (git-ignored).
#
#   . ~/venvs/trt/bin/activate
#   cmake -S cpp/trt_runner -B cpp/trt_runner/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build cpp/trt_runner/build -j && ctest --test-dir cpp/trt_runner/build
#   (add -DTRT_RUNNER_SANITIZE=ON for AddressSanitizer + LeakSanitizer)
cmake_minimum_required(VERSION 3.22)
project(trt_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(TRT_RUNNER_SANITIZE "Build with AddressSanitizer and LeakSanitizer" OFF)
set(TRT_VERSION_TAG "v10.3.0" CACHE STRING "NVIDIA/TensorRT tag to take the C++ headers from")

if(TRT_RUNNER_SANITIZE)
  add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address)
endif()
add_compile_options(-Wall -Wextra)

# --- TensorRT / CUDA of the system (JetPack) -----------------------------------
find_path(SYS_TRT_INCLUDE NAMES NvInfer.h)
find_library(SYS_NVINFER_LIB NAMES nvinfer)
find_path(SYS_CUDA_INCLUDE NAMES cuda_runtime_api.h PATHS /usr/local/cuda/include)
find_library(SYS_CUDART_LIB NAMES cudart PATHS /usr/local/cuda/lib64 /usr/local/cuda/lib)
if(SYS_TRT_INCLUDE AND SYS_NVINFER_LIB AND SYS_CUDA_INCLUDE AND SYS_CUDART_LIB)
  set(_sys_found ON)
else()
  set(_sys_found OFF)
endif()
option(TRT_RUNNER_SYSTEM_TRT "Use the installed TensorRT and CUDA instead of the pip packages" ${_sys_found})

if(TRT_RUNNER_SYSTEM_TRT)
  if(NOT _sys_found)
    message(FATAL_ERROR "TRT_RUNNER_SYSTEM_TRT is ON but the TensorRT / CUDA dev files were not found")
  endif()
  set(NVINFER_LIB "${SYS_NVINFER_LIB}")
  set(CUDART_LIB "${SYS_CUDART_LIB}")
  set(TRT_INCLUDE_DIR "${SYS_TRT_INCLUDE}")
  set(CUDART_INCLUDE_DIR "${SYS_CUDA_INCLUDE}")
  set(CUDART_EXTRA_INCLUDE_DIRS "")
  set(TRT_RUNNER_RPATH "")
  message(STATUS "System TensorRT ${NVINFER_LIB}, CUDA ${CUDART_LIB}")
else()
# --- pip packages of the venv (PC) ----------------------------------------------
set(Python3_FIND_VIRTUALENV FIRST)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "import os, tensorrt_libs, nvidia.cuda_runtime as c; print(os.path.dirname(tensorrt_libs.__file__)); print(list(c.__path__)[0])"
  OUTPUT_VARIABLE _pip_dirs OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _pip_rc)
if(NOT _pip_rc EQUAL 0)
  message(FATAL_ERROR "tensorrt_libs / nvidia.cuda_runtime not importable by ${Python3_EXECUTABLE}; activate the venv")
endif()
string(REPLACE "\n" ";" _pip_dirs "${_pip_dirs}")
list(GET _pip_dirs 0 TRT_LIB_DIR)
list(GET _pip_dirs 1 CUDART_DIR)
find_library(NVINFER_LIB NAMES libnvinfer.so.10 PATHS "${TRT_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(CUDART_LIB NAMES libcudart.so.12 PATHS "${CUDART_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
set(CUDART_INCLUDE_DIR "${CUDART_DIR}/include")
# The nvidia-cuda-runtime-cu12 wheel ships cuda_runtime_api.h but not the crt/
# headers it includes (crt/host_defines.h: host-compiler macros only). triton,
# already installed in the venv as a torch dependency, bundles the same CUDA
# runtime headers including crt/. Use it only for crt/, after checking that both
# copies are the same CUDA version.
set(CUDART_EXTRA_INCLUDE_DIRS "")
if(NOT EXISTS "${CUDART_INCLUDE_DIR}/crt/host_defines.h")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
      "import os, importlib.util as u; s = u.find_spec('triton'); print(os.path.join(list(s.submodule_search_locations)[0], 'backends', 'nvidia', 'include') if s else '')"
    OUTPUT_VARIABLE _crt_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _crt_dir OR NOT EXISTS "${_crt_dir}/crt/host_defines.h")
    message(FATAL_ERROR "crt/host_defines.h not found (not in ${CUDART_INCLUDE_DIR}, no triton CUDA headers)")
  endif()
  file(STRINGS "${CUDART_INCLUDE_DIR}/cuda_runtime_api.h" _v1 REGEX "^#define CUDART_VERSION")
  file(STRINGS "${_crt_dir}/cuda_runtime_api.h" _v2 REGEX "^#define CUDART_VERSION")
  if(NOT _v1 STREQUAL _v2)
    message(FATAL_ERROR "CUDA header version mismatch: '${_v1}' vs '${_v2}' (${_crt_dir})")
  endif()
  # Expose only crt/ from that directory, via a build-tree include dir.
  set(_shim "${CMAKE_BINARY_DIR}/cuda_crt_include")
  file(MAKE_DIRECTORY "${_shim}")
  file(CREATE_LINK "${_crt_dir}/crt" "${_shim}/crt" SYMBOLIC)
  list(APPEND CUDART_EXTRA_INCLUDE_DIRS "${_shim}")
  message(STATUS "CUDA crt/ headers from ${_crt_dir} (${_v1})")
endif()

# --- TensorRT headers (fetched, not committed) --------------------------------
set(TRT_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/TensorRT-${TRT_VERSION_TAG}")
if(NOT EXISTS "${TRT_SRC_DIR}/include/NvInfer.h")
  find_package(Git REQUIRED)
  message(STATUS "Fetching TensorRT ${TRT_VERSION_TAG} headers into ${TRT_SRC_DIR}")
  file(REMOVE_RECURSE "${TRT_SRC_DIR}")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" clone --depth 1 --branch ${TRT_VERSION_TAG} --filter=blob:none --no-checkout
            https://github.com/NVIDIA/TensorRT.git "${TRT_SRC_DIR}"
    RESULT_VARIABLE _rc)
  if(_rc EQUAL 0)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${TRT_SRC_DIR}" sparse-checkout set --no-cone /include/ /LICENSE
                    RESULT_VARIABLE _rc)
  endif()
  if(_rc EQUAL 0)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${TRT_SRC_DIR}" checkout RESULT_VARIABLE _rc)
  endif()
  if(NOT _rc EQUAL 0 OR NOT EXISTS "${TRT_SRC_DIR}/include/NvInfer.h")
    message(FATAL_ERROR "failed to fetch TensorRT headers (${TRT_VERSION_TAG})")
  endif()
endif()
set(TRT_INCLUDE_DIR "${TRT_SRC_DIR}/include")
set(TRT_RUNNER_RPATH "${TRT_LIB_DIR};${CUDART_DIR}/lib")
endif()  # TRT_RUNNER_SYSTEM_TRT

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# --- CPU-only core (pre/post-processing), unit-tested without a GPU -----------
add_library(trt_runner_core STATIC src/preprocess.cpp src/postprocess.cpp)
target_include_directories(trt_runner_core PUBLIC include)
target_link_libraries(trt_runner_core PUBLIC opencv_core opencv_imgproc)

# --- executable ---------------------------------------------------------------
add_executable(trt_runner src/main.cpp src/trt_engine.cpp)
target_include_directories(trt_runner SYSTEM PRIVATE "${TRT_INCLUDE_DIR}" "${CUDART_INCLUDE_DIR}" ${CUDART_EXTRA_INCLUDE_DIRS})
target_link_libraries(trt_runner PRIVATE trt_runner_core opencv_imgcodecs "${NVINFER_LIB}" "${CUDART_LIB}")
set_target_properties(trt_runner PROPERTIES BUILD_RPATH "${TRT_RUNNER_RPATH}")

# --- tests --------------------------------------------------------------------
enable_testing()
find_package(GTest REQUIRED)
add_executable(trt_runner_tests tests/test_preprocess.cpp tests/test_postprocess.cpp)
target_link_libraries(trt_runner_tests PRIVATE trt_runner_core GTest::gtest_main)
target_compile_definitions(trt_runner_tests PRIVATE FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
include(GoogleTest)
gtest_discover_tests(trt_runner_tests)
