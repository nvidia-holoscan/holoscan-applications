# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The C++ application. The sources live in the application folder (main.cpp, common/, policy/,
# use_cases/); this file only builds them, in a CUDA-enabled project, so that the application's
# top-level CMakeLists.txt can register its SDK-free tests without a CUDA toolchain.

cmake_minimum_required(VERSION 4.0)

# Select the current GPU unless the caller supplied an architecture list.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures to compile")
endif()
project(context_aware_encoding LANGUAGES CXX CUDA)

set(CAE_APP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(CAE_ENDOSCOPY_DATA_DIR "" CACHE PATH
  "Prepared endoscopy sample data for the real-model integration tests")

# The wheel's CTest driver does not forward --local-sdk-root into CMake.
# Also honor the standard SDK environment variable for direct CMake consumers.
if(DEFINED ENV{HOLOSCAN_SDK_ROOT})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{HOLOSCAN_SDK_ROOT}")
elseif(DEFINED ENV{HOLOSCAN_LIB_PATH})
  # The CLI mounts the supplied SDK and exports its library path; derive the SDK
  # root from it when HOLOSCAN_SDK_ROOT is not set in the recursive command.
  get_filename_component(_cae_sdk_root "$ENV{HOLOSCAN_LIB_PATH}" DIRECTORY)
  list(PREPEND CMAKE_PREFIX_PATH "${_cae_sdk_root}")
endif()
# The same minimum as metadata.json (holoscan_sdk.minimum_required_version).
find_package(holoscan 5.1 REQUIRED CONFIG COMPONENTS core sensor_io)
find_package(CUDAToolkit REQUIRED)
# zlib compresses the PNG views in policy dumps.
find_package(ZLIB REQUIRED)

# The endoscopy use case runs the tool-tracking model with TensorRT.
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  PATH_SUFFIXES x86_64-linux-gnu aarch64-linux-gnu)
find_library(TENSORRT_LIBRARY nvinfer)
find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin)
find_library(TENSORRT_ONNX_LIBRARY nvonnxparser)
foreach(_cae_tensorrt_item IN ITEMS TENSORRT_INCLUDE_DIR TENSORRT_LIBRARY
    TENSORRT_PLUGIN_LIBRARY TENSORRT_ONNX_LIBRARY)
  if(NOT ${_cae_tensorrt_item})
    # The Holoscan SDK Debian packages install only the TensorRT runtime.
    message(FATAL_ERROR
      "TensorRT development files were not found (${_cae_tensorrt_item}). "
      "Install libnvinfer-dev, libnvinfer-plugin-dev, and libnvonnxparsers-dev "
      "at the version of the installed TensorRT runtime. Refer to the "
      "Dependencies section of the application README.")
  endif()
endforeach()

add_executable(context_aware_encoding
  ${CAE_APP_DIR}/main.cpp
  ${CAE_APP_DIR}/policy/inference_to_policy/inference_to_policy.cu
  ${CAE_APP_DIR}/use_cases/endoscopy/pipeline.cpp
  ${CAE_APP_DIR}/use_cases/endoscopy/inference/lstm_inference_v5.cpp
  ${CAE_APP_DIR}/use_cases/endoscopy/inference/video_preprocessor.cu
  ${CAE_APP_DIR}/use_cases/synthetic/pipeline.cpp
  ${CAE_APP_DIR}/use_cases/synthetic/synthetic_policy.cu)
target_compile_features(context_aware_encoding PRIVATE cxx_std_20 cuda_std_20)
# Sources include each other by their path in the application folder, e.g. "common/...".
target_include_directories(context_aware_encoding PRIVATE ${CAE_APP_DIR} ${TENSORRT_INCLUDE_DIR})
target_link_libraries(context_aware_encoding PRIVATE holoscan::core holoscan::sensor_io
  CUDA::cudart ZLIB::ZLIB ${TENSORRT_LIBRARY} ${TENSORRT_PLUGIN_LIBRARY} ${TENSORRT_ONNX_LIBRARY})

# --cae encode needs an installed holoscan-multimedia package with PolicyMapToDeltaQpOp and the
# delta-QP input of VideoEncoderOp; point CMAKE_PREFIX_PATH at it. Without it the application
# still builds, and --cae policy runs every use case.
option(CAE_ENABLE_ENCODE "Build --cae encode against holoscan-multimedia" OFF)
target_compile_definitions(context_aware_encoding PRIVATE
  CAE_ENABLE_ENCODE=$<BOOL:${CAE_ENABLE_ENCODE}>)
if(CAE_ENABLE_ENCODE)
  find_package(holoscan-multimedia REQUIRED CONFIG)
  # An older holoscan-multimedia configures without these targets; name the requirement instead
  # of failing later at link time.
  foreach(_cae_multimedia_target IN ITEMS holoscan::policy_map_to_delta_qp_op
      holoscan::video_encoder_op)
    if(NOT TARGET ${_cae_multimedia_target})
      message(FATAL_ERROR
        "CAE_ENABLE_ENCODE needs a holoscan-multimedia package that provides "
        "PolicyMapToDeltaQpOp and the delta-QP map input of VideoEncoderOp "
        "(targets holoscan::policy_map_to_delta_qp_op and holoscan::video_encoder_op). "
        "The package found in ${holoscan-multimedia_DIR} has no target "
        "${_cae_multimedia_target}. Point CMAKE_PREFIX_PATH at such an installation, or "
        "configure with -DCAE_ENABLE_ENCODE=OFF to build --cae policy only.")
    endif()
  endforeach()
  target_sources(context_aware_encoding PRIVATE
    ${CAE_APP_DIR}/common/encoding_pipeline/encoding_tail.cpp
    ${CAE_APP_DIR}/common/encoding_pipeline/rgb_to_nv12.cu)
  target_link_libraries(context_aware_encoding PRIVATE
    holoscan::policy_map_to_delta_qp_op holoscan::video_encoder_op)
endif()
set_target_properties(context_aware_encoding PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/.."
  CXX_EXTENSIONS OFF CUDA_EXTENSIONS OFF)
install(TARGETS context_aware_encoding RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  # Keep tests in the C++ dependency scope and preserve their build directory.
  add_subdirectory(${CAE_APP_DIR}/tests "${CMAKE_CURRENT_BINARY_DIR}/../tests")
endif()
