# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# C++ and application tests. Included from cpp/CMakeLists.txt, inside the C++ dependency scope.
# Sources include production files by their path in the application folder. Every test labelled
# gpu exits with 77 (SKIP_RETURN_CODE) when no CUDA device is present, so CTest reports a skip.

# Endoscopy use case: the TensorRT engine cache and engine validation. These tests include the
# production implementation directly; do not also link its translation unit.
add_executable(cae_endoscopy_cache_test endoscopy/inference_cache_test.cpp)
add_executable(cae_endoscopy_malformed_engine_test endoscopy/malformed_engine_test.cpp)
foreach(test_target IN ITEMS cae_endoscopy_cache_test cae_endoscopy_malformed_engine_test)
  target_compile_features(${test_target} PRIVATE cxx_std_20)
  target_include_directories(${test_target} PRIVATE ${CAE_APP_DIR} ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(${test_target} PRIVATE
    holoscan::core holoscan::sensor_io CUDA::cudart
    ${TENSORRT_LIBRARY} ${TENSORRT_PLUGIN_LIBRARY} ${TENSORRT_ONNX_LIBRARY})
endforeach()

# InferenceToPolicyOp: the exact kernel and the operator inside a compiled graph.
add_executable(cae_inference_to_policy_kernel_test policy/inference_to_policy_kernel_test.cu)
add_executable(cae_inference_to_policy_graph_test
  policy/inference_to_policy_graph_test.cpp
  ${CAE_APP_DIR}/policy/inference_to_policy/inference_to_policy.cu)
foreach(test_target IN ITEMS cae_inference_to_policy_kernel_test
                             cae_inference_to_policy_graph_test)
  target_compile_features(${test_target} PRIVATE cxx_std_20 cuda_std_20)
  target_include_directories(${test_target} PRIVATE ${CAE_APP_DIR})
  target_link_libraries(${test_target} PRIVATE holoscan::core holoscan::sensor_io CUDA::cudart)
endforeach()

add_test(NAME cae_endoscopy_cache COMMAND cae_endoscopy_cache_test)
add_test(NAME cae_endoscopy_malformed_engine COMMAND cae_endoscopy_malformed_engine_test)
add_test(NAME cae_inference_to_policy_kernel COMMAND cae_inference_to_policy_kernel_test)
add_test(NAME cae_inference_to_policy_graph COMMAND cae_inference_to_policy_graph_test)
# The cache test needs the TensorRT libraries but no GPU.
set_tests_properties(cae_endoscopy_cache PROPERTIES LABELS "cae;endoscopy" TIMEOUT 60)
set_tests_properties(cae_endoscopy_malformed_engine PROPERTIES
  LABELS "cae;endoscopy;gpu" TIMEOUT 120 SKIP_RETURN_CODE 77)
set_tests_properties(cae_inference_to_policy_kernel cae_inference_to_policy_graph PROPERTIES
  LABELS "cae;policy;gpu" TIMEOUT 120 SKIP_RETURN_CODE 77)

# Shared encoding pipeline: the exact RGB-to-NV12 kernel against a host reference, and the
# operator in graphs (a consumer that holds frames long enough to exhaust its output pool; a frame
# without capture time). They need only the SDK and CUDA, not holoscan-multimedia, so they are
# built whatever CAE_ENABLE_ENCODE says; the kernel test includes rgb_to_nv12.cu itself.
add_executable(cae_rgb_to_nv12_kernel_test common/rgb_to_nv12_kernel_test.cu)
add_executable(cae_rgb_to_nv12_graph_test
  common/rgb_to_nv12_graph_test.cpp ${CAE_APP_DIR}/common/encoding_pipeline/rgb_to_nv12.cu)
foreach(test_target IN ITEMS cae_rgb_to_nv12_kernel_test cae_rgb_to_nv12_graph_test)
  target_compile_features(${test_target} PRIVATE cxx_std_20 cuda_std_20)
  target_include_directories(${test_target} PRIVATE ${CAE_APP_DIR})
  target_link_libraries(${test_target} PRIVATE holoscan::core holoscan::sensor_io CUDA::cudart)
endforeach()

# The policy sink at the end of every --cae run, in a graph with a fake policy source. Its dump
# writes PNG views with zlib.
add_executable(cae_policy_sink_graph_test common/policy_sink_graph_test.cpp)
target_compile_features(cae_policy_sink_graph_test PRIVATE cxx_std_20)
target_include_directories(cae_policy_sink_graph_test PRIVATE ${CAE_APP_DIR})
target_link_libraries(cae_policy_sink_graph_test PRIVATE
  holoscan::core holoscan::sensor_io CUDA::cudart ZLIB::ZLIB)
add_test(NAME cae_rgb_to_nv12_kernel COMMAND cae_rgb_to_nv12_kernel_test)
add_test(NAME cae_rgb_to_nv12_graph COMMAND cae_rgb_to_nv12_graph_test)
add_test(NAME cae_policy_sink_graph COMMAND cae_policy_sink_graph_test)
set_tests_properties(cae_rgb_to_nv12_kernel cae_rgb_to_nv12_graph PROPERTIES
  LABELS "cae;encode;gpu" TIMEOUT 120 SKIP_RETURN_CODE 77)
set_tests_properties(cae_policy_sink_graph PROPERTIES
  LABELS "cae;policy;gpu" TIMEOUT 120 SKIP_RETURN_CODE 77)

# The application: command line, validation and data-free runs of the synthetic use case. About
# 14 full runs (8 of them encodes) and some 100 fast failures.
add_test(NAME cae_application
  COMMAND ${CMAKE_COMMAND} -E env CAE_EXECUTABLE=$<TARGET_FILE:context_aware_encoding>
    CAE_ENCODE=$<BOOL:${CAE_ENABLE_ENCODE}>
    ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/common/test_application.py)
set_tests_properties(cae_application PROPERTIES
  LABELS "cae;application;gpu" TIMEOUT 900 SKIP_RETURN_CODE 77)

# Endoscopy use case with the real model and video (CAE_ENDOSCOPY_DATA_DIR).
if(CAE_ENDOSCOPY_DATA_DIR)
  add_test(NAME cae_endoscopy_inference
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/endoscopy/inference_smoke.py
      --binary $<TARGET_FILE:context_aware_encoding> --data ${CAE_ENDOSCOPY_DATA_DIR})
  # Four application runs of up to 300 s each, plus time for the Python checks.
  set_tests_properties(cae_endoscopy_inference PROPERTIES
    LABELS "cae;endoscopy;gpu;inference" TIMEOUT 1600 SKIP_RETURN_CODE 77)
  if(CAE_ENABLE_ENCODE)
    add_test(NAME cae_endoscopy_encode
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/endoscopy/cae_encode_smoke.py
        --binary $<TARGET_FILE:context_aware_encoding> --data ${CAE_ENDOSCOPY_DATA_DIR})
    # Four application runs of up to 300 s each, plus time for the Python checks. Without NVENC
    # (libnvidia-encode.so.1) it exits 77 as well.
    set_tests_properties(cae_endoscopy_encode PROPERTIES
      LABELS "cae;endoscopy;gpu;inference;encode" TIMEOUT 1300 SKIP_RETURN_CODE 77)
  endif()
endif()
