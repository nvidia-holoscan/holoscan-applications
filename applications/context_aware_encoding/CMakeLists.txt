# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(context_aware_encoding_apps LANGUAGES NONE)
include(CTest)

# Also provide the CLI language switch for standalone application builds.
option(HOLOHUB_BUILD_CPP "Build support for C++" ON)

# Tests that need neither the SDK nor CUDA are registered outside the C++ dependency scope, so
# hosted CI runs them: the endoscopy data preparation (Python fixtures) and the host-only policy
# configuration parsers.
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME cae_endoscopy_data_preparation
    COMMAND ${Python3_EXECUTABLE} -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tests/endoscopy -p test_prepare_data.py -v)
  set_tests_properties(cae_endoscopy_data_preparation PROPERTIES
    LABELS "cae;endoscopy;data" TIMEOUT 60)

  include(CheckLanguage)
  check_language(CXX)
  if(CMAKE_CXX_COMPILER)
    enable_language(CXX)
    add_executable(cae_policy_config_test tests/policy/cae_policy_config_test.cpp)
    target_compile_features(cae_policy_config_test PRIVATE cxx_std_20)
    target_include_directories(cae_policy_config_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME cae_policy_config
      COMMAND cae_policy_config_test
        ${CMAKE_CURRENT_SOURCE_DIR}/use_cases/endoscopy/config.json
        ${CMAKE_CURRENT_SOURCE_DIR}/use_cases/synthetic/config.json)
    set_tests_properties(cae_policy_config PROPERTIES LABELS "cae;policy" TIMEOUT 60)
  else()
    message(WARNING
      "No C++ compiler was found, so the host-only test cae_policy_config (the use cases' policy "
      "configuration parsers) is not registered.")
  endif()
endif()

if(HOLOHUB_BUILD_CPP)
  add_subdirectory(cpp)
endif()

install(FILES README.md "${CMAKE_CURRENT_SOURCE_DIR}/../../LICENSE"
        DESTINATION share/context_aware_encoding)
install(FILES use_cases/endoscopy/config.json
        DESTINATION share/context_aware_encoding/use_cases/endoscopy)
# PROGRAMS keeps the script executable.
install(PROGRAMS use_cases/endoscopy/prepare_data.py
        DESTINATION share/context_aware_encoding/use_cases/endoscopy)
install(FILES use_cases/synthetic/config.json
        DESTINATION share/context_aware_encoding/use_cases/synthetic)
