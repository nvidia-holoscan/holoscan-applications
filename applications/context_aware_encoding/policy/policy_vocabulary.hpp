// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Context-aware encoding (CAE) policy vocabulary, shared by every use case.
//
// A policy map assigns one codec-independent intent to each cell of a grid that spans the whole
// frame. Use cases never name QP values or codec block sizes; PolicyMapToDeltaQpOp translates these
// intents for a specific encoder profile.

#include <array>
#include <cstdint>
#include <string_view>

namespace context_aware_encoding {

// Wire values of the U8 policy map. Numeric order carries no priority; see policy_rank().
enum class CaePolicy : std::uint8_t {
  kNeutral = 0,
  kProtect = 1,
  kProtectStrong = 2,
  kDeprioritize = 3,
  kDeprioritizeStrong = 4,
};

inline constexpr std::uint8_t kMaxPolicyValue = 4U;
// Written for every cell whose model output is invalid. Consumers must reject any value above
// kMaxPolicyValue rather than encode with a corrupted policy.
inline constexpr std::uint8_t kInvalidPolicyValue = 255U;
inline constexpr std::uint32_t kPolicySchemaVersion = 1U;

inline constexpr std::array<std::string_view, kMaxPolicyValue + 1U> kPolicyNames{
    "neutral", "protect", "protect_strong", "deprioritize",
    "deprioritize_strong"};  // NOLINT(whitespace/indent_namespace)

// Lets the CUDA kernel call the shared helpers below; plain C++ builds see no annotation.
#if defined(__CUDACC__)
#define CAE_HOST_DEVICE __host__ __device__
#else
#define CAE_HOST_DEVICE
#endif

// Overlap resolution: a higher rank wins, and protection always outranks every other intent:
// ProtectStrong > Protect > Neutral > Deprioritize > DeprioritizeStrong. This is the only
// definition of the order; the host code, the CUDA kernel and the tests all use it.
[[nodiscard]] CAE_HOST_DEVICE constexpr int policy_rank(std::uint8_t policy) {
  switch (static_cast<CaePolicy>(policy)) {
    case CaePolicy::kProtectStrong:
      return 4;
    case CaePolicy::kProtect:
      return 3;
    case CaePolicy::kNeutral:
      return 2;
    case CaePolicy::kDeprioritize:
      return 1;
    case CaePolicy::kDeprioritizeStrong:
      return 0;
  }
  return -1;  // not a policy value
}
static_assert(policy_rank(2U) > policy_rank(1U) && policy_rank(1U) > policy_rank(0U) &&
                  policy_rank(0U) > policy_rank(3U) && policy_rank(3U) > policy_rank(4U) &&
                  policy_rank(4U) > policy_rank(kMaxPolicyValue + 1U),
              "protection must outrank every other policy");

[[nodiscard]] inline std::string_view policy_name(std::uint8_t policy) {
  return policy <= kMaxPolicyValue ? kPolicyNames[policy] : std::string_view{"invalid"};
}

}  // namespace context_aware_encoding
