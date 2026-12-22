// Post-reference veRL extension. Public configuration admission only.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace akavion::verl {
inline constexpr std::size_t kSourcePinCount = 33;
inline constexpr std::size_t kMegatronSourcePinCount = 7;
inline constexpr std::size_t kMaxFactsBytes = 32768;
inline constexpr std::size_t kMaxDecisionBytes = 4096;
inline constexpr std::string_view kCommit =
    "1876b06d0a3e4e71e06230be10af14492ca8a75b";

enum class Reason : std::uint8_t {
  InvalidFacts,
  NativeFailure,
  FrameworkIdentity,
  SourceIdentity,
  StackIdentity,
  Strategy,
  Trainer,
  Epochs,
  MiniBatch,
  Critic,
  Advantage,
  KlReward,
  RolloutCorrection,
  Loss,
  Distillation,
  SumPiSquared,
  RouterReplay,
  Model,
  StochasticForward,
  CustomCode,
  ParameterSync,
  ExecutionPath,
  Entropy,
  Capabilities,
  PackingLoss,
  KlLoss,
};
enum class Status : std::uint8_t {
  Refused,
  Baseline,
  Observe,
  Reuse,
  Composed
};
struct Decision {
  Status status{Status::Refused};
  std::array<Reason, 28> reasons{};
  std::size_t reason_count{};
  void add(Reason reason) noexcept;
};
struct SourcePin {
  std::string_view path;
  std::string_view git_blob_sha1;
};
[[nodiscard]] const std::array<SourcePin, kSourcePinCount>&
source_pins() noexcept;
[[nodiscard]] const std::array<SourcePin, kMegatronSourcePinCount>&
megatron_source_pins() noexcept;
[[nodiscard]] std::string_view label(Reason reason) noexcept;
// Owns all parsed values. No retained views, callback, mutable Python object,
// private planner, I/O, numerical monitor or framework import.
[[nodiscard]] Decision admit(std::string_view facts) noexcept;
[[nodiscard]] std::string decision_json(const Decision& decision);
}  // namespace akavion::verl
