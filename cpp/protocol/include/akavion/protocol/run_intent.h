// Historical passive run values. See docs/compatibility.md.
#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "akavion/protocol/qualification.h"
#include "akavion/protocol/run_v4_request.h"

namespace akavion::protocol::run {
inline constexpr std::size_t max_live_bytes = 8192;
// Native object-only raw-serde helper domain; not a named product limit.
inline constexpr std::size_t max_serde_helper_bytes = 65537;
enum class ForecastMode : std::uint8_t {
  None,
  ConditionalEmpiricalLivePrefixAcknowledged
};
enum class LiveSchema : std::uint8_t { V1 };
enum class LiveScope : std::uint8_t {
  ActualGenerationRewardsAndRuntimeFusionHookPrefix
};
[[nodiscard]] std::string_view label(ForecastMode value) noexcept;
[[nodiscard]] std::string_view label(LiveSchema value) noexcept;
[[nodiscard]] std::string_view label(LiveScope value) noexcept;
// Owned mutable DTOs. No execution authority or persistent checked state.
// Copies own storage; memberwise copy assignment can partially change the
// destination if allocation throws. Reassign moved-from DTOs before use.
// References/views expire on mutation, vector growth, move or assignment.
struct Pair {
  qualification::PairOrder order{};
  std::uint64_t baseline_ns{};
  std::uint64_t candidate_ns{};
  std::uint64_t baseline_observer_ns{};
  std::uint64_t candidate_observer_ns{};
  bool work_equal{};
  bool trajectory_equal{};
  std::uint64_t fused_batches{};
  std::uint64_t fused_forwards{};
  std::uint64_t fallback_batches{};
  bool operator==(const Pair&) const = default;
};
struct Live {
  LiveSchema schema{};
  std::string trial_id;
  std::string profile_sha256;
  std::string report_sha256;
  std::uint64_t created_at{};
  Source source{};
  LiveScope scope{};
  Validation validation{};
  profile::Attestation attestation{};
  profile::Runtime runtime{};
  std::uint64_t warmup_steps{};
  std::uint64_t window_steps{};
  std::uint64_t horizon_steps{};
  std::uint64_t all_in_host_wall_us{};
  bool complete{};
  std::vector<Pair> pairs;
  bool operator==(const Live&) const = default;
  [[nodiscard]] static std::expected<Live, Error> parse(std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  // Validate, compact declaration order, exactly one LF; no output cap/reparse.
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;
};
struct Intent {
  Start start{};
  ForecastMode forecast{};
  std::optional<Live> live;
  std::optional<Costs> costs;
  bool operator==(const Intent&) const = default;
  [[nodiscard]] static std::expected<Intent, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
};
// No inherent Pair parser/validator/byte method, Costs validator or Intent byte
// method is added. Helpers below are a bounded subset of actual derived serde:
// 1..65537 input bytes, object records (also nested), string enums, required
// nullable live/costs. Raw vector lengths are not capped at eight. No
// validation.
template <typename T>
concept IntentDto =
    std::same_as<T, Pair> || std::same_as<T, Live> || std::same_as<T, Intent>;
template <typename T>
concept IntentScalar =
    std::same_as<T, ForecastMode> || std::same_as<T, LiveSchema> ||
    std::same_as<T, LiveScope> || std::same_as<T, Start> ||
    std::same_as<T, CostScope> || std::same_as<T, Source> ||
    std::same_as<T, Validation>;
template <IntentDto T>
[[nodiscard]] std::expected<T, Error> decode_value(std::string_view bytes);
template <IntentScalar T>
[[nodiscard]] std::expected<T, Error> decode_scalar(std::string_view bytes);
// Exact String TryFrom vocabulary. The view is synchronous and never retained.
template <IntentScalar T>
[[nodiscard]] std::expected<T, Error> try_from(std::string_view text);
// Compact and uncapped, no intrinsic validation/LF. Refuses native-only invalid
// UTF8/cast enums. Allocation/length exceptions may propagate to C++ callers.
template <typename T>
  requires(IntentDto<T> || IntentScalar<T>)
[[nodiscard]] std::expected<std::string, Error> serialize_value(const T& value);
#define AKAVION_INTENT_DTO(T)                                                \
  extern template std::expected<T, Error> decode_value<T>(std::string_view); \
  extern template std::expected<std::string, Error> serialize_value<T>(      \
      const T&);
AKAVION_INTENT_DTO(Pair)
AKAVION_INTENT_DTO(Live)
AKAVION_INTENT_DTO(Intent)
#undef AKAVION_INTENT_DTO
#define AKAVION_INTENT_SCALAR(T)                                              \
  extern template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  extern template std::expected<T, Error> try_from<T>(std::string_view);      \
  extern template std::expected<std::string, Error> serialize_value<T>(       \
      const T&);
AKAVION_INTENT_SCALAR(ForecastMode)
AKAVION_INTENT_SCALAR(LiveSchema)
AKAVION_INTENT_SCALAR(LiveScope)
AKAVION_INTENT_SCALAR(Start)
AKAVION_INTENT_SCALAR(CostScope)
AKAVION_INTENT_SCALAR(Source)
AKAVION_INTENT_SCALAR(Validation)
#undef AKAVION_INTENT_SCALAR
}  // namespace akavion::protocol::run
