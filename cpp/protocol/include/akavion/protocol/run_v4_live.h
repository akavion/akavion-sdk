#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <string>
#include <string_view>

#include "akavion/protocol/profile.h"

namespace akavion::protocol::run {
enum class Source : std::uint8_t { RuntimeObservation, TestScaffold };
enum class Validation : std::uint8_t {
  CpuTestedOnlyCudaVllmUnvalidatedNoOutcome
};
[[nodiscard]] std::string_view label(Source value) noexcept;
[[nodiscard]] std::string_view label(Validation value) noexcept;
}  // namespace akavion::protocol::run
namespace akavion::protocol::run_v4 {
inline constexpr std::size_t max_live_bytes = 8192;
enum class LiveSchemaV2 : std::uint8_t { V2 };
enum class LiveScopeV2 : std::uint8_t { CandidateOnly };
enum class CoverageReason : std::uint8_t {
  FirstWindow,
  NoZeroRow,
  NoMicrostepSaved,
  NonfiniteAdvantage,
  NonfiniteZeroRowForward,
  ProbeFailed,
  AccumulationWindow,
  InputsNotBuffered,
  UnexpectedBatchKeys,
  RowShape,
  UnrecognizedTrainerSource,
  Tools,
  StochasticForward,
  NoEngineMismatchCorrection,
  MisalignedGeneration,
  UnsupportedLossType,
  UnknownRatioMode,
  MultiProcess,
  Disabled,
};
[[nodiscard]] std::string_view label(LiveSchemaV2 value) noexcept;
[[nodiscard]] std::string_view label(LiveScopeV2 value) noexcept;
[[nodiscard]] std::string_view label(CoverageReason value) noexcept;
// Owned raw DTO, including zero and over-limit counts. Map iteration follows
// Rust enum declaration order, independently of label spelling. No authority.
struct ReasonCounts {
  std::map<CoverageReason, std::uint64_t> values{};
  bool operator==(const ReasonCounts&) const = default;
};
struct ComposedCounters {
  std::uint64_t rollout_batches{};
  std::uint64_t one_forward_batches{};
  ReasonCounts pinned_batches{};
  std::uint64_t windows{};
  std::uint64_t packed_windows{};
  std::uint64_t all_zero_windows{};
  ReasonCounts unpacked_windows{};
  ReasonCounts pinned_windows{};
  std::uint64_t rows{};
  std::uint64_t gradient_rows{};
  std::uint64_t witness_rows{};
  std::uint64_t probes{};
  std::uint64_t probe_failures{};
  std::uint64_t late_rescoring_passes{};
  bool nonfinite_state{};
  bool disabled{};
  bool complete{};
  bool operator==(const ComposedCounters&) const = default;
  [[nodiscard]] std::expected<void, Error> validate() const;
};
struct LiveV2 {
  LiveSchemaV2 schema{};
  std::string trial_id{};
  std::string profile_sha256{};
  std::string report_sha256{};
  std::uint64_t created_at{};
  run::Source source{};
  LiveScopeV2 scope{};
  run::Validation validation{};
  profile::Attestation attestation{};
  profile::Runtime runtime{};
  profile::Stack stack{};
  profile::Device device{};
  bool gradient_checkpointing{};
  std::uint64_t warmup_steps{};
  std::uint64_t window_steps{};
  std::uint64_t horizon_steps{};
  std::uint64_t all_in_host_wall_us{};
  bool complete{};
  ComposedCounters counters{};
  bool operator==(const LiveV2&) const = default;
  [[nodiscard]] static std::expected<LiveV2, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;
};
// Bounded 8192-byte object/newtype-map DTO subset of derived/custom serde.
// Known records require object form; reason counts are objects, never arrays.
// This does not semantically validate and preserves representable invalid DTOs.
template <typename T>
concept LiveDto =
    std::same_as<T, LiveV2> || std::same_as<T, ComposedCounters> ||
    std::same_as<T, ReasonCounts>;
template <typename T>
concept LiveScalar =
    std::same_as<T, LiveSchemaV2> || std::same_as<T, LiveScopeV2> ||
    std::same_as<T, CoverageReason> || std::same_as<T, run::Source> ||
    std::same_as<T, run::Validation>;
template <LiveDto T>
[[nodiscard]] std::expected<T, Error> decode_value(std::string_view bytes);
template <LiveScalar T>
[[nodiscard]] std::expected<T, Error> decode_scalar(std::string_view bytes);
// Compact serde field/map order, without validation, newline or output cap.
// Refuses malformed UTF-8 and forged enum values with fixed Error diagnostics.
template <typename T>
  requires(LiveDto<T> || LiveScalar<T>)
[[nodiscard]] std::expected<std::string, Error> serialize_value(const T& value);
#define AKAVION_LIVE_DTO(T)                                                  \
  extern template std::expected<T, Error> decode_value<T>(std::string_view); \
  extern template std::expected<std::string, Error> serialize_value<T>(      \
      const T&);
AKAVION_LIVE_DTO(ReasonCounts)
AKAVION_LIVE_DTO(ComposedCounters)
AKAVION_LIVE_DTO(LiveV2)
#undef AKAVION_LIVE_DTO
#define AKAVION_LIVE_SCALAR(T)                                                \
  extern template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  extern template std::expected<std::string, Error> serialize_value<T>(       \
      const T&);
AKAVION_LIVE_SCALAR(LiveSchemaV2)
AKAVION_LIVE_SCALAR(LiveScopeV2)
AKAVION_LIVE_SCALAR(CoverageReason)
AKAVION_LIVE_SCALAR(run::Source)
AKAVION_LIVE_SCALAR(run::Validation)
#undef AKAVION_LIVE_SCALAR
}  // namespace akavion::protocol::run_v4
