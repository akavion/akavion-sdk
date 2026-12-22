// Passive allowlisted telemetry self-reports; no transport or consent to
// export.
#pragma once
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "akavion/protocol/profile.h"
#include "akavion/protocol/strategy_reference.h"
namespace akavion::protocol::telemetry {
using profile::CudaModel;
using profile::Runtime;
using strategy::StrategyRef;
inline constexpr std::size_t max_record_bytes = 4096;
inline constexpr std::size_t max_registration_bytes = max_record_bytes;
inline constexpr std::size_t max_consent_bytes = 1024;
inline constexpr std::size_t max_outbox_health_bytes = 2048;
inline constexpr std::size_t max_batch_bytes = 262144;
inline constexpr std::size_t max_batch_records = 500;
inline constexpr std::size_t max_metrics = 32;
inline constexpr std::size_t max_bound_gpus = 16;
inline constexpr std::uint32_t max_world_size = 4096;
inline constexpr std::uint16_t min_heartbeat_seconds = 15;
inline constexpr std::uint16_t max_heartbeat_seconds = 600;
inline constexpr std::uint64_t max_utc_ns = 4102444800ULL * 1'000'000'000;
inline constexpr std::uint64_t max_event_age_ns =
    30ULL * 86'400 * 1'000'000'000;
inline constexpr std::uint64_t max_client_clock_lead_ns =
    120ULL * 1'000'000'000;
enum class EventSchema : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(EventSchema) noexcept;
enum class BatchSchema : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(BatchSchema) noexcept;
enum class OutboxHealthSchema : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(OutboxHealthSchema) noexcept;
enum class OutboxWriter : std::uint8_t { Open, Closed };
[[nodiscard]] std::string_view label(OutboxWriter) noexcept;
enum class ConsentVersion : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(ConsentVersion) noexcept;
enum class ConsentCategory : std::uint8_t {
  Planning,
  Lifecycle,
  Progress,
  Metrics,
  Evals,
  Accounting
};
[[nodiscard]] std::string_view label(ConsentCategory) noexcept;
enum class Kind : std::uint8_t {
  RunStarted,
  EmitterStarted,
  Heartbeat,
  Progress,
  Metrics,
  Eval,
  Failure,
  GpuVisibility,
  GpuBinding,
  ProcessInterval,
  RunEnded,
  OutboxDrops
};
[[nodiscard]] std::string_view label(Kind) noexcept;
enum class Mode : std::uint8_t {
  Profile,
  Optimize,
  BaselineFallback,
  TrialQualify,
  TrialLive,
  Generic
};
[[nodiscard]] std::string_view label(Mode) noexcept;
enum class ObservedFramework : std::uint8_t {
  TrlGrpo,
  VerlPpo,
  Unknown,
  SkyrlGrpo,
  MilesGrpo,
  SlimeGrpo
};
[[nodiscard]] std::string_view label(ObservedFramework) noexcept;
enum class SdkVersion : std::uint8_t { V070, V080 };
[[nodiscard]] std::string_view label(SdkVersion) noexcept;
enum class ExecutedStrategy : std::uint8_t {
  Baseline,
  RescoreFusion,
  ComposedExact
};
[[nodiscard]] std::string_view label(ExecutedStrategy) noexcept;
enum class Role : std::uint8_t { Coordinator, Rank, Worker };
[[nodiscard]] std::string_view label(Role) noexcept;
enum class WorkerKind : std::uint8_t {
  Trainer,
  Rollout,
  Reference,
  Critic,
  Reward,
  Other
};
[[nodiscard]] std::string_view label(WorkerKind) noexcept;
enum class Phase : std::uint8_t {
  Setup,
  Generation,
  Scoring,
  Reference,
  Reward,
  Update,
  WeightSync,
  Eval,
  Checkpoint,
  Idle,
  Teardown
};
[[nodiscard]] std::string_view label(Phase) noexcept;
enum class TimingBasis : std::uint8_t {
  HostMonotonicAsync,
  HostSynchronizedDiagnostic
};
[[nodiscard]] std::string_view label(TimingBasis) noexcept;
enum class FailureCode : std::uint8_t {
  GuardRefusal,
  GuardDrift,
  Oom,
  ExceptionPython,
  ExceptionNative,
  Signal,
  Deadline,
  OutboxFull,
  Unknown
};
[[nodiscard]] std::string_view label(FailureCode) noexcept;
enum class NativeReason : std::uint8_t {
  ActivationCostBoundExceeded,
  BackendException,
  Evaluation,
  FreshHorizonRequired,
  MisalignedGeneration,
  MultiProcess,
  NativeBuildMismatch,
  NativeFactsInvalid,
  NativePanic,
  NativeRecordFailedUnknownPartial,
  NoEngineMismatchCorrection,
  PartialTraining,
  ProfileBindingMismatch,
  RescoreFusionGuardFailed,
  RuntimeStepDrift,
  StochasticForward,
  TrainingManifest,
  UnknownRatioMode,
  UnrecognizedTrainerSource,
  UnsupportedLossType
};
[[nodiscard]] std::string_view label(NativeReason) noexcept;
enum class FallbackReason : std::uint8_t {
  PlanningConsentMissing,
  AuthorizationUnavailable,
  AuthorizationExpired,
  AuthorizationInvalid,
  StrategyNotApproved,
  PlannerUnavailable,
  PlannerTimeout,
  PlannerBusy,
  UnsupportedStack,
  LocalAdmissionFailed,
  StaticFusionRefused,
  StaticComposedRefused,
  ComposedExactGuardFailed
};
[[nodiscard]] std::string_view label(FallbackReason) noexcept;
enum class TerminalStatus : std::uint8_t {
  Completed,
  Failed,
  FailedPartial,
  Refused,
  Stopped
};
[[nodiscard]] std::string_view label(TerminalStatus) noexcept;
enum class Coverage : std::uint8_t { TrainerObserved, EntrypointOnly };
[[nodiscard]] std::string_view label(Coverage) noexcept;
enum class AllocationSource : std::uint8_t { OwnerDeclared, SchedulerReported };
[[nodiscard]] std::string_view label(AllocationSource) noexcept;
enum class RateSource : std::uint8_t { OwnerEntered };
[[nodiscard]] std::string_view label(RateSource) noexcept;
enum class AccountingBasis : std::uint8_t {
  ObservedProcessLowerBound,
  OwnerDeclaredAllocation,
  SchedulerReportedAllocation
};
[[nodiscard]] std::string_view label(AccountingBasis) noexcept;
enum class Nonfinite : std::uint8_t { Nan, Infinity, NegativeInfinity };
[[nodiscard]] std::string_view label(Nonfinite) noexcept;
enum class Rejection : std::uint8_t {
  RunIdMismatch,
  CoordinatorMismatch,
  RegistrationMismatch,
  ConsentRequired,
  UndeclaredMetric,
  UndeclaredEval,
  RankOutOfRange,
  EntrypointOnly,
  StrategyMismatch,
  TimestampRange,
  MonotonicOrder,
  InvalidArtifact
};
[[nodiscard]] std::string_view label(Rejection) noexcept;
[[nodiscard]] ConsentCategory category(Kind) noexcept;
// Owns validated bytes. Methods require a non-moved-from owner. Getter views
// borrow this owner until assignment/move/destruction; C++ cannot enforce this.
class MetricId {
 public:
  [[nodiscard]] static std::expected<MetricId, Error> parse(std::string_view);
  [[nodiscard]] std::string_view as_str() const noexcept { return value_; }
  auto operator<=>(const MetricId&) const = default;
  [[nodiscard]] bool is_builtin() const noexcept;

 private:
  explicit MetricId(std::string value) : value_(std::move(value)) {}
  std::string value_;
};
// Owns validated bytes. Methods require a non-moved-from owner. Getter views
// borrow this owner until assignment/move/destruction; C++ cannot enforce this.
class GpuKey {
 public:
  [[nodiscard]] static std::expected<GpuKey, Error> parse(std::string_view);
  [[nodiscard]] std::string_view as_str() const noexcept { return value_; }
  auto operator<=>(const GpuKey&) const = default;

 private:
  explicit GpuKey(std::string value) : value_(std::move(value)) {}
  std::string value_;
};
class NonZeroCount {
 public:
  [[nodiscard]] static std::expected<NonZeroCount, Error> create(std::uint64_t);
  [[nodiscard]] std::uint64_t get() const noexcept { return value_; }
  auto operator<=>(const NonZeroCount&) const = default;

 private:
  explicit NonZeroCount(std::uint64_t value) : value_(value) {}
  std::uint64_t value_;
};
// Preserves serde_json Number's unsigned/signed/f64 representation, including
// -0.
class FiniteMetric {
 public:
  [[nodiscard]] static std::expected<FiniteMetric, Error> parse(
      std::string_view);
  [[nodiscard]] static std::optional<FiniteMetric> from_f64(double);
  [[nodiscard]] std::optional<double> as_f64() const noexcept;
  [[nodiscard]] std::expected<std::string, Error> json() const;
  bool operator==(const FiniteMetric&) const = default;

 private:
  explicit FiniteMetric(std::variant<std::uint64_t, std::int64_t, double> value)
      : value_(value) {}
  std::variant<std::uint64_t, std::int64_t, double> value_;
};
// Native storage for MetricValue's nonfinite alternative, not a standalone
// Rust serde type. Decode through MetricValue.
struct TaggedMetric {
  Nonfinite nonfinite;
  bool operator==(const TaggedMetric&) const = default;
};
using MetricValue = std::variant<FiniteMetric, TaggedMetric>;
[[nodiscard]] MetricValue metric_from_f64(double);
struct Consent {
  ConsentVersion schema;
  std::vector<ConsentCategory> categories;
  bool operator==(const Consent&) const = default;
  static std::expected<Consent, Error> parse(std::string_view);
  std::expected<void, Error> validate() const;
  bool allows(ConsentCategory) const;
  bool allows_kind(Kind) const;
};
struct RunStarted {
  Mode mode;
  ObservedFramework framework;
  Coverage coverage;
  SdkVersion sdk_version;
  std::optional<SdkVersion> adapter_version;
  Runtime runtime_version;
  std::optional<StrategyRef> strategy;
  std::optional<UuidV4> authorization_id;
  std::optional<FallbackReason> fallback_reason;
  std::optional<std::uint64_t> horizon_steps;
  Role role;
  std::uint32_t world_size;
  std::uint16_t heartbeat_interval_s;
  ConsentVersion consent_version;
  std::vector<ConsentCategory> consent_categories;
  std::vector<MetricId> declared_metric_ids;
  std::vector<MetricId> declared_eval_ids;
  bool operator==(const RunStarted&) const = default;
};
struct Registration {
  UuidV4 emitter_id;
  Mode mode;
  ObservedFramework framework;
  Coverage coverage;
  SdkVersion sdk_version;
  std::optional<SdkVersion> adapter_version;
  Runtime runtime_version;
  std::optional<StrategyRef> strategy;
  std::optional<UuidV4> authorization_id;
  std::optional<FallbackReason> fallback_reason;
  std::optional<std::uint64_t> horizon_steps;
  Role role;
  std::uint32_t world_size;
  std::uint16_t heartbeat_interval_s;
  ConsentVersion consent_version;
  std::vector<ConsentCategory> consent_categories;
  std::vector<MetricId> declared_metric_ids;
  std::vector<MetricId> declared_eval_ids;
  bool operator==(const Registration&) const = default;
  static std::expected<Registration, Error> parse(std::string_view);
  std::expected<void, Error> validate() const;
  bool allows(ConsentCategory) const;
  bool allows_planning() const;
  std::expected<std::string, Error> canonical_bytes() const;
  RunStarted start_metadata() const;

 private:
  std::expected<void, Error> validate_metadata() const;
  friend struct RunEvent;
};
struct Metric {
  MetricId id;
  MetricValue value;
  bool operator==(const Metric&) const = default;
};
struct EmitterStarted {
  Role role;
  std::optional<std::uint32_t> rank;
  WorkerKind worker_kind;
  bool operator==(const EmitterStarted&) const = default;
};
struct Heartbeat {
  std::uint64_t completed_steps;
  Phase phase;
  bool operator==(const Heartbeat&) const = default;
};
struct Metrics {
  std::uint64_t step;
  std::vector<Metric> values;
  bool operator==(const Metrics&) const = default;
};
struct Eval {
  std::uint64_t step;
  MetricId eval_id;
  std::vector<Metric> values;
  bool operator==(const Eval&) const = default;
};
struct Failure {
  FailureCode code;
  std::optional<NativeReason> reason;
  Phase phase;
  std::uint64_t last_completed_step;
  bool update_may_be_partial;
  bool operator==(const Failure&) const = default;
};
struct VisibleGpuGroup {
  CudaModel model;
  std::uint32_t count;
  bool operator==(const VisibleGpuGroup&) const = default;
};
struct GpuVisibility {
  std::vector<VisibleGpuGroup> models;
  bool operator==(const GpuVisibility&) const = default;
};
struct BoundGpu {
  GpuKey gpu_key;
  CudaModel model;
  std::uint16_t memory_gib;
  bool operator==(const BoundGpu&) const = default;
};
struct GpuBinding {
  std::vector<BoundGpu> gpus;
  bool operator==(const GpuBinding&) const = default;
};
struct ProcessInterval {
  std::uint64_t start_utc_ns;
  std::optional<std::uint64_t> end_utc_ns;
  std::uint64_t start_mono_ns;
  std::optional<std::uint64_t> end_mono_ns;
  bool operator==(const ProcessInterval&) const = default;
};
struct RunEnded {
  TerminalStatus status;
  std::uint64_t completed_steps;
  std::optional<ExecutedStrategy> executed_strategy;
  std::optional<FallbackReason> fallback_reason;
  std::optional<std::string> record_sha256;
  bool operator==(const RunEnded&) const = default;
};
struct Progress {
  std::uint64_t from_step;
  std::uint64_t to_step;
  std::uint64_t completed_steps;
  std::optional<std::uint64_t> samples;
  std::optional<std::uint64_t> tokens;
  std::map<Phase, std::uint64_t> phase_ns;
  TimingBasis timing_basis;
  bool operator==(const Progress&) const = default;
};
struct OutboxDrops {
  std::map<Kind, std::uint64_t> counts;
  bool operator==(const OutboxDrops&) const = default;
};
struct OutboxHealth {
  OutboxHealthSchema schema;
  UuidV4 emitter_id;
  std::uint64_t published_through_seq;
  OutboxWriter writer;
  std::map<Kind, NonZeroCount> dropped;
  std::uint64_t append_failed;
  std::uint64_t durability_uncertain;
  std::uint64_t health_write_failures;
  bool operator==(const OutboxHealth&) const = default;
  static std::expected<OutboxHealth, Error> parse(std::string_view);
  std::expected<std::string, Error> canonical_bytes() const;
  std::expected<OutboxHealth, Error> merge(const OutboxHealth&) const;
};
using EventBody =
    std::variant<RunStarted, EmitterStarted, Heartbeat, Progress, Metrics, Eval,
                 Failure, GpuVisibility, GpuBinding, ProcessInterval, RunEnded,
                 OutboxDrops>;
[[nodiscard]] Kind kind(const EventBody&) noexcept;
struct ReplayKey {
  UuidV4 run_id;
  UuidV4 emitter_id;
  std::uint64_t seq;
  auto operator<=>(const ReplayKey&) const = default;
};
enum class Replay : std::uint8_t { New, Duplicate, Conflict };
enum class ClockStatus : std::uint8_t { WithinWindow, Suspect };
struct RunEvent {
  EventSchema schema;
  UuidV4 run_id, emitter_id;
  std::uint64_t seq, utc_ns, mono_ns;
  ConsentVersion consent_version;
  EventBody body;
  bool operator==(const RunEvent&) const = default;
  [[nodiscard]] static std::expected<RunEvent, Error> parse(std::string_view);
  [[nodiscard]] std::expected<void, Error> validate_local() const;
  [[nodiscard]] std::expected<std::string, Error> canonical_bytes() const;
  [[nodiscard]] std::expected<Registration, Error> registration() const;
  [[nodiscard]] std::expected<void, Rejection> validate_for_upload(
      const UuidV4&, const Registration&) const;
  [[nodiscard]] ReplayKey replay_key() const;
  [[nodiscard]] std::expected<std::string, Error> digest() const;
  [[nodiscard]] std::expected<Replay, Error> replay_against(
      std::optional<std::string_view>) const;
  [[nodiscard]] std::optional<std::uint64_t> completed_steps() const;
  [[nodiscard]] std::expected<void, Rejection> validate_first() const;
  [[nodiscard]] std::expected<void, Rejection> validate_follows(
      const RunEvent&) const;
  [[nodiscard]] std::expected<ClockStatus, Rejection> clock_at_receipt(
      std::uint64_t) const;

 private:
  [[nodiscard]] std::expected<void, Error> validate_payload() const;
  friend struct EventBatch;
};
struct EventBatch {
  BatchSchema schema;
  std::vector<RunEvent> records;
  bool operator==(const EventBatch&) const = default;
  [[nodiscard]] static std::expected<EventBatch, Error> parse(std::string_view);
  [[nodiscard]] std::expected<std::string, Error> canonical_bytes() const;
};
// Explicit raw serde DTO helpers (not semantic admission). Object-only
// artifact APIs above remain separate. Raw serde inputs have no byte cap;
// parser work/storage is bounded by the supplied bytes and fixed nesting.
// Exceptions may propagate in C++ only;
// callers must contain allocation failures at foreign/process boundaries.
template <typename T>
[[nodiscard]] std::expected<T, Error> decode_value(std::string_view);
template <typename T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(const T&);
extern template std::expected<EventSchema, Error> decode_value<EventSchema>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<EventSchema>(
    const EventSchema&);
extern template std::expected<BatchSchema, Error> decode_value<BatchSchema>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<BatchSchema>(
    const BatchSchema&);
extern template std::expected<OutboxHealthSchema, Error>
    decode_value<OutboxHealthSchema>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<OutboxHealthSchema>(const OutboxHealthSchema&);
extern template std::expected<OutboxWriter, Error> decode_value<OutboxWriter>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<OutboxWriter>(
    const OutboxWriter&);
extern template std::expected<ConsentVersion, Error>
    decode_value<ConsentVersion>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<ConsentVersion>(const ConsentVersion&);
extern template std::expected<ConsentCategory, Error>
    decode_value<ConsentCategory>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<ConsentCategory>(const ConsentCategory&);
extern template std::expected<Kind, Error> decode_value<Kind>(std::string_view);
extern template std::expected<std::string, Error> serialize_value<Kind>(
    const Kind&);
extern template std::expected<Mode, Error> decode_value<Mode>(std::string_view);
extern template std::expected<std::string, Error> serialize_value<Mode>(
    const Mode&);
extern template std::expected<ObservedFramework, Error>
    decode_value<ObservedFramework>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<ObservedFramework>(const ObservedFramework&);
extern template std::expected<SdkVersion, Error> decode_value<SdkVersion>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<SdkVersion>(
    const SdkVersion&);
extern template std::expected<ExecutedStrategy, Error>
    decode_value<ExecutedStrategy>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<ExecutedStrategy>(const ExecutedStrategy&);
extern template std::expected<Role, Error> decode_value<Role>(std::string_view);
extern template std::expected<std::string, Error> serialize_value<Role>(
    const Role&);
extern template std::expected<WorkerKind, Error> decode_value<WorkerKind>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<WorkerKind>(
    const WorkerKind&);
extern template std::expected<Phase, Error> decode_value<Phase>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Phase>(
    const Phase&);
extern template std::expected<TimingBasis, Error> decode_value<TimingBasis>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<TimingBasis>(
    const TimingBasis&);
extern template std::expected<FailureCode, Error> decode_value<FailureCode>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<FailureCode>(
    const FailureCode&);
extern template std::expected<NativeReason, Error> decode_value<NativeReason>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<NativeReason>(
    const NativeReason&);
extern template std::expected<FallbackReason, Error>
    decode_value<FallbackReason>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<FallbackReason>(const FallbackReason&);
extern template std::expected<TerminalStatus, Error>
    decode_value<TerminalStatus>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<TerminalStatus>(const TerminalStatus&);
extern template std::expected<Coverage, Error> decode_value<Coverage>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Coverage>(
    const Coverage&);
extern template std::expected<AllocationSource, Error>
    decode_value<AllocationSource>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<AllocationSource>(const AllocationSource&);
extern template std::expected<RateSource, Error> decode_value<RateSource>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<RateSource>(
    const RateSource&);
extern template std::expected<AccountingBasis, Error>
    decode_value<AccountingBasis>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<AccountingBasis>(const AccountingBasis&);
extern template std::expected<Nonfinite, Error> decode_value<Nonfinite>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Nonfinite>(
    const Nonfinite&);
extern template std::expected<Rejection, Error> decode_value<Rejection>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Rejection>(
    const Rejection&);
extern template std::expected<MetricId, Error> decode_value<MetricId>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<MetricId>(
    const MetricId&);
extern template std::expected<GpuKey, Error> decode_value<GpuKey>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<GpuKey>(
    const GpuKey&);
extern template std::expected<FiniteMetric, Error> decode_value<FiniteMetric>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<FiniteMetric>(
    const FiniteMetric&);
extern template std::expected<MetricValue, Error> decode_value<MetricValue>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<MetricValue>(
    const MetricValue&);
extern template std::expected<std::string, Error> serialize_value<TaggedMetric>(
    const TaggedMetric&);
extern template std::expected<StrategyRef, Error> decode_value<StrategyRef>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<StrategyRef>(
    const StrategyRef&);
extern template std::expected<Consent, Error> decode_value<Consent>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Consent>(
    const Consent&);
extern template std::expected<RunStarted, Error> decode_value<RunStarted>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<RunStarted>(
    const RunStarted&);
extern template std::expected<Registration, Error> decode_value<Registration>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Registration>(
    const Registration&);
extern template std::expected<Metric, Error> decode_value<Metric>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Metric>(
    const Metric&);
extern template std::expected<EmitterStarted, Error>
    decode_value<EmitterStarted>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<EmitterStarted>(const EmitterStarted&);
extern template std::expected<Heartbeat, Error> decode_value<Heartbeat>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Heartbeat>(
    const Heartbeat&);
extern template std::expected<Metrics, Error> decode_value<Metrics>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Metrics>(
    const Metrics&);
extern template std::expected<Eval, Error> decode_value<Eval>(std::string_view);
extern template std::expected<std::string, Error> serialize_value<Eval>(
    const Eval&);
extern template std::expected<Failure, Error> decode_value<Failure>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Failure>(
    const Failure&);
extern template std::expected<VisibleGpuGroup, Error>
    decode_value<VisibleGpuGroup>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<VisibleGpuGroup>(const VisibleGpuGroup&);
extern template std::expected<GpuVisibility, Error> decode_value<GpuVisibility>(
    std::string_view);
extern template std::expected<std::string, Error>
serialize_value<GpuVisibility>(const GpuVisibility&);
extern template std::expected<BoundGpu, Error> decode_value<BoundGpu>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<BoundGpu>(
    const BoundGpu&);
extern template std::expected<GpuBinding, Error> decode_value<GpuBinding>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<GpuBinding>(
    const GpuBinding&);
extern template std::expected<ProcessInterval, Error>
    decode_value<ProcessInterval>(std::string_view);
extern template std::expected<std::string, Error>
serialize_value<ProcessInterval>(const ProcessInterval&);
extern template std::expected<RunEnded, Error> decode_value<RunEnded>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<RunEnded>(
    const RunEnded&);
extern template std::expected<Progress, Error> decode_value<Progress>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<Progress>(
    const Progress&);
extern template std::expected<OutboxDrops, Error> decode_value<OutboxDrops>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<OutboxDrops>(
    const OutboxDrops&);
extern template std::expected<OutboxHealth, Error> decode_value<OutboxHealth>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<OutboxHealth>(
    const OutboxHealth&);
extern template std::expected<std::string, Error> serialize_value<EventBody>(
    const EventBody&);
extern template std::expected<std::string, Error> serialize_value<RunEvent>(
    const RunEvent&);
extern template std::expected<std::string, Error> serialize_value<EventBatch>(
    const EventBatch&);
}  // namespace akavion::protocol::telemetry

namespace std {
template <>
struct hash<akavion::protocol::telemetry::MetricId> {
  size_t operator()(
      const akavion::protocol::telemetry::MetricId& v) const noexcept {
    return hash<string_view>{}(v.as_str());
  }
};
template <>
struct hash<akavion::protocol::telemetry::GpuKey> {
  size_t operator()(
      const akavion::protocol::telemetry::GpuKey& v) const noexcept {
    return hash<string_view>{}(v.as_str());
  }
};
template <>
struct hash<akavion::protocol::telemetry::ReplayKey> {
  size_t operator()(
      const akavion::protocol::telemetry::ReplayKey& v) const noexcept {
    auto out = hash<string_view>{}(v.run_id.as_str());
    out ^= hash<string_view>{}(v.emitter_id.as_str()) + size_t{0x9e3779b9} +
           (out << 6U) + (out >> 2U);
    out ^= hash<uint64_t>{}(v.seq) + size_t{0x9e3779b9} + (out << 6U) +
           (out >> 2U);
    return out;
  }
};
}  // namespace std
