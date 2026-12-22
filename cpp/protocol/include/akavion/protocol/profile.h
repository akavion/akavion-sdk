#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "akavion/protocol/uuid.h"

namespace akavion::protocol::profile {
// Public DTOs are owned, mutable and unvalidated. Writing does not grant
// execution authority. Enum casts can forge values in C++; validate/writer
// reject unknown values, without restoring Rust's static enum guarantees.
enum class Schema : std::uint8_t { AkavionProfileSummaryV1 };
[[nodiscard]] std::string_view label(Schema value) noexcept;
enum class ProductiveSchema : std::uint8_t { V2 };
[[nodiscard]] std::string_view label(ProductiveSchema value) noexcept;
enum class Source : std::uint8_t { RuntimeObservation };
[[nodiscard]] std::string_view label(Source value) noexcept;
enum class Evidence : std::uint8_t { BaselinePrefixObserved };
[[nodiscard]] std::string_view label(Evidence value) noexcept;
enum class Attestation : std::uint8_t { SelfReported };
[[nodiscard]] std::string_view label(Attestation value) noexcept;
enum class Framework : std::uint8_t { TrlGrpo };
[[nodiscard]] std::string_view label(Framework value) noexcept;
enum class Python : std::uint8_t { V312 };
[[nodiscard]] std::string_view label(Python value) noexcept;
enum class Trl : std::uint8_t { Def29c3 };
[[nodiscard]] std::string_view label(Trl value) noexcept;
enum class Torch : std::uint8_t { V2110 };
[[nodiscard]] std::string_view label(Torch value) noexcept;
enum class Transformers : std::uint8_t { V4562 };
[[nodiscard]] std::string_view label(Transformers value) noexcept;
enum class PeftVersion : std::uint8_t { V0171 };
[[nodiscard]] std::string_view label(PeftVersion value) noexcept;
enum class Accelerate : std::uint8_t { V1110 };
[[nodiscard]] std::string_view label(Accelerate value) noexcept;
enum class VllmVersion : std::uint8_t { V0230, Absent };
[[nodiscard]] std::string_view label(VllmVersion value) noexcept;
enum class Runtime : std::uint8_t { V030, V040, V050, V060, V070, V080 };
[[nodiscard]] std::string_view label(Runtime value) noexcept;
enum class DeviceKind : std::uint8_t { Cpu, Cuda };
[[nodiscard]] std::string_view label(DeviceKind value) noexcept;
enum class CudaModel : std::uint8_t {
  A100Sxm440gb,
  A100Sxm480gb,
  H100Sxm580gb,
  L4,
  Other,
  NotApplicable
};
[[nodiscard]] std::string_view label(CudaModel value) noexcept;
enum class PhysicalIdentity : std::uint8_t { NotObserved };
[[nodiscard]] std::string_view label(PhysicalIdentity value) noexcept;
enum class LifecycleMode : std::uint8_t { DisposableCalibration };
[[nodiscard]] std::string_view label(LifecycleMode value) noexcept;
enum class Start : std::uint8_t { FactoryInputsFreshTrainerState };
[[nodiscard]] std::string_view label(Start value) noexcept;
enum class StoppedAt : std::uint8_t { CycleBoundary };
[[nodiscard]] std::string_view label(StoppedAt value) noexcept;
enum class Exit : std::uint8_t { Complete };
[[nodiscard]] std::string_view label(Exit value) noexcept;
enum class CleanupScope : std::uint8_t { ProcessGroupOnly };
[[nodiscard]] std::string_view label(CleanupScope value) noexcept;
enum class SignalResult : std::uint8_t { NotAttempted, Signalled, NoSuchGroup };
[[nodiscard]] std::string_view label(SignalResult value) noexcept;
enum class ForwardedSignal : std::uint8_t { None, Int, Term, Quit };
[[nodiscard]] std::string_view label(ForwardedSignal value) noexcept;
enum class LossType : std::uint8_t {
  Grpo,
  Bnpo,
  DrGrpo,
  Dapo,
  Luspo,
  Cispo,
  Sapo,
  Vespo
};
[[nodiscard]] std::string_view label(LossType value) noexcept;
enum class VllmMode : std::uint8_t { None, Colocate };
[[nodiscard]] std::string_view label(VllmMode value) noexcept;
enum class IsMode : std::uint8_t {
  SequenceMask,
  SequenceTruncate,
  TokenMask,
  TokenTruncate,
  NotApplicable
};
[[nodiscard]] std::string_view label(IsMode value) noexcept;
enum class IsLevel : std::uint8_t { Token, Sequence };
[[nodiscard]] std::string_view label(IsLevel value) noexcept;
enum class Precision : std::uint8_t { Fp32, Bf16, Fp16 };
[[nodiscard]] std::string_view label(Precision value) noexcept;
enum class Peft : std::uint8_t { None, Lora, Preloaded };
[[nodiscard]] std::string_view label(Peft value) noexcept;
enum class EngineWeightSync : std::uint8_t { PeftOutOfPlace };
[[nodiscard]] std::string_view label(EngineWeightSync value) noexcept;
enum class LossKernel : std::uint8_t { TrlDefault, Liger, Other };
[[nodiscard]] std::string_view label(LossKernel value) noexcept;
enum class Architecture : std::uint8_t { Dense, Moe };
[[nodiscard]] std::string_view label(Architecture value) noexcept;
enum class Family : std::uint8_t { Qwen2, Qwen3, Llama, Mistral, Gemma, Other };
[[nodiscard]] std::string_view label(Family value) noexcept;
enum class ModelClass : std::uint8_t { TransformersBuiltin, Custom };
[[nodiscard]] std::string_view label(ModelClass value) noexcept;
enum class TimingMode : std::uint8_t { HostAsync, HostSynchronizedDiagnostic };
[[nodiscard]] std::string_view label(TimingMode value) noexcept;
enum class Clock : std::uint8_t { HostMonotonic };
[[nodiscard]] std::string_view label(Clock value) noexcept;
enum class GpuTime : std::uint8_t { NotMeasured };
[[nodiscard]] std::string_view label(GpuTime value) noexcept;
enum class Coverage : std::uint8_t {
  ObservedHostSpan,
  InstrumentedNotInvoked,
  NotApplicable,
  NotInstrumented
};
[[nodiscard]] std::string_view label(Coverage value) noexcept;
enum class ScoringSplit : std::uint8_t { Unknown };
[[nodiscard]] std::string_view label(ScoringSplit value) noexcept;
enum class OverheadControl : std::uint8_t { NotMeasured };
[[nodiscard]] std::string_view label(OverheadControl value) noexcept;
enum class StatsMaterialization : std::uint8_t { WindowEnd };
[[nodiscard]] std::string_view label(StatsMaterialization value) noexcept;
enum class MemorySource : std::uint8_t {
  TorchCachingAllocatorThisProcess,
  NotApplicable
};
[[nodiscard]] std::string_view label(MemorySource value) noexcept;
enum class DeviceWide : std::uint8_t { NotSampled };
[[nodiscard]] std::string_view label(DeviceWide value) noexcept;
enum class ProductiveMode : std::uint8_t {
  ProductiveObservation,
  EntrypointDisposable
};
[[nodiscard]] std::string_view label(ProductiveMode value) noexcept;
enum class ProductiveStart : std::uint8_t { EntrypointFreshTrainerState };
[[nodiscard]] std::string_view label(ProductiveStart value) noexcept;

struct Stack {
  Python python{Python::V312};
  Trl trl{Trl::Def29c3};
  Torch torch{Torch::V2110};
  Transformers transformers{Transformers::V4562};
  PeftVersion peft{PeftVersion::V0171};
  Accelerate accelerate{Accelerate::V1110};
  VllmVersion vllm{VllmVersion::V0230};
  Runtime runtime{Runtime::V030};
  bool operator==(const Stack&) const = default;
};

struct Device {
  DeviceKind kind{DeviceKind::Cpu};
  CudaModel cuda_model{CudaModel::A100Sxm440gb};
  std::uint64_t visible_devices{};
  PhysicalIdentity physical_identity{PhysicalIdentity::NotObserved};
  bool operator==(const Device&) const = default;
};

struct Cleanup {
  CleanupScope scope{CleanupScope::ProcessGroupOnly};
  bool term_attempted{};
  SignalResult term_result{SignalResult::NotAttempted};
  bool kill_attempted{};
  SignalResult kill_result{SignalResult::NotAttempted};
  ForwardedSignal forwarded_signal{ForwardedSignal::None};
  SignalResult forwarded_result{SignalResult::NotAttempted};
  bool operator==(const Cleanup&) const = default;
};

struct Lifecycle {
  LifecycleMode mode{LifecycleMode::DisposableCalibration};
  Start start{Start::FactoryInputsFreshTrainerState};
  std::uint64_t warmup_steps{};
  std::uint64_t window_steps{};
  std::uint64_t horizon_steps{};
  std::uint64_t cycle_steps{};
  StoppedAt stopped_at{StoppedAt::CycleBoundary};
  bool model_saved{};
  bool resumable{};
  std::uint64_t discarded_steps{};
  std::uint64_t child_wall_us{};
  Exit exit{Exit::Complete};
  Cleanup cleanup{};
  bool operator==(const Lifecycle&) const = default;
};

struct ProductiveLifecycle {
  ProductiveMode mode{ProductiveMode::ProductiveObservation};
  ProductiveStart start{ProductiveStart::EntrypointFreshTrainerState};
  std::uint64_t warmup_steps{};
  std::uint64_t window_steps{};
  std::uint64_t horizon_steps{};
  std::uint64_t cycle_steps{};
  std::uint64_t observed_steps{};
  StoppedAt stopped_at{StoppedAt::CycleBoundary};
  std::uint64_t observation_wall_us{};
  bool operator==(const ProductiveLifecycle&) const = default;
};

struct Geometry {
  std::uint64_t num_generations{};
  std::uint64_t per_device_train_batch_size{};
  std::uint64_t gradient_accumulation_steps{};
  std::uint64_t steps_per_generation{};
  std::uint64_t num_iterations{};
  std::uint64_t generation_batch_size{};
  std::uint64_t max_completion_length{};
  bool max_prompt_length_set{};
  bool operator==(const Geometry&) const = default;
};

struct Method {
  LossType loss_type{LossType::Grpo};
  bool beta_zero{};
  bool use_vllm{};
  VllmMode vllm_mode{VllmMode::None};
  bool is_correction{};
  IsMode is_mode{IsMode::SequenceMask};
  IsLevel is_level{IsLevel::Token};
  bool entropy_bonus{};
  Precision precision{Precision::Fp32};
  Peft peft{Peft::None};
  std::optional<std::uint64_t> lora_rank_log2{};
  bool gradient_checkpointing{};
  LossKernel loss_kernel{LossKernel::TrlDefault};
  std::optional<EngineWeightSync> weight_sync{};
  bool operator==(const Method&) const = default;
};

struct Model {
  Architecture architecture{Architecture::Dense};
  Family family{Family::Qwen2};
  std::uint64_t params_log2{};
  std::uint64_t trainable_params_log2{};
  ModelClass class_{ModelClass::TransformersBuiltin};
  bool operator==(const Model&) const = default;
};

struct Blockers {
  bool unrecognized_trainer_source{};
  bool stochastic_forward{};
  bool no_engine_mismatch_correction{};
  bool misaligned_generation{};
  bool unsupported_loss_type{};
  bool unknown_ratio_mode{};
  bool multi_process{};
  bool operator==(const Blockers&) const = default;
};

struct Observed {
  bool fused_lm_head_installed{};
  bool custom_forward_semantics{};
  bool rescore_pass_ran{};
  bool reference_pass_ran{};
  Blockers rescore_fusion_blockers{};
  bool operator==(const Observed&) const = default;
};

struct StepWall {
  std::uint64_t min{};
  std::uint64_t median{};
  std::uint64_t max{};
  bool operator==(const StepWall&) const = default;
};

struct Setup {
  std::uint64_t runtime_import_us{};
  std::uint64_t factory_us{};
  std::uint64_t trainer_init_us{};
  std::uint64_t warmup_wall_us{};
  std::uint64_t unattributed_launch_us{};
  bool operator==(const Setup&) const = default;
};

struct Span {
  Coverage coverage{Coverage::ObservedHostSpan};
  std::uint64_t total_us{};
  std::uint64_t count{};
  bool operator==(const Span&) const = default;
};

struct Phases {
  Span generation{};
  Span weight_sync{};
  Span reward{};
  Span no_grad_scoring{};
  Span rollout_other{};
  Span update_forward{};
  Span update_backward{};
  Span clip{};
  Span optimizer{};
  Span finish{};
  Span loop_other{};
  bool operator==(const Phases&) const = default;
};

struct Timing {
  TimingMode mode{TimingMode::HostAsync};
  Clock clock{Clock::HostMonotonic};
  GpuTime gpu_time{GpuTime::NotMeasured};
  std::uint64_t window_wall_us{};
  std::uint64_t unattributed_us{};
  std::uint64_t observer_us{};
  std::uint64_t window_sync_us{};
  std::uint64_t rounding_residual_ns{};
  OverheadControl overhead_control{OverheadControl::NotMeasured};
  StatsMaterialization stats_materialization{StatsMaterialization::WindowEnd};
  std::uint64_t explicit_sync_count{};
  StepWall step_wall_us{};
  Setup setup{};
  Phases phases{};
  ScoringSplit scoring_split{ScoringSplit::Unknown};
  bool operator==(const Timing&) const = default;
};

struct Memory {
  MemorySource source{MemorySource::TorchCachingAllocatorThisProcess};
  std::optional<std::uint64_t> peak_allocated_mib{};
  std::optional<std::uint64_t> peak_reserved_mib{};
  DeviceWide device_wide{DeviceWide::NotSampled};
  bool operator==(const Memory&) const = default;
};

struct Rows {
  std::uint64_t generations{};
  std::uint64_t generation_rows{};
  std::uint64_t finite_exact_zero_rows{};
  std::uint64_t nonfinite_rows{};
  std::uint64_t row_consumptions{};
  std::uint64_t zero_row_consumptions{};
  std::uint64_t update_microbatches{};
  std::uint64_t all_zero_microbatches{};
  std::uint64_t completion_tokens{};
  std::uint64_t zero_row_completion_tokens{};
  std::uint64_t prompt_tokens{};
  bool operator==(const Rows&) const = default;
};

struct Histogram {
  std::uint64_t le_16{};
  std::uint64_t le_32{};
  std::uint64_t le_64{};
  std::uint64_t le_128{};
  std::uint64_t le_256{};
  std::uint64_t le_512{};
  std::uint64_t le_1024{};
  std::uint64_t le_2048{};
  std::uint64_t le_4096{};
  std::uint64_t le_8192{};
  std::uint64_t gt_8192{};
  bool operator==(const Histogram&) const = default;
};

struct Lengths {
  Histogram completion{};
  Histogram prompt{};
  bool operator==(const Lengths&) const = default;
};

struct ProfileSummary {
  Schema schema{Schema::AkavionProfileSummaryV1};
  std::string profile_id{};
  std::uint64_t created_at{};
  Source source{Source::RuntimeObservation};
  Evidence evidence{Evidence::BaselinePrefixObserved};
  Attestation attestation{Attestation::SelfReported};
  Framework framework{Framework::TrlGrpo};
  Stack stack{};
  Device device{};
  Lifecycle lifecycle{};
  Geometry geometry{};
  Method method{};
  Model model{};
  Observed observed{};
  Timing timing{};
  Memory memory{};
  Rows rows{};
  Lengths lengths{};
  bool operator==(const ProfileSummary&) const = default;
  [[nodiscard]] static std::expected<ProfileSummary, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
};

struct ProfileSummaryV2 {
  ProductiveSchema schema{ProductiveSchema::V2};
  std::string profile_id{};
  std::uint64_t created_at{};
  Source source{Source::RuntimeObservation};
  Evidence evidence{Evidence::BaselinePrefixObserved};
  Attestation attestation{Attestation::SelfReported};
  Framework framework{Framework::TrlGrpo};
  Stack stack{};
  Device device{};
  ProductiveLifecycle lifecycle{};
  Geometry geometry{};
  Method method{};
  Model model{};
  Observed observed{};
  Timing timing{};
  Memory memory{};
  Rows rows{};
  Lengths lengths{};
  bool operator==(const ProfileSummaryV2&) const = default;
  [[nodiscard]] static std::expected<ProfileSummaryV2, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
};

// Object-form DTO decoding only: required nullable fields remain required;
// optional weight_sync permits omission or null. No semantic validation and
// no positional serde struct encoding support. Artifact parse is stricter.
[[nodiscard]] std::expected<ProfileSummary, Error> decode_value_v1(
    std::string_view bytes);
[[nodiscard]] std::expected<ProfileSummaryV2, Error> decode_value_v2(
    std::string_view bytes);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ProfileSummary& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ProfileSummaryV2& value);

class PublicSummary {
 public:
  using Value = std::variant<ProfileSummary, ProfileSummaryV2>;
  explicit PublicSummary(ProfileSummary value) : value_(std::move(value)) {}
  explicit PublicSummary(ProfileSummaryV2 value) : value_(std::move(value)) {}
  [[nodiscard]] const Value& value() const noexcept { return value_; }
  [[nodiscard]] std::string_view schema() const noexcept;
  [[nodiscard]] Framework framework() const;
  [[nodiscard]] Runtime runtime() const;
  [[nodiscard]] std::uint64_t created_at() const;
  [[nodiscard]] std::expected<std::string, Error> value_bytes() const;

 private:
  Value value_;
};

// Fresh checked values enter only through parse(). Owns both original bytes
// and typed state; no input buffer is borrowed. Copies own independent storage.
// Accessor references/views are invalidated by assignment, move or destruction.
// Moving transfers validity: the source must only be destroyed or assigned a
// valid artifact, never queried. C++ cannot enforce that moved-from contract.
class ProfileArtifact {
 public:
  [[nodiscard]] static std::expected<ProfileArtifact, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::string_view bytes() const noexcept { return bytes_; }
  [[nodiscard]] const PublicSummary& summary() const noexcept {
    return summary_;
  }
  [[nodiscard]] PublicSummary into_summary() && { return std::move(summary_); }

 private:
  ProfileArtifact(std::string bytes, PublicSummary summary)
      : bytes_(std::move(bytes)), summary_(std::move(summary)) {}
  std::string bytes_;
  PublicSummary summary_;
};
}  // namespace akavion::protocol::profile
