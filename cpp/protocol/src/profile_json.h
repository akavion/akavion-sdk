// Private fixed record metadata: wire order, per-record field cap, requiredness
// and omission are explicit. Kept separate from the public DTO/API headers.
#pragma once
#include <array>
#include <tuple>

#include "akavion/protocol/profile.h"
namespace akavion::protocol::profile::detail {
template <typename T, typename M>
struct Field {
  std::string_view key;
  M T::* member;
  bool optional_omitted = false;
};
template <typename T>
struct Record;
template <>
struct Record<Stack> {
  using T = Stack;
  static constexpr auto fields = std::tuple{
      Field{"python", &T::python}, Field{"trl", &T::trl},
      Field{"torch", &T::torch},   Field{"transformers", &T::transformers},
      Field{"peft", &T::peft},     Field{"accelerate", &T::accelerate},
      Field{"vllm", &T::vllm},     Field{"runtime", &T::runtime}};
};
template <>
struct Record<Device> {
  using T = Device;
  static constexpr auto fields =
      std::tuple{Field{"kind", &T::kind}, Field{"cuda_model", &T::cuda_model},
                 Field{"visible_devices", &T::visible_devices},
                 Field{"physical_identity", &T::physical_identity}};
};
template <>
struct Record<Cleanup> {
  using T = Cleanup;
  static constexpr auto fields =
      std::tuple{Field{"scope", &T::scope},
                 Field{"term_attempted", &T::term_attempted},
                 Field{"term_result", &T::term_result},
                 Field{"kill_attempted", &T::kill_attempted},
                 Field{"kill_result", &T::kill_result},
                 Field{"forwarded_signal", &T::forwarded_signal},
                 Field{"forwarded_result", &T::forwarded_result}};
};
template <>
struct Record<Lifecycle> {
  using T = Lifecycle;
  static constexpr auto fields =
      std::tuple{Field{"mode", &T::mode},
                 Field{"start", &T::start},
                 Field{"warmup_steps", &T::warmup_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"horizon_steps", &T::horizon_steps},
                 Field{"cycle_steps", &T::cycle_steps},
                 Field{"stopped_at", &T::stopped_at},
                 Field{"model_saved", &T::model_saved},
                 Field{"resumable", &T::resumable},
                 Field{"discarded_steps", &T::discarded_steps},
                 Field{"child_wall_us", &T::child_wall_us},
                 Field{"exit", &T::exit},
                 Field{"cleanup", &T::cleanup}};
};
template <>
struct Record<ProductiveLifecycle> {
  using T = ProductiveLifecycle;
  static constexpr auto fields =
      std::tuple{Field{"mode", &T::mode},
                 Field{"start", &T::start},
                 Field{"warmup_steps", &T::warmup_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"horizon_steps", &T::horizon_steps},
                 Field{"cycle_steps", &T::cycle_steps},
                 Field{"observed_steps", &T::observed_steps},
                 Field{"stopped_at", &T::stopped_at},
                 Field{"observation_wall_us", &T::observation_wall_us}};
};
template <>
struct Record<Geometry> {
  using T = Geometry;
  static constexpr auto fields = std::tuple{
      Field{"num_generations", &T::num_generations},
      Field{"per_device_train_batch_size", &T::per_device_train_batch_size},
      Field{"gradient_accumulation_steps", &T::gradient_accumulation_steps},
      Field{"steps_per_generation", &T::steps_per_generation},
      Field{"num_iterations", &T::num_iterations},
      Field{"generation_batch_size", &T::generation_batch_size},
      Field{"max_completion_length", &T::max_completion_length},
      Field{"max_prompt_length_set", &T::max_prompt_length_set}};
};
template <>
struct Record<Method> {
  using T = Method;
  static constexpr auto fields =
      std::tuple{Field{"loss_type", &T::loss_type},
                 Field{"beta_zero", &T::beta_zero},
                 Field{"use_vllm", &T::use_vllm},
                 Field{"vllm_mode", &T::vllm_mode},
                 Field{"is_correction", &T::is_correction},
                 Field{"is_mode", &T::is_mode},
                 Field{"is_level", &T::is_level},
                 Field{"entropy_bonus", &T::entropy_bonus},
                 Field{"precision", &T::precision},
                 Field{"peft", &T::peft},
                 Field{"lora_rank_log2", &T::lora_rank_log2},
                 Field{"gradient_checkpointing", &T::gradient_checkpointing},
                 Field{"loss_kernel", &T::loss_kernel},
                 Field{"weight_sync", &T::weight_sync, true}};
};
template <>
struct Record<Model> {
  using T = Model;
  static constexpr auto fields = std::tuple{
      Field{"architecture", &T::architecture}, Field{"family", &T::family},
      Field{"params_log2", &T::params_log2},
      Field{"trainable_params_log2", &T::trainable_params_log2},
      Field{"class", &T::class_}};
};
template <>
struct Record<Blockers> {
  using T = Blockers;
  static constexpr auto fields = std::tuple{
      Field{"unrecognized_trainer_source", &T::unrecognized_trainer_source},
      Field{"stochastic_forward", &T::stochastic_forward},
      Field{"no_engine_mismatch_correction", &T::no_engine_mismatch_correction},
      Field{"misaligned_generation", &T::misaligned_generation},
      Field{"unsupported_loss_type", &T::unsupported_loss_type},
      Field{"unknown_ratio_mode", &T::unknown_ratio_mode},
      Field{"multi_process", &T::multi_process}};
};
template <>
struct Record<Observed> {
  using T = Observed;
  static constexpr auto fields = std::tuple{
      Field{"fused_lm_head_installed", &T::fused_lm_head_installed},
      Field{"custom_forward_semantics", &T::custom_forward_semantics},
      Field{"rescore_pass_ran", &T::rescore_pass_ran},
      Field{"reference_pass_ran", &T::reference_pass_ran},
      Field{"rescore_fusion_blockers", &T::rescore_fusion_blockers}};
};
template <>
struct Record<StepWall> {
  using T = StepWall;
  static constexpr auto fields =
      std::tuple{Field{"min", &T::min}, Field{"median", &T::median},
                 Field{"max", &T::max}};
};
template <>
struct Record<Setup> {
  using T = Setup;
  static constexpr auto fields =
      std::tuple{Field{"runtime_import_us", &T::runtime_import_us},
                 Field{"factory_us", &T::factory_us},
                 Field{"trainer_init_us", &T::trainer_init_us},
                 Field{"warmup_wall_us", &T::warmup_wall_us},
                 Field{"unattributed_launch_us", &T::unattributed_launch_us}};
};
template <>
struct Record<Span> {
  using T = Span;
  static constexpr auto fields =
      std::tuple{Field{"coverage", &T::coverage},
                 Field{"total_us", &T::total_us}, Field{"count", &T::count}};
};
template <>
struct Record<Phases> {
  using T = Phases;
  static constexpr auto fields =
      std::tuple{Field{"generation", &T::generation},
                 Field{"weight_sync", &T::weight_sync},
                 Field{"reward", &T::reward},
                 Field{"no_grad_scoring", &T::no_grad_scoring},
                 Field{"rollout_other", &T::rollout_other},
                 Field{"update_forward", &T::update_forward},
                 Field{"update_backward", &T::update_backward},
                 Field{"clip", &T::clip},
                 Field{"optimizer", &T::optimizer},
                 Field{"finish", &T::finish},
                 Field{"loop_other", &T::loop_other}};
};
template <>
struct Record<Timing> {
  using T = Timing;
  static constexpr auto fields =
      std::tuple{Field{"mode", &T::mode},
                 Field{"clock", &T::clock},
                 Field{"gpu_time", &T::gpu_time},
                 Field{"window_wall_us", &T::window_wall_us},
                 Field{"unattributed_us", &T::unattributed_us},
                 Field{"observer_us", &T::observer_us},
                 Field{"window_sync_us", &T::window_sync_us},
                 Field{"rounding_residual_ns", &T::rounding_residual_ns},
                 Field{"overhead_control", &T::overhead_control},
                 Field{"stats_materialization", &T::stats_materialization},
                 Field{"explicit_sync_count", &T::explicit_sync_count},
                 Field{"step_wall_us", &T::step_wall_us},
                 Field{"setup", &T::setup},
                 Field{"phases", &T::phases},
                 Field{"scoring_split", &T::scoring_split}};
};
template <>
struct Record<Memory> {
  using T = Memory;
  static constexpr auto fields =
      std::tuple{Field{"source", &T::source},
                 Field{"peak_allocated_mib", &T::peak_allocated_mib},
                 Field{"peak_reserved_mib", &T::peak_reserved_mib},
                 Field{"device_wide", &T::device_wide}};
};
template <>
struct Record<Rows> {
  using T = Rows;
  static constexpr auto fields = std::tuple{
      Field{"generations", &T::generations},
      Field{"generation_rows", &T::generation_rows},
      Field{"finite_exact_zero_rows", &T::finite_exact_zero_rows},
      Field{"nonfinite_rows", &T::nonfinite_rows},
      Field{"row_consumptions", &T::row_consumptions},
      Field{"zero_row_consumptions", &T::zero_row_consumptions},
      Field{"update_microbatches", &T::update_microbatches},
      Field{"all_zero_microbatches", &T::all_zero_microbatches},
      Field{"completion_tokens", &T::completion_tokens},
      Field{"zero_row_completion_tokens", &T::zero_row_completion_tokens},
      Field{"prompt_tokens", &T::prompt_tokens}};
};
template <>
struct Record<Histogram> {
  using T = Histogram;
  static constexpr auto fields =
      std::tuple{Field{"le_16", &T::le_16},     Field{"le_32", &T::le_32},
                 Field{"le_64", &T::le_64},     Field{"le_128", &T::le_128},
                 Field{"le_256", &T::le_256},   Field{"le_512", &T::le_512},
                 Field{"le_1024", &T::le_1024}, Field{"le_2048", &T::le_2048},
                 Field{"le_4096", &T::le_4096}, Field{"le_8192", &T::le_8192},
                 Field{"gt_8192", &T::gt_8192}};
};
template <>
struct Record<Lengths> {
  using T = Lengths;
  static constexpr auto fields = std::tuple{Field{"completion", &T::completion},
                                            Field{"prompt", &T::prompt}};
};
template <>
struct Record<ProfileSummary> {
  using T = ProfileSummary;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"profile_id", &T::profile_id},
                 Field{"created_at", &T::created_at},
                 Field{"source", &T::source},
                 Field{"evidence", &T::evidence},
                 Field{"attestation", &T::attestation},
                 Field{"framework", &T::framework},
                 Field{"stack", &T::stack},
                 Field{"device", &T::device},
                 Field{"lifecycle", &T::lifecycle},
                 Field{"geometry", &T::geometry},
                 Field{"method", &T::method},
                 Field{"model", &T::model},
                 Field{"observed", &T::observed},
                 Field{"timing", &T::timing},
                 Field{"memory", &T::memory},
                 Field{"rows", &T::rows},
                 Field{"lengths", &T::lengths}};
};
template <>
struct Record<ProfileSummaryV2> {
  using T = ProfileSummaryV2;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"profile_id", &T::profile_id},
                 Field{"created_at", &T::created_at},
                 Field{"source", &T::source},
                 Field{"evidence", &T::evidence},
                 Field{"attestation", &T::attestation},
                 Field{"framework", &T::framework},
                 Field{"stack", &T::stack},
                 Field{"device", &T::device},
                 Field{"lifecycle", &T::lifecycle},
                 Field{"geometry", &T::geometry},
                 Field{"method", &T::method},
                 Field{"model", &T::model},
                 Field{"observed", &T::observed},
                 Field{"timing", &T::timing},
                 Field{"memory", &T::memory},
                 Field{"rows", &T::rows},
                 Field{"lengths", &T::lengths}};
};
template <typename T>
struct Enum;
template <>
struct Enum<Schema> {
  static constexpr std::array values{Schema::AkavionProfileSummaryV1};
};
template <>
struct Enum<ProductiveSchema> {
  static constexpr std::array values{ProductiveSchema::V2};
};
template <>
struct Enum<Source> {
  static constexpr std::array values{Source::RuntimeObservation};
};
template <>
struct Enum<Evidence> {
  static constexpr std::array values{Evidence::BaselinePrefixObserved};
};
template <>
struct Enum<Attestation> {
  static constexpr std::array values{Attestation::SelfReported};
};
template <>
struct Enum<Framework> {
  static constexpr std::array values{Framework::TrlGrpo};
};
template <>
struct Enum<Python> {
  static constexpr std::array values{Python::V312};
};
template <>
struct Enum<Trl> {
  static constexpr std::array values{Trl::Def29c3};
};
template <>
struct Enum<Torch> {
  static constexpr std::array values{Torch::V2110};
};
template <>
struct Enum<Transformers> {
  static constexpr std::array values{Transformers::V4562};
};
template <>
struct Enum<PeftVersion> {
  static constexpr std::array values{PeftVersion::V0171};
};
template <>
struct Enum<Accelerate> {
  static constexpr std::array values{Accelerate::V1110};
};
template <>
struct Enum<VllmVersion> {
  static constexpr std::array values{VllmVersion::V0230, VllmVersion::Absent};
};
template <>
struct Enum<Runtime> {
  static constexpr std::array values{Runtime::V030, Runtime::V040,
                                     Runtime::V050, Runtime::V060,
                                     Runtime::V070, Runtime::V080};
};
template <>
struct Enum<DeviceKind> {
  static constexpr std::array values{DeviceKind::Cpu, DeviceKind::Cuda};
};
template <>
struct Enum<CudaModel> {
  static constexpr std::array values{
      CudaModel::A100Sxm440gb, CudaModel::A100Sxm480gb,
      CudaModel::H100Sxm580gb, CudaModel::L4,
      CudaModel::Other,        CudaModel::NotApplicable};
};
template <>
struct Enum<PhysicalIdentity> {
  static constexpr std::array values{PhysicalIdentity::NotObserved};
};
template <>
struct Enum<LifecycleMode> {
  static constexpr std::array values{LifecycleMode::DisposableCalibration};
};
template <>
struct Enum<Start> {
  static constexpr std::array values{Start::FactoryInputsFreshTrainerState};
};
template <>
struct Enum<StoppedAt> {
  static constexpr std::array values{StoppedAt::CycleBoundary};
};
template <>
struct Enum<Exit> {
  static constexpr std::array values{Exit::Complete};
};
template <>
struct Enum<CleanupScope> {
  static constexpr std::array values{CleanupScope::ProcessGroupOnly};
};
template <>
struct Enum<SignalResult> {
  static constexpr std::array values{SignalResult::NotAttempted,
                                     SignalResult::Signalled,
                                     SignalResult::NoSuchGroup};
};
template <>
struct Enum<ForwardedSignal> {
  static constexpr std::array values{
      ForwardedSignal::None, ForwardedSignal::Int, ForwardedSignal::Term,
      ForwardedSignal::Quit};
};
template <>
struct Enum<LossType> {
  static constexpr std::array values{
      LossType::Grpo,  LossType::Bnpo,  LossType::DrGrpo, LossType::Dapo,
      LossType::Luspo, LossType::Cispo, LossType::Sapo,   LossType::Vespo};
};
template <>
struct Enum<VllmMode> {
  static constexpr std::array values{VllmMode::None, VllmMode::Colocate};
};
template <>
struct Enum<IsMode> {
  static constexpr std::array values{
      IsMode::SequenceMask, IsMode::SequenceTruncate, IsMode::TokenMask,
      IsMode::TokenTruncate, IsMode::NotApplicable};
};
template <>
struct Enum<IsLevel> {
  static constexpr std::array values{IsLevel::Token, IsLevel::Sequence};
};
template <>
struct Enum<Precision> {
  static constexpr std::array values{Precision::Fp32, Precision::Bf16,
                                     Precision::Fp16};
};
template <>
struct Enum<Peft> {
  static constexpr std::array values{Peft::None, Peft::Lora, Peft::Preloaded};
};
template <>
struct Enum<EngineWeightSync> {
  static constexpr std::array values{EngineWeightSync::PeftOutOfPlace};
};
template <>
struct Enum<LossKernel> {
  static constexpr std::array values{LossKernel::TrlDefault, LossKernel::Liger,
                                     LossKernel::Other};
};
template <>
struct Enum<Architecture> {
  static constexpr std::array values{Architecture::Dense, Architecture::Moe};
};
template <>
struct Enum<Family> {
  static constexpr std::array values{Family::Qwen2, Family::Qwen3,
                                     Family::Llama, Family::Mistral,
                                     Family::Gemma, Family::Other};
};
template <>
struct Enum<ModelClass> {
  static constexpr std::array values{ModelClass::TransformersBuiltin,
                                     ModelClass::Custom};
};
template <>
struct Enum<TimingMode> {
  static constexpr std::array values{TimingMode::HostAsync,
                                     TimingMode::HostSynchronizedDiagnostic};
};
template <>
struct Enum<Clock> {
  static constexpr std::array values{Clock::HostMonotonic};
};
template <>
struct Enum<GpuTime> {
  static constexpr std::array values{GpuTime::NotMeasured};
};
template <>
struct Enum<Coverage> {
  static constexpr std::array values{
      Coverage::ObservedHostSpan, Coverage::InstrumentedNotInvoked,
      Coverage::NotApplicable, Coverage::NotInstrumented};
};
template <>
struct Enum<ScoringSplit> {
  static constexpr std::array values{ScoringSplit::Unknown};
};
template <>
struct Enum<OverheadControl> {
  static constexpr std::array values{OverheadControl::NotMeasured};
};
template <>
struct Enum<StatsMaterialization> {
  static constexpr std::array values{StatsMaterialization::WindowEnd};
};
template <>
struct Enum<MemorySource> {
  static constexpr std::array values{
      MemorySource::TorchCachingAllocatorThisProcess,
      MemorySource::NotApplicable};
};
template <>
struct Enum<DeviceWide> {
  static constexpr std::array values{DeviceWide::NotSampled};
};
template <>
struct Enum<ProductiveMode> {
  static constexpr std::array values{ProductiveMode::ProductiveObservation,
                                     ProductiveMode::EntrypointDisposable};
};
template <>
struct Enum<ProductiveStart> {
  static constexpr std::array values{
      ProductiveStart::EntrypointFreshTrainerState};
};
}  // namespace akavion::protocol::profile::detail
