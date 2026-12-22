// Private leaf metadata: declared fields, exact wire order and closed enums.
#pragma once
#include <array>
#include <tuple>

#include "akavion/protocol/run_v4_live.h"
#include "profile_json.h"
namespace akavion::protocol::m2f1::detail {
using profile::detail::Field;
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
template <>
struct Record<run_v4::ComposedCounters> {
  using T = run_v4::ComposedCounters;
  static constexpr auto fields =
      std::tuple{Field{"rollout_batches", &T::rollout_batches},
                 Field{"one_forward_batches", &T::one_forward_batches},
                 Field{"pinned_batches", &T::pinned_batches},
                 Field{"windows", &T::windows},
                 Field{"packed_windows", &T::packed_windows},
                 Field{"all_zero_windows", &T::all_zero_windows},
                 Field{"unpacked_windows", &T::unpacked_windows},
                 Field{"pinned_windows", &T::pinned_windows},
                 Field{"rows", &T::rows},
                 Field{"gradient_rows", &T::gradient_rows},
                 Field{"witness_rows", &T::witness_rows},
                 Field{"probes", &T::probes},
                 Field{"probe_failures", &T::probe_failures},
                 Field{"late_rescoring_passes", &T::late_rescoring_passes},
                 Field{"nonfinite_state", &T::nonfinite_state},
                 Field{"disabled", &T::disabled},
                 Field{"complete", &T::complete}};
};
template <>
struct Record<run_v4::LiveV2> {
  using T = run_v4::LiveV2;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"trial_id", &T::trial_id},
                 Field{"profile_sha256", &T::profile_sha256},
                 Field{"report_sha256", &T::report_sha256},
                 Field{"created_at", &T::created_at},
                 Field{"source", &T::source},
                 Field{"scope", &T::scope},
                 Field{"validation", &T::validation},
                 Field{"attestation", &T::attestation},
                 Field{"runtime", &T::runtime},
                 Field{"stack", &T::stack},
                 Field{"device", &T::device},
                 Field{"gradient_checkpointing", &T::gradient_checkpointing},
                 Field{"warmup_steps", &T::warmup_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"horizon_steps", &T::horizon_steps},
                 Field{"all_in_host_wall_us", &T::all_in_host_wall_us},
                 Field{"complete", &T::complete},
                 Field{"counters", &T::counters}};
};
template <>
struct Enum<run_v4::LiveSchemaV2> {
  static constexpr std::array values{run_v4::LiveSchemaV2::V2};
};
template <>
struct Enum<run_v4::LiveScopeV2> {
  static constexpr std::array values{run_v4::LiveScopeV2::CandidateOnly};
};
template <>
struct Enum<run_v4::CoverageReason> {
  static constexpr std::array values{
      run_v4::CoverageReason::FirstWindow,
      run_v4::CoverageReason::NoZeroRow,
      run_v4::CoverageReason::NoMicrostepSaved,
      run_v4::CoverageReason::NonfiniteAdvantage,
      run_v4::CoverageReason::NonfiniteZeroRowForward,
      run_v4::CoverageReason::ProbeFailed,
      run_v4::CoverageReason::AccumulationWindow,
      run_v4::CoverageReason::InputsNotBuffered,
      run_v4::CoverageReason::UnexpectedBatchKeys,
      run_v4::CoverageReason::RowShape,
      run_v4::CoverageReason::UnrecognizedTrainerSource,
      run_v4::CoverageReason::Tools,
      run_v4::CoverageReason::StochasticForward,
      run_v4::CoverageReason::NoEngineMismatchCorrection,
      run_v4::CoverageReason::MisalignedGeneration,
      run_v4::CoverageReason::UnsupportedLossType,
      run_v4::CoverageReason::UnknownRatioMode,
      run_v4::CoverageReason::MultiProcess,
      run_v4::CoverageReason::Disabled};
};
template <>
struct Enum<run::Source> {
  static constexpr std::array values{run::Source::RuntimeObservation,
                                     run::Source::TestScaffold};
};
template <>
struct Enum<run::Validation> {
  static constexpr std::array values{
      run::Validation::CpuTestedOnlyCudaVllmUnvalidatedNoOutcome};
};
}  // namespace akavion::protocol::m2f1::detail
