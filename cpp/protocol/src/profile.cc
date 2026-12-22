#include "akavion/protocol/profile.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <numeric>
#include <type_traits>

#include "profile_json.h"

namespace akavion::protocol::profile {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
struct StrictOptions : glz::opts {
  bool validate_skipped = true;
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
  bool concatenate = true;
};
constexpr auto strict = [] {
  StrictOptions options{};
  options.null_terminated = false;
  options.comments = false;
  options.minified = false;
  options.partial_read = false;
  options.internal = 0;
  return options;
}();
struct WriteOptions : glz::opts {
  bool escape_control_characters = true;
};
constexpr WriteOptions write_options{};
std::string_view trim(std::string_view bytes) {
  const auto first = bytes.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  return bytes.substr(first, bytes.find_last_not_of(" \t\r\n") - first + 1);
}
template <typename T>
struct Optional : std::false_type {};
template <typename T>
struct Optional<std::optional<T>> : std::true_type {};
template <typename T>
concept Record = requires { detail::Record<T>::fields; };
template <Record T>
constexpr auto record_fields = [] {
  constexpr auto fields = detail::Record<T>::fields;
  static_assert(
      std::apply(
          [](const auto&... field) {
            return (
                (!field.optional_omitted ||
                 Optional<std::remove_cvref_t<
                     decltype(std::declval<T&>().*(field.member))>>::value) &&
                ...);
          },
          fields),
      "Only std::optional profile fields may be omitted");
  return fields;
}();

// Each call owns at most its declared record's fields (max 18). The bounded
// Glaze container stays local: 9.1.0 cannot move its nontrivial pair elements.
// Nested raw_json strings own storage; no map overwrites duplicate keys, and
// keys are decoded before occurrence checks, including escaped aliases.
template <typename T>
bool read_value(T& value, std::string_view bytes, bool artifact) {
  bytes = trim(bytes);
  if constexpr (Record<T>) {
    constexpr auto metadata = record_fields<T>;
    constexpr auto count = std::tuple_size_v<decltype(metadata)>;
    if (bytes.empty() || bytes.front() != '{') return false;
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> fields;
    if (glz::read<strict>(fields, bytes)) return false;
    std::array<bool, count> seen{};
    for (const auto& [key, raw] : fields) {
      bool found = false;
      bool valid = true;
      std::size_t index = 0;
      std::apply(
          [&](const auto&... field) {
            (
                [&] {
                  if (key == field.key) {
                    found = true;
                    if (seen[index] || (artifact && field.optional_omitted &&
                                        trim(raw.str) == "null"))
                      valid = false;
                    else {
                      seen[index] = true;
                      valid =
                          read_value(value.*(field.member), raw.str, artifact);
                    }
                  }
                  ++index;
                }(),
                ...);
          },
          metadata);
      if (!found || !valid) return false;
    }
    bool complete = true;
    std::size_t index = 0;
    std::apply(
        [&](const auto&... field) {
          ((complete = complete && (seen[index++] || field.optional_omitted)),
           ...);
        },
        metadata);
    return complete;
  } else if constexpr (Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes, artifact)) return false;
    value = inner;
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    std::string text;
    if (glz::read<strict>(text, bytes)) return false;
    for (auto candidate : detail::Enum<T>::values) {
      if (text == label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    // serde_json rejects integer exponent/fraction forms and negative zero.
    if (bytes.empty() || !std::ranges::all_of(bytes, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto parsed =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return parsed.ec == std::errc{} &&
           parsed.ptr == bytes.data() + bytes.size();
  } else {
    return !glz::read<strict>(value, bytes);
  }
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes, bool artifact) {
  if (bytes.empty() || bytes.size() > 8192) return invalid;
  // Mandatory whole-document syntax/UTF-8 validation before pair extraction:
  // Glaze's pair reader alone accepts missing and trailing commas. This pass
  // has Glaze's fixed nesting limit; typed extraction follows a fixed tree.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  T value;
  if (!read_value(value, bytes, artifact)) return invalid;
  return value;
}

bool write_string(std::string& out, std::string_view text) {
  std::string encoded;
  if (glz::write<write_options>(text, encoded)) return false;
  // serde_json uses lowercase hex for control escapes, Glaze uses uppercase.
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    if (encoded[i] != '\\' || i + 1 >= encoded.size()) continue;
    if (encoded[i + 1] == 'u' && encoded.size() - i >= 6) {
      for (std::size_t j = i + 2; j < i + 6; ++j)
        if (encoded[j] >= 'A' && encoded[j] <= 'F')
          encoded[j] = static_cast<char>(encoded[j] - 'A' + 'a');
      i += 5;
    } else
      ++i;
  }
  out += encoded;
  return true;
}
template <typename T>
bool write_value(std::string& out, const T& value) {
  if constexpr (Record<T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... field) {
          (
              [&] {
                const auto& member = value.*(field.member);
                if constexpr (Optional<
                                  std::remove_cvref_t<decltype(member)>>::value)
                  if (field.optional_omitted && !member) return;
                if (!first) out += ',';
                first = false;
                okay = write_string(out, field.key) && okay;
                out += ':';
                okay = write_value(out, member) && okay;
              }(),
              ...);
        },
        record_fields<T>);
    out += '}';
    return okay;
  } else if constexpr (Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    const auto name = label(value);
    return !name.empty() && write_string(out, name);
  } else if constexpr (std::is_same_v<T, std::string>) {
    return write_string(out, value);
  } else if constexpr (std::is_same_v<T, bool>) {
    out += value ? "true" : "false";
    return true;
  } else {
    std::array<char, 20> digits{};
    const auto result =
        std::to_chars(digits.data(), digits.data() + digits.size(), value);
    if (result.ec != std::errc{}) return false;
    out.append(digits.data(),
               static_cast<std::size_t>(result.ptr - digits.data()));
    return true;
  }
}
template <typename T>
std::expected<std::string, Error> serialize(const T& value) {
  std::string out;
  if (!write_value(out, value)) return invalid;
  glz::skip skipped{};
  if (glz::read<strict>(skipped, out)) return invalid;
  return out;
}
// shape() bounds every integer before arithmetic, including optional values.
// Unknown forged enum values fail closed. No arithmetic walks untrusted facts.
template <typename T>
bool shape(const T& value, std::string_view key = {}) {
  if constexpr (Record<T>) {
    return std::apply(
        [&](const auto&... field) {
          return (shape(value.*(field.member), field.key) && ...);
        },
        record_fields<T>);
  } else if constexpr (Optional<T>::value) {
    return !value || shape(*value, key);
  } else if constexpr (std::is_enum_v<T>) {
    return !label(value).empty();
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    return value <= (key.ends_with("_us") || key == "min" || key == "median" ||
                             key == "max"
                         ? 1'000'000'000'000ULL
                         : 4'294'967'296ULL);
  } else
    return true;
}
std::array<const Span*, 11> spans(const Phases& p) {
  return {&p.generation,      &p.weight_sync,   &p.reward,
          &p.no_grad_scoring, &p.rollout_other, &p.update_forward,
          &p.update_backward, &p.clip,          &p.optimizer,
          &p.finish,          &p.loop_other};
}
std::array<std::uint64_t, 11> bins(const Histogram& h) {
  return {h.le_16,   h.le_32,   h.le_64,   h.le_128,  h.le_256, h.le_512,
          h.le_1024, h.le_2048, h.le_4096, h.le_8192, h.gt_8192};
}
std::uint64_t histogram_sum(const Histogram& h) {
  const auto counts = bins(h);
  return std::accumulate(counts.begin(), counts.end(), std::uint64_t{0});
}
bool fits_maximum(const Histogram& h, std::uint64_t maximum) {
  const auto counts = bins(h);
  constexpr std::array<std::uint64_t, 11> lower{0,   16,   32,   64,   128, 256,
                                                512, 1024, 2048, 4096, 8192};
  for (std::size_t i = 1; i < counts.size(); ++i)
    if (counts[i] != 0 && maximum <= lower[i]) return false;
  return true;
}
template <typename T>
bool observation(const T& value) {
  // shape limits all non-time facts to 2^32 and times to 10^12. Geometry
  // operands are further bounded to 2^20 before multiplying. Max intermediates:
  // geometry 2^40; rows*iterations/length 2^52; 64*step time < 2^46;
  // 11 spans + 3 overheads <= 14*10^12; 11 bins <= 11*2^32.
  if (!shape(value) || value.profile_id.size() != 32 ||
      !std::ranges::all_of(value.profile_id,
                           [](char c) {
                             return (c >= '0' && c <= '9') ||
                                    (c >= 'a' && c <= 'f');
                           }) ||
      value.created_at > 4'102'444'800ULL)
    return false;
  const auto& l = value.lifecycle;
  const auto& g = value.geometry;
  const auto& r = value.rows;
  const auto& t = value.timing;
  if (l.warmup_steps < 1 || l.warmup_steps > 16 || l.window_steps < 1 ||
      l.window_steps > 64 || l.cycle_steps == 0 ||
      l.warmup_steps % l.cycle_steps != 0 ||
      l.window_steps % l.cycle_steps != 0 ||
      !value.observed.fused_lm_head_installed ||
      value.observed.rescore_fusion_blockers.multi_process)
    return false;
  for (auto n :
       {g.num_generations, g.per_device_train_batch_size,
        g.gradient_accumulation_steps, g.steps_per_generation, g.num_iterations,
        g.generation_batch_size, g.max_completion_length})
    if (n < 1 || n > 1'048'576) return false;
  const auto generation_cycle = g.steps_per_generation * g.num_iterations;
  if (l.cycle_steps !=
          generation_cycle /
              std::gcd(generation_cycle, g.gradient_accumulation_steps) ||
      g.generation_batch_size !=
          g.per_device_train_batch_size * g.steps_per_generation ||
      g.generation_batch_size % g.num_generations != 0 ||
      r.generations !=
          l.window_steps * g.gradient_accumulation_steps / generation_cycle ||
      r.update_microbatches != l.window_steps * g.gradient_accumulation_steps ||
      r.generation_rows != r.generations * g.generation_batch_size ||
      r.row_consumptions != r.generation_rows * g.num_iterations ||
      r.zero_row_consumptions != r.finite_exact_zero_rows * g.num_iterations ||
      r.finite_exact_zero_rows + r.nonfinite_rows > r.generation_rows ||
      r.zero_row_consumptions > r.row_consumptions ||
      r.all_zero_microbatches > r.update_microbatches ||
      r.zero_row_completion_tokens > r.completion_tokens ||
      r.completion_tokens > r.generation_rows * g.max_completion_length ||
      !fits_maximum(value.lengths.completion, g.max_completion_length) ||
      histogram_sum(value.lengths.completion) != r.generation_rows ||
      histogram_sum(value.lengths.prompt) != r.generation_rows)
    return false;
  std::uint64_t phase_total = 0;
  for (const auto* s : spans(t.phases)) {
    if (s->coverage == Coverage::ObservedHostSpan
            ? s->count == 0
            : s->total_us != 0 || s->count != 0)
      return false;
    phase_total += s->total_us;
  }
  if (t.phases.generation.coverage != Coverage::ObservedHostSpan ||
      t.phases.update_forward.coverage != Coverage::ObservedHostSpan ||
      t.phases.update_backward.coverage != Coverage::ObservedHostSpan ||
      (t.phases.weight_sync.coverage == Coverage::NotApplicable) ==
          value.method.use_vllm ||
      t.window_wall_us !=
          phase_total + t.unattributed_us + t.observer_us + t.window_sync_us ||
      t.rounding_residual_ns >= 16000 || t.rounding_residual_ns % 1000 != 0 ||
      t.step_wall_us.min > t.step_wall_us.median ||
      t.step_wall_us.median > t.step_wall_us.max ||
      t.step_wall_us.max > t.window_wall_us ||
      l.window_steps * t.step_wall_us.min > t.window_wall_us)
    return false;
  const auto& d = value.device;
  const auto& m = value.memory;
  if (d.kind == DeviceKind::Cpu) {
    if (d.visible_devices != 0 || d.cuda_model != CudaModel::NotApplicable ||
        m.source != MemorySource::NotApplicable || m.peak_allocated_mib ||
        m.peak_reserved_mib || t.explicit_sync_count != 0 ||
        t.window_sync_us != 0)
      return false;
  } else {
    if (d.visible_devices < 1 || d.visible_devices > 64 ||
        d.cuda_model == CudaModel::NotApplicable ||
        m.source != MemorySource::TorchCachingAllocatorThisProcess ||
        !m.peak_allocated_mib || !m.peak_reserved_mib ||
        t.explicit_sync_count < 2 ||
        (t.mode == TimingMode::HostAsync && t.explicit_sync_count != 2))
      return false;
  }
  const auto& method = value.method;
  if (m.peak_allocated_mib > m.peak_reserved_mib ||
      value.model.params_log2 > 63 ||
      value.model.trainable_params_log2 > value.model.params_log2 ||
      (method.lora_rank_log2 && *method.lora_rank_log2 > 20) ||
      method.use_vllm != (method.vllm_mode == VllmMode::Colocate) ||
      method.use_vllm != (value.stack.vllm == VllmVersion::V0230) ||
      (method.peft == Peft::None && method.lora_rank_log2) ||
      (method.weight_sync &&
       (value.stack.runtime != Runtime::V080 || !method.use_vllm ||
        method.peft != Peft::Lora || method.precision != Precision::Bf16 ||
        method.lora_rank_log2 != 4)))
    return false;
  return true;
}
}  // namespace
std::string_view label(Schema value) noexcept {
  switch (value) {
    case Schema::AkavionProfileSummaryV1:
      return "akavion.profile-summary.v1";
  }
  return {};
}

std::string_view label(ProductiveSchema value) noexcept {
  switch (value) {
    case ProductiveSchema::V2:
      return "akavion.profile-summary.v2";
  }
  return {};
}

std::string_view label(Source value) noexcept {
  switch (value) {
    case Source::RuntimeObservation:
      return "runtime_observation";
  }
  return {};
}

std::string_view label(Evidence value) noexcept {
  switch (value) {
    case Evidence::BaselinePrefixObserved:
      return "baseline_prefix_observed";
  }
  return {};
}

std::string_view label(Attestation value) noexcept {
  switch (value) {
    case Attestation::SelfReported:
      return "self_reported";
  }
  return {};
}

std::string_view label(Framework value) noexcept {
  switch (value) {
    case Framework::TrlGrpo:
      return "trl_grpo";
  }
  return {};
}

std::string_view label(Python value) noexcept {
  switch (value) {
    case Python::V312:
      return "3.12";
  }
  return {};
}

std::string_view label(Trl value) noexcept {
  switch (value) {
    case Trl::Def29c3:
      return "def29c3";
  }
  return {};
}

std::string_view label(Torch value) noexcept {
  switch (value) {
    case Torch::V2110:
      return "2.11.0";
  }
  return {};
}

std::string_view label(Transformers value) noexcept {
  switch (value) {
    case Transformers::V4562:
      return "4.56.2";
  }
  return {};
}

std::string_view label(PeftVersion value) noexcept {
  switch (value) {
    case PeftVersion::V0171:
      return "0.17.1";
  }
  return {};
}

std::string_view label(Accelerate value) noexcept {
  switch (value) {
    case Accelerate::V1110:
      return "1.11.0";
  }
  return {};
}

std::string_view label(VllmVersion value) noexcept {
  switch (value) {
    case VllmVersion::V0230:
      return "0.23.0";
    case VllmVersion::Absent:
      return "absent";
  }
  return {};
}

std::string_view label(Runtime value) noexcept {
  switch (value) {
    case Runtime::V030:
      return "0.3.0";
    case Runtime::V040:
      return "0.4.0";
    case Runtime::V050:
      return "0.5.0";
    case Runtime::V060:
      return "0.6.0";
    case Runtime::V070:
      return "0.7.0";
    case Runtime::V080:
      return "0.8.0";
  }
  return {};
}

std::string_view label(DeviceKind value) noexcept {
  switch (value) {
    case DeviceKind::Cpu:
      return "cpu";
    case DeviceKind::Cuda:
      return "cuda";
  }
  return {};
}

std::string_view label(CudaModel value) noexcept {
  switch (value) {
    case CudaModel::A100Sxm440gb:
      return "a100_sxm4_40gb";
    case CudaModel::A100Sxm480gb:
      return "a100_sxm4_80gb";
    case CudaModel::H100Sxm580gb:
      return "h100_sxm5_80gb";
    case CudaModel::L4:
      return "l4";
    case CudaModel::Other:
      return "other";
    case CudaModel::NotApplicable:
      return "not_applicable";
  }
  return {};
}

std::string_view label(PhysicalIdentity value) noexcept {
  switch (value) {
    case PhysicalIdentity::NotObserved:
      return "not_observed";
  }
  return {};
}

std::string_view label(LifecycleMode value) noexcept {
  switch (value) {
    case LifecycleMode::DisposableCalibration:
      return "disposable_calibration";
  }
  return {};
}

std::string_view label(Start value) noexcept {
  switch (value) {
    case Start::FactoryInputsFreshTrainerState:
      return "factory_inputs_fresh_trainer_state";
  }
  return {};
}

std::string_view label(StoppedAt value) noexcept {
  switch (value) {
    case StoppedAt::CycleBoundary:
      return "cycle_boundary";
  }
  return {};
}

std::string_view label(Exit value) noexcept {
  switch (value) {
    case Exit::Complete:
      return "complete";
  }
  return {};
}

std::string_view label(CleanupScope value) noexcept {
  switch (value) {
    case CleanupScope::ProcessGroupOnly:
      return "process_group_only";
  }
  return {};
}

std::string_view label(SignalResult value) noexcept {
  switch (value) {
    case SignalResult::NotAttempted:
      return "not_attempted";
    case SignalResult::Signalled:
      return "signalled";
    case SignalResult::NoSuchGroup:
      return "no_such_group";
  }
  return {};
}

std::string_view label(ForwardedSignal value) noexcept {
  switch (value) {
    case ForwardedSignal::None:
      return "none";
    case ForwardedSignal::Int:
      return "int";
    case ForwardedSignal::Term:
      return "term";
    case ForwardedSignal::Quit:
      return "quit";
  }
  return {};
}

std::string_view label(LossType value) noexcept {
  switch (value) {
    case LossType::Grpo:
      return "grpo";
    case LossType::Bnpo:
      return "bnpo";
    case LossType::DrGrpo:
      return "dr_grpo";
    case LossType::Dapo:
      return "dapo";
    case LossType::Luspo:
      return "luspo";
    case LossType::Cispo:
      return "cispo";
    case LossType::Sapo:
      return "sapo";
    case LossType::Vespo:
      return "vespo";
  }
  return {};
}

std::string_view label(VllmMode value) noexcept {
  switch (value) {
    case VllmMode::None:
      return "none";
    case VllmMode::Colocate:
      return "colocate";
  }
  return {};
}

std::string_view label(IsMode value) noexcept {
  switch (value) {
    case IsMode::SequenceMask:
      return "sequence_mask";
    case IsMode::SequenceTruncate:
      return "sequence_truncate";
    case IsMode::TokenMask:
      return "token_mask";
    case IsMode::TokenTruncate:
      return "token_truncate";
    case IsMode::NotApplicable:
      return "not_applicable";
  }
  return {};
}

std::string_view label(IsLevel value) noexcept {
  switch (value) {
    case IsLevel::Token:
      return "token";
    case IsLevel::Sequence:
      return "sequence";
  }
  return {};
}

std::string_view label(Precision value) noexcept {
  switch (value) {
    case Precision::Fp32:
      return "fp32";
    case Precision::Bf16:
      return "bf16";
    case Precision::Fp16:
      return "fp16";
  }
  return {};
}

std::string_view label(Peft value) noexcept {
  switch (value) {
    case Peft::None:
      return "none";
    case Peft::Lora:
      return "lora";
    case Peft::Preloaded:
      return "preloaded";
  }
  return {};
}

std::string_view label(EngineWeightSync value) noexcept {
  switch (value) {
    case EngineWeightSync::PeftOutOfPlace:
      return "peft_out_of_place";
  }
  return {};
}

std::string_view label(LossKernel value) noexcept {
  switch (value) {
    case LossKernel::TrlDefault:
      return "trl_default";
    case LossKernel::Liger:
      return "liger";
    case LossKernel::Other:
      return "other";
  }
  return {};
}

std::string_view label(Architecture value) noexcept {
  switch (value) {
    case Architecture::Dense:
      return "dense";
    case Architecture::Moe:
      return "moe";
  }
  return {};
}

std::string_view label(Family value) noexcept {
  switch (value) {
    case Family::Qwen2:
      return "qwen2";
    case Family::Qwen3:
      return "qwen3";
    case Family::Llama:
      return "llama";
    case Family::Mistral:
      return "mistral";
    case Family::Gemma:
      return "gemma";
    case Family::Other:
      return "other";
  }
  return {};
}

std::string_view label(ModelClass value) noexcept {
  switch (value) {
    case ModelClass::TransformersBuiltin:
      return "transformers_builtin";
    case ModelClass::Custom:
      return "custom";
  }
  return {};
}

std::string_view label(TimingMode value) noexcept {
  switch (value) {
    case TimingMode::HostAsync:
      return "host_async";
    case TimingMode::HostSynchronizedDiagnostic:
      return "host_synchronized_diagnostic";
  }
  return {};
}

std::string_view label(Clock value) noexcept {
  switch (value) {
    case Clock::HostMonotonic:
      return "host_monotonic";
  }
  return {};
}

std::string_view label(GpuTime value) noexcept {
  switch (value) {
    case GpuTime::NotMeasured:
      return "not_measured";
  }
  return {};
}

std::string_view label(Coverage value) noexcept {
  switch (value) {
    case Coverage::ObservedHostSpan:
      return "observed_host_span";
    case Coverage::InstrumentedNotInvoked:
      return "instrumented_not_invoked";
    case Coverage::NotApplicable:
      return "not_applicable";
    case Coverage::NotInstrumented:
      return "not_instrumented";
  }
  return {};
}

std::string_view label(ScoringSplit value) noexcept {
  switch (value) {
    case ScoringSplit::Unknown:
      return "unknown";
  }
  return {};
}

std::string_view label(OverheadControl value) noexcept {
  switch (value) {
    case OverheadControl::NotMeasured:
      return "not_measured";
  }
  return {};
}

std::string_view label(StatsMaterialization value) noexcept {
  switch (value) {
    case StatsMaterialization::WindowEnd:
      return "window_end";
  }
  return {};
}

std::string_view label(MemorySource value) noexcept {
  switch (value) {
    case MemorySource::TorchCachingAllocatorThisProcess:
      return "torch_caching_allocator_this_process";
    case MemorySource::NotApplicable:
      return "not_applicable";
  }
  return {};
}

std::string_view label(DeviceWide value) noexcept {
  switch (value) {
    case DeviceWide::NotSampled:
      return "not_sampled";
  }
  return {};
}

std::string_view label(ProductiveMode value) noexcept {
  switch (value) {
    case ProductiveMode::ProductiveObservation:
      return "productive_observation";
    case ProductiveMode::EntrypointDisposable:
      return "entrypoint_disposable";
  }
  return {};
}

std::string_view label(ProductiveStart value) noexcept {
  switch (value) {
    case ProductiveStart::EntrypointFreshTrainerState:
      return "entrypoint_fresh_trainer_state";
  }
  return {};
}

std::expected<ProfileSummary, Error> decode_value_v1(std::string_view bytes) {
  return decode<ProfileSummary>(bytes, false);
}
std::expected<ProfileSummaryV2, Error> decode_value_v2(std::string_view bytes) {
  return decode<ProfileSummaryV2>(bytes, false);
}
std::expected<ProfileSummary, Error> ProfileSummary::parse(
    std::string_view bytes) {
  auto value = decode<ProfileSummary>(bytes, true);
  if (!value || !value->validate()) return invalid;
  return value;
}
std::expected<ProfileSummaryV2, Error> ProfileSummaryV2::parse(
    std::string_view bytes) {
  auto value = decode<ProfileSummaryV2>(bytes, true);
  if (!value || !value->validate()) return invalid;
  return value;
}
std::expected<void, Error> ProfileSummary::validate() const {
  if (!observation(*this)) return invalid;
  const auto& l = lifecycle;
  if (stack.runtime == Runtime::V080 ||
      l.discarded_steps != l.warmup_steps + l.window_steps ||
      l.discarded_steps >= l.horizon_steps || l.model_saved || l.resumable ||
      (l.cleanup.kill_attempted ==
       (l.cleanup.kill_result == SignalResult::NotAttempted)) ||
      (l.cleanup.term_attempted ==
       (l.cleanup.term_result == SignalResult::NotAttempted)) ||
      ((l.cleanup.forwarded_signal == ForwardedSignal::None) !=
       (l.cleanup.forwarded_result == SignalResult::NotAttempted)))
    return invalid;
  return {};
}
std::expected<void, Error> ProfileSummaryV2::validate() const {
  if (!observation(*this)) return invalid;
  const auto& l = lifecycle;
  if ((stack.runtime != Runtime::V070 && stack.runtime != Runtime::V080) ||
      created_at == 0 || l.observed_steps != l.warmup_steps + l.window_steps ||
      l.observed_steps > l.horizon_steps ||
      (l.mode == ProductiveMode::EntrypointDisposable &&
       l.observed_steps == l.horizon_steps) ||
      l.observation_wall_us < timing.window_wall_us ||
      l.observation_wall_us == 0 || timing.setup.unattributed_launch_us != 0)
    return invalid;
  return {};
}
std::expected<std::string, Error> serialize_value(const ProfileSummary& value) {
  return serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const ProfileSummaryV2& value) {
  return serialize(value);
}
std::string_view PublicSummary::schema() const noexcept {
  return std::holds_alternative<ProfileSummary>(value_)
             ? "akavion.profile-summary.v1"
             : "akavion.profile-summary.v2";
}
Framework PublicSummary::framework() const {
  return std::visit([](const auto& v) { return v.framework; }, value_);
}
Runtime PublicSummary::runtime() const {
  return std::visit([](const auto& v) { return v.stack.runtime; }, value_);
}
std::uint64_t PublicSummary::created_at() const {
  return std::visit([](const auto& v) { return v.created_at; }, value_);
}
std::expected<std::string, Error> PublicSummary::value_bytes() const {
  return std::visit([](const auto& v) { return serialize_value(v); }, value_);
}
std::expected<ProfileArtifact, Error> ProfileArtifact::parse(
    std::string_view bytes) {
  if (auto v1 = ProfileSummary::parse(bytes))
    return ProfileArtifact(std::string(bytes), PublicSummary(std::move(*v1)));
  auto v2 = ProfileSummaryV2::parse(bytes);
  if (!v2) return invalid;
  return ProfileArtifact(std::string(bytes), PublicSummary(std::move(*v2)));
}
}  // namespace akavion::protocol::profile
