#include "admission.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <limits>
#include <map>
#include <tuple>
#include <type_traits>
#include <utility>

namespace akavion::verl {
namespace {
struct Config {
  bool use_v1{};
  std::string trainer_mode;
  std::string adv_estimator;
  std::uint64_t ppo_epochs{};
  std::uint64_t train_batch_size{};
  std::uint64_t ppo_mini_batch_size{};
  std::uint64_t rollout_n{};
  bool use_critic{};
  bool use_kl_in_reward{};
  bool use_kl_loss{};
  std::string loss_agg_mode;
  double loss_scale_factor{};  // Zero represents the upstream unset value.
  bool rollout_correction_none{};
  std::string loss_mode;
  bool distillation_enabled{};
  bool calculate_sum_pi_squared{};
  bool router_replay{};
  bool stochastic_forward{};
  bool model_dense{};
  bool custom_model{};
  bool custom_sampler{};
  std::uint64_t parameter_sync_step{};
  std::string actor_strategy;
  bool use_dynamic_bsz{};
  bool use_remove_padding{};
  bool use_fused_kernels{};
  bool use_torch_compile{};
  double entropy_coeff{};
  bool calculate_entropy{};
};
struct Capabilities {
  bool trainer_hook{};
  bool worker_loss_hook{};
  bool model_facts_verified{};
  bool batch_custody_supported{};
};
struct Facts {
  std::string schema;
  std::string framework;
  std::string source_commit;
  bool source_verified{};
  std::map<std::string, std::string> source_blobs;
  std::string python_version;
  std::string torch_version;
  std::string verl_version;
  std::string mode;
  std::string requested_strategy;
  std::string on_unavailable;
  Config config;
  Capabilities capabilities;
};
template <typename T, typename M>
struct Field {
  std::string_view key;
  M T::* member;
};
template <typename T>
struct Record;
template <>
struct Record<Config> {
  using T = Config;
  static constexpr auto fields = std::tuple{
      Field{"use_v1", &T::use_v1},
      Field{"trainer_mode", &T::trainer_mode},
      Field{"adv_estimator", &T::adv_estimator},
      Field{"ppo_epochs", &T::ppo_epochs},
      Field{"train_batch_size", &T::train_batch_size},
      Field{"ppo_mini_batch_size", &T::ppo_mini_batch_size},
      Field{"rollout_n", &T::rollout_n},
      Field{"use_critic", &T::use_critic},
      Field{"use_kl_in_reward", &T::use_kl_in_reward},
      Field{"use_kl_loss", &T::use_kl_loss},
      Field{"loss_agg_mode", &T::loss_agg_mode},
      Field{"loss_scale_factor", &T::loss_scale_factor},
      Field{"rollout_correction_none", &T::rollout_correction_none},
      Field{"loss_mode", &T::loss_mode},
      Field{"distillation_enabled", &T::distillation_enabled},
      Field{"calculate_sum_pi_squared", &T::calculate_sum_pi_squared},
      Field{"router_replay", &T::router_replay},
      Field{"stochastic_forward", &T::stochastic_forward},
      Field{"model_dense", &T::model_dense},
      Field{"custom_model", &T::custom_model},
      Field{"custom_sampler", &T::custom_sampler},
      Field{"parameter_sync_step", &T::parameter_sync_step},
      Field{"actor_strategy", &T::actor_strategy},
      Field{"use_dynamic_bsz", &T::use_dynamic_bsz},
      Field{"use_remove_padding", &T::use_remove_padding},
      Field{"use_fused_kernels", &T::use_fused_kernels},
      Field{"use_torch_compile", &T::use_torch_compile},
      Field{"entropy_coeff", &T::entropy_coeff},
      Field{"calculate_entropy", &T::calculate_entropy}};
};
template <>
struct Record<Capabilities> {
  using T = Capabilities;
  static constexpr auto fields =
      std::tuple{Field{"trainer_hook", &T::trainer_hook},
                 Field{"worker_loss_hook", &T::worker_loss_hook},
                 Field{"model_facts_verified", &T::model_facts_verified},
                 Field{"batch_custody_supported", &T::batch_custody_supported}};
};
template <>
struct Record<Facts> {
  using T = Facts;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"framework", &T::framework},
                 Field{"source_commit", &T::source_commit},
                 Field{"source_verified", &T::source_verified},
                 Field{"source_blobs", &T::source_blobs},
                 Field{"python_version", &T::python_version},
                 Field{"torch_version", &T::torch_version},
                 Field{"verl_version", &T::verl_version},
                 Field{"mode", &T::mode},
                 Field{"requested_strategy", &T::requested_strategy},
                 Field{"on_unavailable", &T::on_unavailable},
                 Field{"config", &T::config},
                 Field{"capabilities", &T::capabilities}};
};
struct Options : glz::opts {
  bool validate_skipped = true;
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
  bool concatenate = true;
};
constexpr auto kOptions = [] {
  Options options{};
  options.null_terminated = false;
  options.comments = false;
  options.partial_read = false;
  return options;
}();
std::string_view trim(std::string_view text) {
  const auto first = text.find_first_not_of(" \n\r\t");
  if (first == std::string_view::npos) return {};
  return text.substr(first, text.find_last_not_of(" \n\r\t") - first + 1);
}
template <typename T>
bool read_value(T& value, std::string_view bytes) {
  bytes = trim(bytes);
  if constexpr (requires { Record<T>::fields; }) {
    constexpr auto fields = Record<T>::fields;
    constexpr auto count = std::tuple_size_v<decltype(fields)>;
    if (bytes.empty() || bytes.front() != '{') return false;
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> entries;
    if (glz::read<kOptions>(entries, bytes)) return false;
    std::array<bool, count> seen{};
    for (const auto& [key, raw] : entries) {
      bool found = false;
      bool valid = true;
      std::size_t index = 0;
      std::apply(
          [&](const auto&... field) {
            (
                [&] {
                  if (key == field.key) {
                    found = true;
                    if (seen[index]) {
                      valid = false;
                    } else {
                      seen[index] = true;
                      valid = read_value(value.*(field.member), raw.str);
                    }
                  }
                  ++index;
                }(),
                ...);
          },
          fields);
      if (!found || !valid) return false;
    }
    return std::ranges::all_of(seen, [](bool found) { return found; });
  } else if constexpr (std::is_same_v<T, std::map<std::string, std::string>>) {
    if (bytes.empty() || bytes.front() != '{') return false;
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, kSourcePinCount>
        entries;
    if (glz::read<kOptions>(entries, bytes)) return false;
    for (const auto& [key, raw] : entries) {
      std::string hash;
      if (!read_value(hash, raw.str) || !value.emplace(key, hash).second)
        return false;
    }
    return true;
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    if (bytes.empty() || !std::ranges::all_of(bytes, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto parsed =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return parsed.ec == std::errc{} &&
           parsed.ptr == bytes.data() + bytes.size();
  } else if constexpr (std::is_same_v<T, bool>) {
    if (bytes == "true") {
      value = true;
      return true;
    }
    if (bytes == "false") {
      value = false;
      return true;
    }
    return false;
  } else if constexpr (std::is_same_v<T, double>) {
    return !bytes.empty() &&
           (bytes.front() == '-' ||
            (bytes.front() >= '0' && bytes.front() <= '9')) &&
           !glz::read<kOptions>(value, bytes) && std::isfinite(value);
  } else {
    return !glz::read<kOptions>(value, bytes);
  }
}
bool python_312(std::string_view version) {
  if (version == "3.12") return true;
  if (!version.starts_with("3.12.")) return false;
  const auto patch = version.substr(5);
  return !patch.empty() && patch.size() <= 3 &&
         std::ranges::all_of(patch,
                             [](char c) { return c >= '0' && c <= '9'; });
}
}  // namespace

const std::array<SourcePin, kSourcePinCount>& source_pins() noexcept {
  static constexpr std::array<SourcePin, kSourcePinCount> pins{{
      {"verl/trainer/main_ppo.py", "c9b98d1fdd274c53af0af11f2e078c97df4794a5"},
      {"verl/trainer/ppo/v1/trainer_base.py",
       "f14720fae2976022131356c1b3a723bd06c63ddc"},
      {"verl/trainer/ppo/v1/trainer_sync.py",
       "98262e8b1313b60b3f29e310654c2cc9b5fa629c"},
      {"verl/workers/engine_workers.py",
       "b55d4ce637e4654f01e5956a0934e90116d909f9"},
      {"verl/workers/engine/base.py",
       "161faed067c05c35901b520de5fa1e2823dc44f3"},
      {"verl/workers/utils/losses.py",
       "ebaa4e4d8b759db980f62bf96f83be305f54847e"},
      {"verl/workers/utils/padding.py",
       "f45d74aff493a771e1fe0082bfcc0c37d9f5bdb4"},
      {"verl/workers/config/actor.py",
       "5ca39ca5f18b65357b27f04573b53bfdf3f5f494"},
      {"verl/workers/engine/fsdp/transformer_impl.py",
       "c5cbc35dbeeee6127c75374d70e24daaa1efd86f"},
      {"verl/workers/engine/utils.py",
       "a5df4cd1f31b12c5c3bf9c112aac410599710c7e"},
      {"verl/trainer/ppo/core_algos.py",
       "9d08b8461a0f95d25f348c566358360bbfb72ece"},
      {"verl/trainer/config/ppo_trainer.yaml",
       "971846f262faa8c5375f5826846a08e59c945d38"},
      {"verl/trainer/config/actor/actor.yaml",
       "3f3e0dbeb522ccee613935d5d0e7a2f63a6579f1"},
      {"verl/trainer/config/actor/dp_actor.yaml",
       "9c4d0e5aad319934aed060ca2e9091cb9d6f124a"},
      {"verl/trainer/config/model/hf_model.yaml",
       "6e8a2535146e3e7107237bc147b3e4a5a349d46e"},
      {"verl/trainer/config/engine/fsdp.yaml",
       "a14ec2af57347c5f9430b07a3a4424a4213448c5"},
      {"docker/Dockerfile.stable.vllm",
       "9eae4a549badc916b6d0a79166d9c74bf2940535"},
      {"setup.py", "aef9551c8eaca1c1e3ff5fd91f238e09e7c2b3c2"},
      {"verl/trainer/distillation/__init__.py",
       "db21dd8dfe56b7e57bc7023548e0d117ba563b92"},
      {"verl/__init__.py", "d118583b2d5cbc461f82729ed4b3fe61613cbf96"},
      {"verl/base_config.py", "f425dd1464b0f13c83a0944249cd84d55903f120"},
      {"verl/utils/config.py", "213d2763a9e169dd1dd5249f438d5b94c97d4e38"},
      {"verl/workers/config/model.py",
       "545ec4682189d3811311cd0ac8fcae3e153bef3b"},
      {"verl/utils/transferqueue_utils.py",
       "0829827aedc10d493ccbcc9ee28dc061f2e66396"},
      {"verl/single_controller/base/decorator.py",
       "f7912b08fdae2b9c0ef8f097ecce6aa386d6892b"},
      {"verl/utils/tensordict_utils.py",
       "91d82b15ffd7990c5e50107f3882d83f1558c604"},
      {"verl/trainer/config/algorithm.py",
       "a13468502624dc8a5dd72d3cbf782205704d0543"},
      {"verl/trainer/ppo/utils.py", "e0ed14111f80f85b9ecfdbb8581caef9f6d14e13"},
      {"verl/trainer/distillation/losses.py",
       "b939c585c34a1bc9a3dcfd7b9f3997cb450c488d"},
      {"verl/trainer/ppo/v1/utils.py",
       "e9dec3134a3c70b945e6abd03cd5b6e5924fce2e"},
      {"verl/trainer/ppo/v1/replay_buffer.py",
       "08e05ec488225b8b60a339e732f0b1d7edad88d8"},
      {"verl/protocol.py", "e18f5849f494642da9b72323d7e68860def4f149"},
      {"verl/utils/profiler/profile.py",
       "a76e5be1900050ae5fe4e98d3b22da666a002520"},
  }};
  return pins;
}
const std::array<SourcePin, kMegatronSourcePinCount>&
megatron_source_pins() noexcept {
  static constexpr std::array<SourcePin, kMegatronSourcePinCount> pins{{
      {"verl/workers/engine/megatron/transformer_impl.py",
       "01499e86237fb20725f5a3e583821a35e836e5b5"},
      {"verl/workers/engine/megatron/utils.py",
       "7ff00a1b6bd16a0bb8a4094b5d0bb8d18c16022d"},
      {"verl/trainer/config/engine/megatron.yaml",
       "01c5dc51fd72bcc44847160544f2c0cffa7d5b15"},
      {"verl/utils/megatron_utils.py",
       "2d51906e5948205ab0878907816dc5baf3304927"},
      {"verl/utils/megatron/tensor_parallel.py",
       "382a5ccae2e0110baa998824efeee5d025a09de9"},
      {"verl/utils/megatron/pipeline_parallel.py",
       "50ba697362550eb410ccb1d5f55789232bc85531"},
      {"verl/utils/megatron/optimizer.py",
       "faa9043ac2b7609fc811a526d767f42f730e8437"},
  }};
  return pins;
}
void Decision::add(Reason reason) noexcept {
  if (reason_count < reasons.size()) reasons[reason_count++] = reason;
}
std::string_view label(Reason reason) noexcept {
  switch (reason) {
    case Reason::InvalidFacts:
      return "invalid_facts";
    case Reason::NativeFailure:
      return "native_failure";
    case Reason::FrameworkIdentity:
      return "framework_identity";
    case Reason::SourceIdentity:
      return "source_identity";
    case Reason::StackIdentity:
      return "stack_identity";
    case Reason::Strategy:
      return "strategy";
    case Reason::Trainer:
      return "trainer";
    case Reason::Epochs:
      return "ppo_epochs";
    case Reason::MiniBatch:
      return "one_full_rollout_minibatch";
    case Reason::Critic:
      return "critic";
    case Reason::Advantage:
      return "adv_estimator";
    case Reason::KlReward:
      return "kl_in_reward";
    case Reason::RolloutCorrection:
      return "rollout_correction";
    case Reason::Loss:
      return "policy_loss";
    case Reason::Distillation:
      return "distillation";
    case Reason::SumPiSquared:
      return "sum_pi_squared";
    case Reason::RouterReplay:
      return "router_replay";
    case Reason::Model:
      return "dense_model_required";
    case Reason::StochasticForward:
      return "stochastic_forward";
    case Reason::CustomCode:
      return "custom_code";
    case Reason::ParameterSync:
      return "parameter_sync";
    case Reason::ExecutionPath:
      return "execution_path";
    case Reason::Entropy:
      return "entropy";
    case Reason::Capabilities:
      return "capability_custody";
    case Reason::PackingLoss:
      return "packing_loss_denominator";
    case Reason::KlLoss:
      return "packing_kl_loss";
  }
  return "native_failure";
}
Decision admit(std::string_view bytes) noexcept {
  Decision decision;
  try {
    Facts facts;
    glz::skip whole_document{};
    if (bytes.empty() || bytes.size() > kMaxFactsBytes ||
        glz::read<kOptions>(whole_document, bytes) ||
        !read_value(facts, bytes) || facts.schema != "akavion.verl-facts.v1" ||
        (facts.mode != "baseline" && facts.mode != "observe" &&
         facts.mode != "optimize") ||
        (facts.on_unavailable != "refuse" &&
         facts.on_unavailable != "baseline")) {
      decision.add(Reason::InvalidFacts);
      return decision;
    }
    if (facts.requested_strategy != "baseline" &&
        facts.requested_strategy != "old_logprob_reuse" &&
        facts.requested_strategy != "composed_exact" &&
        facts.requested_strategy != "configured_schedule")
      decision.add(Reason::Strategy);
    if (facts.framework != "verl_ppo" || facts.verl_version != "0.9.1")
      decision.add(Reason::FrameworkIdentity);
    bool sources = facts.source_verified && facts.source_commit == kCommit &&
                   facts.source_blobs.size() == source_pins().size();
    for (const auto& pin : source_pins()) {
      const auto found = facts.source_blobs.find(std::string(pin.path));
      sources = sources && found != facts.source_blobs.end() &&
                found->second == pin.git_blob_sha1;
    }
    if (!sources) decision.add(Reason::SourceIdentity);
    const bool valid_torch = facts.torch_version == "2.11.0" ||
                             (facts.config.actor_strategy == "megatron" &&
                              facts.torch_version == "2.14.0");
    if (!python_312(facts.python_version) || !valid_torch)
      decision.add(Reason::StackIdentity);
    // Baseline makes no reuse/configuration capability claim and changes no
    // settings.
    if (facts.mode == "baseline" || facts.requested_strategy == "baseline") {
      decision.status =
          decision.reason_count == 0 || facts.on_unavailable == "baseline"
              ? Status::Baseline
              : Status::Refused;
      return decision;
    }
    const auto& config = facts.config;
    if (!config.use_v1 || config.trainer_mode != "sync")
      decision.add(Reason::Trainer);
    if (config.ppo_epochs != 1) decision.add(Reason::Epochs);
    // Bound sizes before multiplication in the adapter; zero is never a batch.
    if (config.train_batch_size == 0 ||
        config.train_batch_size > 2147483647ULL ||
        config.ppo_mini_batch_size != config.train_batch_size ||
        config.rollout_n == 0 || config.rollout_n > 65536)
      decision.add(Reason::MiniBatch);
    if (config.use_critic) decision.add(Reason::Critic);
    if (config.adv_estimator != "grpo") decision.add(Reason::Advantage);
    if (config.use_kl_in_reward) decision.add(Reason::KlReward);
    if (facts.requested_strategy == "composed_exact") {
      if (config.use_kl_loss) decision.add(Reason::KlLoss);
      const auto mode = std::string_view(config.loss_agg_mode);
      if ((mode != "token-mean" && mode != "token-sum" &&
           mode != "seq-mean-token-sum" && mode != "seq-mean-token-mean" &&
           mode != "seq-mean-token-sum-norm") ||
          (mode == "seq-mean-token-sum-norm" && config.loss_scale_factor <= 0))
        decision.add(Reason::PackingLoss);
    }
    if (!config.rollout_correction_none)
      decision.add(Reason::RolloutCorrection);
    if (config.loss_mode != "vanilla") decision.add(Reason::Loss);
    if (config.distillation_enabled) decision.add(Reason::Distillation);
    if (config.calculate_sum_pi_squared) decision.add(Reason::SumPiSquared);
    if (config.router_replay) decision.add(Reason::RouterReplay);
    if (!config.model_dense) decision.add(Reason::Model);
    if (config.stochastic_forward) decision.add(Reason::StochasticForward);
    if (config.custom_model || config.custom_sampler)
      decision.add(Reason::CustomCode);
    if (config.parameter_sync_step != 1) decision.add(Reason::ParameterSync);
    // Supported execution engines: FSDP and Megatron without alternative
    // forward/compile/remove-padding rewrites.
    if ((config.actor_strategy != "fsdp" &&
         config.actor_strategy != "megatron") ||
        config.use_dynamic_bsz || config.use_remove_padding ||
        config.use_fused_kernels || config.use_torch_compile)
      decision.add(Reason::ExecutionPath);
    if (config.entropy_coeff != 0 || config.calculate_entropy)
      decision.add(Reason::Entropy);
    const auto& capabilities = facts.capabilities;
    if (!capabilities.trainer_hook || !capabilities.worker_loss_hook ||
        !capabilities.model_facts_verified ||
        !capabilities.batch_custody_supported)
      decision.add(Reason::Capabilities);
    if (decision.reason_count != 0) {
      if (facts.on_unavailable == "baseline")
        decision.status = Status::Baseline;
    } else {
      decision.status = facts.mode == "observe" ? Status::Observe
                        : (facts.requested_strategy == "composed_exact" ||
                           facts.requested_strategy == "configured_schedule")
                            ? Status::Composed
                            : Status::Reuse;
    }
    return decision;
  } catch (...) {
    Decision failure;
    failure.add(Reason::NativeFailure);
    return failure;
  }
}
std::string decision_json(const Decision& decision) {
  const bool valid =
      decision.reason_count <= decision.reasons.size() &&
      (decision.status == Status::Refused ||
       decision.status == Status::Baseline ||
       decision.status == Status::Observe || decision.status == Status::Reuse ||
       decision.status == Status::Composed);
  if (!valid)
    return "{\"schema\":\"akavion.verl-admission.v1\",\"admitted\":false,"
           "\"strategy\":\"baseline\",\"status\":\"refused\",\"reasons\":["
           "\"native_failure\"]}";
  const bool reuse = decision.status == Status::Reuse;
  std::string out = "{\"schema\":\"akavion.verl-admission.v1\",\"admitted\":";
  out += decision.status == Status::Refused ? "false" : "true";
  out += ",\"strategy\":\"";
  out += decision.status == Status::Composed ? "composed_exact"
         : reuse                             ? "old_logprob_reuse"
                                             : "baseline";
  out += "\",\"status\":\"";
  switch (decision.status) {
    case Status::Refused:
      out += "refused";
      break;
    case Status::Baseline:
      out += "baseline";
      break;
    case Status::Observe:
      out += "observe";
      break;
    case Status::Reuse:
    case Status::Composed:
      out += "configuration_admitted";
      break;
  }
  out +=
      "\",\"scope\":\"configuration_only\",\"caller_facts_authenticated\":"
      "false,\"reasons\":[";
  for (std::size_t i = 0; i < decision.reason_count; ++i) {
    if (i != 0) out += ',';
    out += '"';
    out += label(decision.reasons[i]);
    out += '"';
  }
  out += "]}";
  return out;
}
}  // namespace akavion::verl
