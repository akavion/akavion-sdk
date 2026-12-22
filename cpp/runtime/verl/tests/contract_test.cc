#include <array>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>

#include "admission.h"
#include "c_api.h"

namespace {
void require(bool condition) {
  if (!condition) {
    std::cerr << "veRL contract failed\n";
    std::exit(1);
  }
}
std::string facts() {
  std::string pins = "{";
  for (const auto& pin : akavion::verl::source_pins()) {
    if (pins.size() != 1) pins += ',';
    pins += '"';
    pins += pin.path;
    pins += "\":\"";
    pins += pin.git_blob_sha1;
    pins += '"';
  }
  pins += '}';
  return R"({"schema":"akavion.verl-facts.v1","framework":"verl_ppo","source_commit":")" +
         std::string(akavion::verl::kCommit) +
         R"(","source_verified":true,"source_blobs":)" + pins +
         R"(,"python_version":"3.12.15","torch_version":"2.11.0","verl_version":"0.9.1","mode":"optimize","requested_strategy":"old_logprob_reuse","on_unavailable":"refuse","config":{"use_v1":true,"trainer_mode":"sync","adv_estimator":"grpo","ppo_epochs":1,"train_batch_size":8,"ppo_mini_batch_size":8,"rollout_n":4,"use_critic":false,"use_kl_in_reward":false,"use_kl_loss":false,"loss_agg_mode":"token-mean","loss_scale_factor":0.0,"rollout_correction_none":true,"loss_mode":"vanilla","distillation_enabled":false,"calculate_sum_pi_squared":false,"router_replay":false,"stochastic_forward":false,"model_dense":true,"custom_model":false,"custom_sampler":false,"parameter_sync_step":1,"actor_strategy":"fsdp","use_dynamic_bsz":false,"use_remove_padding":false,"use_fused_kernels":false,"use_torch_compile":false,"entropy_coeff":0.0,"calculate_entropy":false},"capabilities":{"trainer_hook":true,"worker_loss_hook":true,"model_facts_verified":true,"batch_custody_supported":true}})";
}
std::string change(std::string input, const std::string& from,
                   const std::string& to) {
  const auto index = input.find(from);
  require(index != std::string::npos);
  input.replace(index, from.size(), to);
  return input;
}
void reason(const std::string& input, akavion::verl::Reason expected) {
  const auto decision = akavion::verl::admit(input);
  require(decision.status == akavion::verl::Status::Refused);
  require(decision.reason_count == 1 && decision.reasons[0] == expected);
}
}  // namespace
int main() {
  using akavion::verl::Reason;
  using akavion::verl::Status;
  const auto valid = facts();
  const auto original = valid;
  auto result = akavion::verl::admit(valid);
  require(result.status == Status::Reuse && result.reason_count == 0);
  const auto composed = akavion::verl::admit(
      change(valid, "old_logprob_reuse", "composed_exact"));
  require(composed.status == Status::Composed && composed.reason_count == 0);
  require(akavion::verl::decision_json(composed).find("composed_exact") !=
          std::string::npos);
  const auto configured = akavion::verl::admit(
      change(valid, "old_logprob_reuse", "configured_schedule"));
  require(configured.status == Status::Composed &&
          configured.reason_count == 0);
  const auto megatron_reuse = akavion::verl::admit(change(
      valid, "\"actor_strategy\":\"fsdp\"", "\"actor_strategy\":\"megatron\""));
  require(megatron_reuse.status == Status::Reuse &&
          megatron_reuse.reason_count == 0);
  const auto megatron_composed = akavion::verl::admit(
      change(change(valid, "old_logprob_reuse", "composed_exact"),
             "\"actor_strategy\":\"fsdp\"", "\"actor_strategy\":\"megatron\""));
  require(megatron_composed.status == Status::Composed &&
          megatron_composed.reason_count == 0);
  const auto megatron_configured = akavion::verl::admit(
      change(change(valid, "old_logprob_reuse", "configured_schedule"),
             "\"actor_strategy\":\"fsdp\"", "\"actor_strategy\":\"megatron\""));
  require(megatron_configured.status == Status::Composed &&
          megatron_configured.reason_count == 0);
  reason(change(valid, "\"actor_strategy\":\"fsdp\"",
                "\"actor_strategy\":\"deepspeed\""),
         Reason::ExecutionPath);
  const auto& mpins = akavion::verl::megatron_source_pins();
  require(mpins.size() == akavion::verl::kMegatronSourcePinCount &&
          mpins.size() == 7);
  for (const auto& pin : mpins) {
    require(!pin.path.empty() && pin.git_blob_sha1.size() == 40);
  }
  require(valid == original);
  const auto owned = result;
  auto temporary = valid;
  result = akavion::verl::admit(temporary);
  temporary.assign(temporary.size(), 'x');
  require(akavion::verl::decision_json(result) ==
          akavion::verl::decision_json(owned));
  require(akavion::verl::admit(change(valid, "\"optimize\"", "\"observe\""))
              .status == Status::Observe);
  require(akavion::verl::admit(change(valid, "\"optimize\"", "\"baseline\""))
              .status == Status::Baseline);
  reason("{}", Reason::InvalidFacts);
  reason(valid + " false", Reason::InvalidFacts);
  reason(change(valid, "\"ppo_epochs\":1", "\"ppo_epochs\":true"),
         Reason::InvalidFacts);
  reason(change(valid, "\"ppo_epochs\":1", "\"ppo_epochs\":1.0"),
         Reason::InvalidFacts);
  reason(change(valid, "\"ppo_epochs\":1", "\"ppo_epochs\":-1"),
         Reason::InvalidFacts);
  reason(
      change(valid, "\"ppo_epochs\":1", "\"ppo_epochs\":18446744073709551616"),
      Reason::InvalidFacts);
  reason(change(valid, "\"use_v1\":true", "\"use_v1\":1"),
         Reason::InvalidFacts);
  reason(change(valid, "\"entropy_coeff\":0.0", "\"entropy_coeff\":NaN"),
         Reason::InvalidFacts);
  reason(change(valid, "\"entropy_coeff\":0.0", "\"entropy_coeff\":1e9999"),
         Reason::InvalidFacts);
  reason(change(valid, "\"use_v1\":true", "\"use_v1\":true,\"use_v1\":false"),
         Reason::InvalidFacts);
  reason(
      change(valid, "\"use_v1\":true", "\"use_v1\":true,\"use_v\\u0031\":true"),
      Reason::InvalidFacts);
  reason(change(valid, "\"use_v1\":true", "\"unknown\":true"),
         Reason::InvalidFacts);
  reason(change(valid, "\"use_v1\":true,", ""), Reason::InvalidFacts);
  reason(change(valid, "\"mode\":\"optimize\"", "\"mode\":2"),
         Reason::InvalidFacts);
  reason(change(valid, "\"ppo_epochs\":1", "\"ppo_epochs\":2"), Reason::Epochs);
  reason(
      change(valid, "\"ppo_mini_batch_size\":8", "\"ppo_mini_batch_size\":4"),
      Reason::MiniBatch);
  reason(
      change(valid, "\"parameter_sync_step\":1", "\"parameter_sync_step\":2"),
      Reason::ParameterSync);
  reason(change(valid, "\"source_verified\":true", "\"source_verified\":false"),
         Reason::SourceIdentity);
  reason(change(valid, "\"loss_mode\":\"vanilla\"", "\"loss_mode\":\"forged\""),
         Reason::Loss);
  reason(
      change(valid, "\"worker_loss_hook\":true", "\"worker_loss_hook\":false"),
      Reason::Capabilities);
  reason(std::string(akavion::verl::kMaxFactsBytes + 1, ' '),
         Reason::InvalidFacts);
  const auto fallback = change(
      change(valid, "\"ppo_epochs\":1", "\"ppo_epochs\":2"),
      "\"on_unavailable\":\"refuse\"", "\"on_unavailable\":\"baseline\"");
  require(akavion::verl::admit(fallback).status == Status::Baseline);
  std::array<char, akavion::verl::kMaxDecisionBytes> out{};
  std::size_t length{};
  require(akavion_verl_admit_v1(valid.data(), valid.size(), out.data(),
                                out.size(), &length) == 0);
  require(std::string(out.data(), length) ==
          akavion::verl::decision_json(owned));
  require(akavion_verl_admit_v1(nullptr, 0, out.data(), out.size(), &length) ==
          1);
  require(akavion_verl_admit_v1(valid.data(), valid.size(), out.data(), 1,
                                &length) == 2);
  require(out[0] == '\0' && length > 1);
  require(akavion_verl_admit_v1(valid.data(), valid.size(), out.data(),
                                out.size(), nullptr) == 1);
  auto forged = owned;
  forged.status = static_cast<Status>(255);
  require(akavion::verl::decision_json(forged).find("native_failure") !=
          std::string::npos);
  std::cout << "veRL C++ core/JSON/ABI contracts passed\n";
}
