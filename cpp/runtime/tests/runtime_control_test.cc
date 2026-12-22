#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <type_traits>

#include "akavion/runtime/runtime_admission.h"
#include "akavion/runtime/runtime_rules.h"

namespace r = akavion::runtime;
namespace e = akavion::protocol::execution;
namespace {
void require(bool condition, const char* why) {
  if (!condition) {
    std::cerr << why << '\n';
    std::exit(1);
  }
}
e::NativeBinding native() {
  return {std::string(64, 'a'),
          "akavion-native-0.8.0:aarch64-apple-darwin:abi3-py311:" +
              std::string(64, 'f'),
          "abi3-py311"};
}
r::Session session(bool composed = false) {
  auto s = composed
               ? r::Session::checked_composed(
                     8, 2, r::Composition::ComposedExact, native(), 10)
               : r::Session::checked(8, 2, r::Strategy::Baseline, native(), 10);
  require(s.has_value(), "construct session");
  return std::move(*s);
}
void steps(r::Session& s) {
  for (std::uint64_t n = 0; n < 2; ++n) {
    require(s.step_begin(n).has_value(), "begin step");
    require(s.pre_optimizer(n).has_value(), "pre optimizer");
    require(s.step_end(n + 1).has_value(), "end step");
  }
}
}  // namespace
int main() try {
  static_assert(!std::is_copy_constructible_v<r::Session>);
  constexpr auto max = std::numeric_limits<std::uint64_t>::max();
  constexpr auto min = std::numeric_limits<std::int64_t>::min();
  auto relabelled =
      r::State::checked(8, 2, r::Strategy::Baseline, native(), "0.7.0");
  require(!relabelled && relabelled.error().code == "native_runtime_mismatch",
          "caller cannot relabel the compiled runtime");
  auto relabelled_session =
      r::Session::checked(8, 2, r::Strategy::Baseline, native(), 10, "0.7.0");
  require(!relabelled_session &&
              relabelled_session.error().code == "native_runtime_mismatch",
          "Session also enforces the compiled runtime");
  {
    auto large = session();
    const std::string padding(1048577, ' ');
    const auto begin =
        "{" + padding +
        R"("global_step":0,"horizon":8,"configured_horizon":8,"startup_us":1})";
    require(large.begin_json(begin).has_value(),
            "Rust has no 1MiB Begin JSON cap");
    steps(large);
    const auto metadata =
        "{" + padding +
        R"("monitor_overhead_ns":0,"fallback_batches":0,"event_log_dropped_events":0,"event_log_dropped_bytes":0,"all_in_host_wall_us":0})";
    require(large.finalize_json(true, {}, metadata).has_value(),
            "Rust has no 1MiB Metadata JSON cap");
  }
  r::Configuration config{4, 4,    1,    {{"grpo"}}, {{"token_mask"}},
                          1, true, true, true};
  require(config.aligned(), "aligned");
  config.steps_per_generation = min;
  config.num_iterations = -1;
  require(!config.aligned(), "multiplication overflow refuses");
  config.steps_per_generation = 1;
  config.num_iterations = -1;
  config.gradient_accumulation_steps = min;
  require(!config.aligned(), "signed remainder overflow refuses");
  config.training = false;
  config.use_vllm = false;
  require(config.fallback_reason() == "no_engine_mismatch_correction",
          "fallback order");
  config.use_vllm = true;
  require(config.fallback_reason() == "evaluation", "evaluation order");
  require(
      r::decide(
          R"({"operation":"reused_logprob","current":-9223372036854775808,"generated":9223372036854775807,"training":false})") ==
          R"({"ok":true,"value":true})",
      "signed exact decision");
  require(
      r::decide(
          R"({"operation":"reused_logprob","current":9223372036854775808,"generated":0,"training":true})") ==
          R"({"ok":false,"reason":"native_facts_invalid"})",
      "signed boundary refuses");
  require(
      r::decide(
          R"({"operation":"engine_correction","use_vllm":true,"use_\u0076llm":false,"correction":true})") ==
          R"({"ok":false,"reason":"native_facts_invalid"})",
      "escaped duplicate refuses");
  for (int mode = 0; mode < 5; ++mode) {
    auto s = session();
    require(s.begin({0, 8, 8, 1, {}}).has_value(), "begin");
    if (mode == 0) {
      steps(s);
      auto rec = s.finalize(true, {}, {});
      require(rec.has_value(), "complete record");
      require(std::get<e::TrainingRecord>(*rec).status ==
                  e::TrainingStatus::Complete,
              "complete");
      auto again = s.finalize(false, "backend_exception", {});
      require(again == rec, "idempotent terminal");
      auto bytes = e::serialize_value(std::get<e::TrainingRecord>(*rec));
      require(bytes && s.owns_record(*bytes), "legacy record ownership");
      const auto reason = bytes->find("\"reason\":null,");
      require(reason != std::string::npos, "nullable reason present");
      bytes->erase(reason, std::string_view{"\"reason\":null,"}.size());
      require(!s.owns_record(*bytes),
              "write_record requires serialized Value correspondence");
    } else {
      if (mode == 1) require(!s.step_end(1), "missing callbacks");
      if (mode == 2) {
        require(s.step_begin(0).has_value(), "partial begin");
        require(!s.step_end(1), "missing optimizer");
      }
      if (mode == 3) require(!s.step_begin(1), "skip step");
      if (mode == 4) {
        require(s.step_begin(0).has_value(), "duplicate begin");
        require(!s.step_begin(0), "duplicate refuses");
      }
      require(!s.pre_optimizer(0), "poison terminal");
      auto rec = s.finalize(false, "runtime_step_drift", {});
      require(rec.has_value() && std::get<e::TrainingRecord>(*rec).status ==
                                     e::TrainingStatus::FailedPartial,
              "failed partial");
    }
  }
  {
    auto legacy = session();
    require(legacy.begin({0, 8, 8, 10, {}}).has_value(),
            "legacy inclusive activation");
    auto current = session(true);
    auto failure = current.begin({0, 8, 9, 10, {}});
    require(
        !failure && failure.error().code == "activation_cost_bound_exceeded",
        "composed activation precedes horizon");
    require(!current.begin({0, 8, 8, 1, {}}), "cannot restart failed begin");
  }
  {
    auto s = session(true);
    require(
        s.begin_json(
             R"({"global_step":0,"horizon":8,"configured_horizon":8,"startup_us":1})")
            .has_value(),
        "missing optional prefix");
    steps(s);
    auto rec = s.finalize_json(
        true, {},
        R"({"monitor_overhead_ns":0,"fallback_batches":0,"event_log_dropped_events":0,"event_log_dropped_bytes":0,"all_in_host_wall_us":0,"composed_counters_complete":true})");
    require(rec.has_value(), "composed complete JSON");
    require(s.owns_record(*rec), "terminal ownership");
    auto parsed = e::TrainingRecordV3::parse(*rec);
    require(parsed && parsed->status == e::TrainingStatusV3::Complete,
            "complete unaffected by latch");
    require(!s.owns_record("{}"), "foreign record refuses");
    auto moved = std::move(s);
    // Moved-from refusal is an explicit Session API guarantee.
    // NOLINTNEXTLINE(bugprone-use-after-move)
    require(!s.step_end(2), "moved source refuses");
    require(moved.owns_record(*rec), "move transfers custody");
  }
  {
    auto s = session();
    r::Prefix p{max, 1, false, "no", "no", 0, 0};
    auto failure = s.begin({0, 8, 8, 1, p});
    require(!failure && failure.error().code == "live_exceeds_horizon",
            "prefix overflow");
  }
  r::Counters c;
  c.observe(4, 10, 20);
  c.observe(3, 99, 99);
  c.observe(4, {}, {});
  require(c.snapshot() == std::tuple{std::uint64_t{4},
                                     std::optional<std::uint64_t>{},
                                     std::optional<std::uint64_t>{}},
          "equal observation replaces optional counts");
  require(c.phase("generation", 10).has_value(), "phase");
  require(c.phase("update", 5).has_value(), "backwards phase permitted");
  require(!c.phase("bogus", max), "unknown phase no accounting");
  auto times = c.take_phase_ns(8);
  require(times["generation"] == 0 && times["update"] == 3,
          "phase saturating delta");
  require(c.take_phase_ns(7).at("update") == 0, "take clamps previous clock");
  require(c.take_phase_ns(10).at("update") == 2, "take advances clock");
  require(r::interval_union({{0, max}, {max, max}}) ==
              r::Result<std::uint64_t>(max),
          "max interval");
  require(r::interval_union({{1, 4}, {3, 8}, {20, 20}}) ==
              r::Result<std::uint64_t>(7),
          "merged union");
  require(!r::interval_union({{2, 1}}), "reverse interval");
  std::array<std::uint8_t, 32> secret{};
  auto key = r::gpu_key(secret, "GPU-0");
  require(key && key->size() == 32, "gpu pseudonym");
  require(!r::gpu_key(secret, std::string(129, 'a')), "uuid byte length");
  require(!r::gpu_key(secret, "\xc3\xa9"), "uuid ascii");
  {
    // Workload-gated upstream ngram (k = 4) regime guards.
    r::NgramSpeculationFacts qwen3_4b_vllm{
        .engine = "vllm",
        .architecture = "dense",
        .workload_regime = "tool_use",
        .model_params_billions = 4.0,
        .vocab_size = 151936,
        .num_experts = 0,
        .num_experts_per_tok = 0,
        .batch_pool_size = 32,
        .temperature = 0.8,
        .num_logprobs = 0,
        .logprobs_requested = true,
        .logprobs_mode = "processed_logprobs",
        .beam_search = false,
        .custom_logits_processor = false,
        .structured_outputs = false,
    };
    require(qwen3_4b_vllm.admitted(), "dense >= 4B tool_use vLLM admitted");
    auto qwen25_7b_sglang = qwen3_4b_vllm;
    qwen25_7b_sglang.engine = "sglang";
    qwen25_7b_sglang.workload_regime = "sql";
    qwen25_7b_sglang.model_params_billions = 7.6;
    qwen25_7b_sglang.logprobs_mode = "";
    require(qwen25_7b_sglang.admitted(), "dense 7.6B sql SGLang admitted");
    auto qwen3_30b_a3b = qwen25_7b_sglang;
    qwen3_30b_a3b.architecture = "moe";
    qwen3_30b_a3b.workload_regime = "code";
    qwen3_30b_a3b.model_params_billions = 30.5;
    qwen3_30b_a3b.vocab_size = 151936;
    qwen3_30b_a3b.num_experts = 128;
    qwen3_30b_a3b.num_experts_per_tok = 8;
    qwen3_30b_a3b.batch_pool_size = 16;
    require(qwen3_30b_a3b.admitted(), "SGLang fine-grained 30B MoE admitted");

    // Refusals: free-form/math GSM8K, small dense <= 2B, OLMoE-1B-7B, vLLM MoE,
    // high fan-out pool, incompatible sampling/logprobs, overflow boundaries.
    auto gsm8k = qwen3_4b_vllm;
    gsm8k.workload_regime = "cot_math";
    require(gsm8k.refusal_reasons() ==
                std::vector<std::string_view>{"workload_regime_unsupported"},
            "cot_math refused");
    auto small_dense = qwen3_4b_vllm;
    small_dense.model_params_billions = 1.7;
    require(small_dense.refusal_reasons() ==
                std::vector<std::string_view>{"small_dense_model"},
            "small dense refused");
    auto olmoe = qwen3_30b_a3b;
    olmoe.model_params_billions = 6.9;
    olmoe.vocab_size = 50304;
    olmoe.num_experts = 64;
    olmoe.num_experts_per_tok = 8;
    olmoe.batch_pool_size = 32;
    require(olmoe.refusal_reasons() ==
                std::vector<std::string_view>{"moe_model_too_small",
                                              "moe_vocab_too_small",
                                              "moe_not_fine_grained"},
            "OLMoE-1B-7B refused");
    auto vllm_moe = qwen3_30b_a3b;
    vllm_moe.engine = "vllm";
    vllm_moe.logprobs_mode = "processed_logprobs";
    require(vllm_moe.refusal_reasons() ==
                std::vector<std::string_view>{"moe_requires_sglang"},
            "vLLM MoE refused");
    auto high_pool_moe = qwen3_30b_a3b;
    high_pool_moe.batch_pool_size = 32;
    require(high_pool_moe.refusal_reasons() ==
                std::vector<std::string_view>{"moe_expert_fanout_too_high"},
            "high pool MoE fanout refused");
    auto overflow_moe = qwen3_30b_a3b;
    overflow_moe.num_experts = std::numeric_limits<std::int64_t>::max();
    overflow_moe.num_experts_per_tok = 8;
    overflow_moe.batch_pool_size = std::numeric_limits<std::int64_t>::max();
    require(overflow_moe.refusal_reasons() ==
                std::vector<std::string_view>{"moe_expert_fanout_too_high"},
            "overflow boundary MoE fanout refused safely");
    auto bad_logprobs = qwen3_4b_vllm;
    bad_logprobs.num_logprobs = 5;
    bad_logprobs.logprobs_mode = "raw_logprobs";
    require(bad_logprobs.refusal_reasons() ==
                std::vector<std::string_view>{"logprobs_incompatible",
                                              "logprobs_mode_incompatible"},
            "incompatible logprobs refused");
    auto unknown_lp_mode = qwen3_4b_vllm;
    unknown_lp_mode.logprobs_mode = "unknown";
    require(unknown_lp_mode.refusal_reasons() ==
                std::vector<std::string_view>{"logprobs_mode_incompatible"},
            "unknown logprobs_mode refused fail-closed");
    require(
        r::decide(
            R"({"operation":"ngram_speculation","engine":"vllm","architecture":"dense","workload_regime":"tool_use","model_params_billions":4.0,"vocab_size":151936,"num_experts":0,"num_experts_per_tok":0,"batch_pool_size":32,"temperature":0.8,"num_logprobs":0,"logprobs_requested":true,"logprobs_mode":"processed_logprobs","beam_search":false,"custom_logits_processor":false,"structured_outputs":false})") ==
            R"({"ok":true,"value":{"admitted":true,"semantic_class":"D","effective_strategy":"ngram_speculation","reasons":[]}})",
        "decide ngram_speculation admit");
    require(
        r::decide(
            R"({"operation":"ngram_speculation","engine":"vllm","architecture":"dense","workload_regime":"gsm8k","model_params_billions":1.5,"vocab_size":151936,"num_experts":0,"num_experts_per_tok":0,"batch_pool_size":32,"temperature":0.8,"num_logprobs":0,"logprobs_requested":true,"logprobs_mode":"processed_logprobs","beam_search":false,"custom_logits_processor":false,"structured_outputs":false})") ==
            R"({"ok":true,"value":{"admitted":false,"semantic_class":"unchanged","effective_strategy":"baseline","reasons":["workload_regime_unsupported","small_dense_model"]}})",
        "decide ngram_speculation refuse baseline-labelled");
    require(
        r::decide(
            R"({"operation":"ngram_speculation","engine":"vllm","extra":true})") ==
            R"({"ok":false,"reason":"native_facts_invalid"})",
        "decide ngram_speculation rejects malformed JSON");
  }
  std::cout << "runtime control deterministic tests passed\n";
} catch (...) {
  std::cerr << "runtime test failed with a native exception\n";
  return 1;
}
