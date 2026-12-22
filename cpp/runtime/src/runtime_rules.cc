#include "akavion/runtime/runtime_rules.h"

#include <array>
#include <cmath>
#include <limits>

#include "runtime_control_json.h"

namespace akavion::runtime {
Fact::Fact() = default;
Fact::~Fact() = default;
Fact::Fact(const Fact&) = default;
Fact& Fact::operator=(const Fact&) = default;
Fact::Fact(Fact&&) noexcept = default;
Fact& Fact::operator=(Fact&&) noexcept = default;
bool Fact::positive() const noexcept {
  switch (kind) {
    case Kind::Int:
      return !integer.starts_with('-') &&
             std::ranges::any_of(integer,
                                 [](char c) { return c >= '1' && c <= '9'; });
    case Kind::Finite:
      return finite > 0.0;
    case Kind::PositiveInfinity:
      return true;
    default:
      return false;
  }
}
bool Fact::random() const noexcept {
  if (kind != Kind::Mapping) return false;
  return std::ranges::any_of(mapping, [](const auto& item) {
    return item.second.random() ||
           ((item.first.contains("drop") || item.first.contains("jitter")) &&
            item.second.positive());
  });
}
bool Configuration::aligned() const noexcept {
  constexpr auto lo = std::numeric_limits<std::int64_t>::min();
  constexpr auto hi = std::numeric_limits<std::int64_t>::max();
  const auto a = steps_per_generation, b = num_iterations;
  if ((a > 0 && ((b > 0 && a > hi / b) || (b < 0 && b < lo / a))) ||
      (a < 0 && ((b > 0 && a < lo / b) || (b < 0 && a < hi / b))))
    return false;
  const auto divisor = a * b;
  if (divisor == 0 || (gradient_accumulation_steps == lo && divisor == -1))
    return false;
  return gradient_accumulation_steps % divisor == 0;
}
std::vector<std::string_view> Configuration::config_reasons() const {
  std::vector<std::string_view> out;
  if (!aligned()) out.emplace_back("misaligned_generation");
  constexpr std::array losses{"grpo",  "bnpo",  "dr_grpo", "dapo",
                              "luspo", "cispo", "sapo"};
  constexpr std::array modes{"sequence_mask", "sequence_truncate", "token_mask",
                             "token_truncate"};
  if (!loss_type.value ||
      std::ranges::find(losses, *loss_type.value) == losses.end())
    out.emplace_back("unsupported_loss_type");
  if (!mode.value || std::ranges::find(modes, *mode.value) == modes.end())
    out.emplace_back("unknown_ratio_mode");
  if (processes != 1) out.emplace_back("multi_process");
  return out;
}
std::optional<std::string_view> Configuration::configuration_reason() const {
  auto reasons = config_reasons();
  if (reasons.empty()) return std::nullopt;
  return reasons.front();
}
std::optional<std::string_view> Configuration::fallback_reason() const {
  if (!(use_vllm && correction)) return "no_engine_mismatch_correction";
  if (!training) return "evaluation";
  return configuration_reason();
}
std::vector<std::string_view> Configuration::static_reasons(
    bool shape, bool stochastic) const {
  std::vector<std::string_view> out;
  if (!shape) out.emplace_back("unrecognized_trainer_source");
  if (stochastic) out.emplace_back("stochastic_forward");
  if (!(use_vllm && correction))
    out.emplace_back("no_engine_mismatch_correction");
  auto config = config_reasons();
  out.insert(out.end(), config.begin(), config.end());
  return out;
}
std::vector<std::string_view> NgramSpeculationFacts::refusal_reasons() const {
  std::vector<std::string_view> out;
  const bool valid_engine = engine == "vllm" || engine == "sglang";
  if (!valid_engine) out.emplace_back("unsupported_engine");
  const bool dense = architecture == "dense";
  const bool moe = architecture == "moe";
  if (!dense && !moe) out.emplace_back("unsupported_architecture");
  constexpr std::array positive_regimes{"tool_use", "sql", "code"};
  if (std::ranges::find(positive_regimes, workload_regime) ==
      positive_regimes.end())
    out.emplace_back("workload_regime_unsupported");
  if (!std::isfinite(temperature) || temperature < 0.0)
    out.emplace_back("invalid_sampling_params");
  if (beam_search) out.emplace_back("beam_search_incompatible");
  if (custom_logits_processor)
    out.emplace_back("logits_processor_incompatible");
  if (structured_outputs) out.emplace_back("structured_outputs_incompatible");
  if (num_logprobs != 0) out.emplace_back("logprobs_incompatible");
  if (engine == "vllm" && logprobs_requested &&
      logprobs_mode != "processed_logprobs")
    out.emplace_back("logprobs_mode_incompatible");
  const bool valid_params =
      std::isfinite(model_params_billions) && model_params_billions > 0.0;
  if (!valid_params) out.emplace_back("invalid_model_params");
  if (vocab_size <= 0) out.emplace_back("invalid_vocab_size");
  if (batch_pool_size < 0) out.emplace_back("invalid_batch_pool_size");
  if (dense) {
    if (valid_params && model_params_billions < 4.0)
      out.emplace_back("small_dense_model");
  } else if (moe) {
    if (engine != "sglang") out.emplace_back("moe_requires_sglang");
    if (valid_params && model_params_billions < 30.0)
      out.emplace_back("moe_model_too_small");
    if (vocab_size > 0 && vocab_size < 100000)
      out.emplace_back("moe_vocab_too_small");
    if (num_experts < 128 || num_experts_per_tok <= 0 ||
        num_experts_per_tok > num_experts) {
      out.emplace_back("moe_not_fine_grained");
    } else {
      constexpr std::int64_t kMaxExpertRatioDenom = 16;
      constexpr std::int64_t kVerifyWidth = kNgramDraftTokens + 1;
      constexpr std::int64_t kMaxSlotsPerExpert = 8;
      bool high_fanout =
          num_experts_per_tok > num_experts / kMaxExpertRatioDenom;
      if (!high_fanout && batch_pool_size > 0) {
        const auto max_total_slots =
            num_experts <= std::numeric_limits<std::int64_t>::max() /
                               kMaxSlotsPerExpert
                ? num_experts * kMaxSlotsPerExpert
                : std::numeric_limits<std::int64_t>::max();
        const auto max_pool_topk = max_total_slots / kVerifyWidth;
        high_fanout = batch_pool_size > max_pool_topk ||
                      num_experts_per_tok > max_pool_topk / batch_pool_size;
      }
      if (high_fanout) out.emplace_back("moe_expert_fanout_too_high");
    }
  }
  return out;
}
namespace {
std::size_t count(std::string_view text, std::string_view needle) {
  std::size_t n = 0, at = 0;
  while ((at = text.find(needle, at)) != std::string_view::npos) {
    ++n;
    at += needle.size();
  }
  return n;
}
bool text(std::string_view raw, Text& t) {
  auto o = detail::record(raw, {"kind", "value"}, 2, true);
  std::string kind;
  if (!o || !detail::get(*o, "kind", kind)) return false;
  if (kind == "other")
    return !o->contains("value") || detail::trim(o->at("value")) == "null";
  std::string value;
  if (kind != "value" || !detail::get(*o, "value", value)) return false;
  t.value = std::move(value);
  return true;
}
bool config(std::string_view raw, Configuration& c) {
  auto o = detail::record(
      raw,
      {"gradient_accumulation_steps", "steps_per_generation", "num_iterations",
       "loss_type", "mode", "processes", "use_vllm", "correction", "training"},
      9);
  if (!o || !detail::fields(
                *o, {"gradient_accumulation_steps", "steps_per_generation",
                     "num_iterations", "loss_type", "mode", "processes",
                     "use_vllm", "correction", "training"}))
    return false;
  return detail::get(*o, "gradient_accumulation_steps",
                     c.gradient_accumulation_steps) &&
         detail::get(*o, "steps_per_generation", c.steps_per_generation) &&
         detail::get(*o, "num_iterations", c.num_iterations) &&
         text(o->at("loss_type"), c.loss_type) && text(o->at("mode"), c.mode) &&
         detail::get(*o, "processes", c.processes) &&
         detail::get(*o, "use_vllm", c.use_vllm) &&
         detail::get(*o, "correction", c.correction) &&
         detail::get(*o, "training", c.training);
}
bool fact(std::string_view raw, Fact& f) {
  auto o = detail::record(raw, {"kind", "value"}, 2, true);
  std::string k;
  if (!o || !detail::get(*o, "kind", k)) return false;
  // Fact/Text serde permits unrecognized enum-object fields; runtime's record
  // rules remain closed. See R derived adjacent-tag enum policy.
  if (k == "int") {
    f.kind = Fact::Kind::Int;
    return detail::get(*o, "value", f.integer);
  }
  if (k == "finite") {
    f.kind = Fact::Kind::Finite;
    return detail::get(*o, "value", f.finite) && std::isfinite(f.finite);
  }
  if (k == "bool") {
    f.kind = Fact::Kind::Bool;
    return detail::get(*o, "value", f.boolean);
  }
  if (k == "mapping") {
    f.kind = Fact::Kind::Mapping;
    if (!o->contains("value")) return false;
    auto values = detail::array(o->at("value"));
    if (!values) return false;
    for (const auto& value : *values) {
      auto pair = detail::array(value);
      std::string name;
      Fact nested;
      if (!pair || pair->size() != 2 || !detail::scalar((*pair)[0], name) ||
          !fact((*pair)[1], nested))
        return false;
      f.mapping.emplace_back(std::move(name), std::move(nested));
    }
    return true;
  }
  if (k == "nan")
    f.kind = Fact::Kind::Nan;
  else if (k == "positive_infinity")
    f.kind = Fact::Kind::PositiveInfinity;
  else if (k == "negative_infinity")
    f.kind = Fact::Kind::NegativeInfinity;
  else if (k == "other")
    f.kind = Fact::Kind::Other;
  else
    return false;
  return !o->contains("value") || detail::trim(o->at("value")) == "null";
}
std::string optional(std::optional<std::string_view> r) {
  return r ? detail::quote(*r) : "null";
}
}  // namespace
// R has this positional source-pair API; preserve rollout/loss argument order.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool source_shape(std::string_view rollout, std::string_view loss) noexcept {
  constexpr std::array required{
      "if self.args.gradient_accumulation_steps % generate_every != 0 or (",
      "output[\"importance_sampling_ratio\"] = vllm_importance_sampling_ratio",
      "output[\"sampling_per_token_logps\"] = sampling_per_token_logps"};
  constexpr auto forward = "self._get_per_token_logps_and_entropies(";
  constexpr auto old =
      "old_per_token_logps = per_token_logps.detach() if old_per_token_logps "
      "is None else old_per_token_logps";
  constexpr auto ratio =
      "per_token_loss = per_token_loss * inputs[\"importance_sampling_ratio\"]";
  const auto a = loss.find(forward), b = loss.find(old), c = loss.find(ratio);
  return std::ranges::all_of(required,
                             [&](auto s) { return rollout.contains(s); }) &&
         count(rollout, "self.vllm_importance_sampling_correction") == 4 &&
         count(loss, forward) == 1 && a != std::string_view::npos &&
         b != std::string_view::npos && c != std::string_view::npos && a < b &&
         b < c;
}
std::string decide(std::string_view raw) {
  constexpr auto invalid = "{\"ok\":false,\"reason\":\"native_facts_invalid\"}";
  auto o = detail::object(raw);
  const auto input = detail::trim(raw);
  if (!input.empty() && input.front() == '[') {
    auto parts = detail::array(raw);
    std::string name;
    if (!parts || parts->empty() || !detail::scalar(parts->front(), name))
      return invalid;
    if (name == "engine_correction")
      o = detail::record(raw, {"operation", "use_vllm", "correction"}, 3);
    else if (name == "configuration" || name == "fallback" || name == "aligned")
      o = detail::record(raw, {"operation", "config"}, 2);
    else if (name == "static")
      o = detail::record(raw, {"operation", "config", "shape", "stochastic"},
                         4);
    else if (name == "source_shape")
      o = detail::record(raw, {"operation", "rollout", "loss"}, 3);
    else if (name == "random")
      o = detail::record(raw, {"operation", "fact"}, 2);
    else if (name == "reused_logprob")
      o = detail::record(raw, {"operation", "current", "generated", "training"},
                         4);
    else
      return invalid;
  }
  std::string op, value;
  if (!o || !detail::get(*o, "operation", op)) return invalid;
  if (op == "configuration" || op == "fallback" || op == "aligned" ||
      op == "static") {
    Configuration c;
    if (!detail::fields(
            *o, {"operation", "config"},
            op == "static"
                ? std::initializer_list<std::string_view>{"shape", "stochastic"}
                : std::initializer_list<std::string_view>{}) ||
        !config(o->at("config"), c))
      return invalid;
    if (op == "configuration")
      value = optional(c.configuration_reason());
    else if (op == "fallback")
      value = optional(c.fallback_reason());
    else if (op == "aligned")
      value = c.aligned() ? "true" : "false";
    else {
      bool shape{}, stochastic{};
      if (!detail::get(*o, "shape", shape) ||
          !detail::get(*o, "stochastic", stochastic))
        return invalid;
      value = "[";
      for (auto why : c.static_reasons(shape, stochastic)) {
        if (value.size() > 1) value += ',';
        value += detail::quote(why);
      }
      value += ']';
    }
  } else if (op == "engine_correction") {
    bool use{}, correction{};
    if (!detail::fields(*o, {"operation", "use_vllm", "correction"}) ||
        !detail::get(*o, "use_vllm", use) ||
        !detail::get(*o, "correction", correction))
      return invalid;
    value = use && correction ? "true" : "false";
  } else if (op == "reused_logprob") {
    std::int64_t current{}, generated{};
    bool training{};
    if (!detail::fields(*o,
                        {"operation", "current", "generated", "training"}) ||
        !detail::get(*o, "current", current) ||
        !detail::get(*o, "generated", generated) ||
        !detail::get(*o, "training", training))
      return invalid;
    value = reused_logprob(current, generated, training) ? "true" : "false";
  } else if (op == "source_shape") {
    std::string rollout, loss;
    if (!detail::fields(*o, {"operation", "rollout", "loss"}) ||
        !detail::get(*o, "rollout", rollout) || !detail::get(*o, "loss", loss))
      return invalid;
    value = source_shape(rollout, loss) ? "true" : "false";
  } else if (op == "random") {
    Fact f;
    if (!detail::fields(*o, {"operation", "fact"}) || !fact(o->at("fact"), f))
      return invalid;
    value = f.random() ? "true" : "false";
  } else if (op == "ngram_speculation") {
    NgramSpeculationFacts n;
    if (!detail::fields(
            *o,
            {"operation", "engine", "architecture", "workload_regime",
             "model_params_billions", "vocab_size", "num_experts",
             "num_experts_per_tok", "batch_pool_size", "temperature",
             "num_logprobs", "logprobs_requested", "logprobs_mode",
             "beam_search", "custom_logits_processor", "structured_outputs"}) ||
        !detail::get(*o, "engine", n.engine) ||
        !detail::get(*o, "architecture", n.architecture) ||
        !detail::get(*o, "workload_regime", n.workload_regime) ||
        !detail::get(*o, "model_params_billions", n.model_params_billions) ||
        !detail::get(*o, "vocab_size", n.vocab_size) ||
        !detail::get(*o, "num_experts", n.num_experts) ||
        !detail::get(*o, "num_experts_per_tok", n.num_experts_per_tok) ||
        !detail::get(*o, "batch_pool_size", n.batch_pool_size) ||
        !detail::get(*o, "temperature", n.temperature) ||
        !detail::get(*o, "num_logprobs", n.num_logprobs) ||
        !detail::get(*o, "logprobs_requested", n.logprobs_requested) ||
        !detail::get(*o, "logprobs_mode", n.logprobs_mode) ||
        !detail::get(*o, "beam_search", n.beam_search) ||
        !detail::get(*o, "custom_logits_processor",
                     n.custom_logits_processor) ||
        !detail::get(*o, "structured_outputs", n.structured_outputs))
      return invalid;
    const auto reasons = n.refusal_reasons();
    const bool admitted = reasons.empty();
    value = std::string("{\"admitted\":") + (admitted ? "true" : "false") +
            R"(,"semantic_class":)" + (admitted ? "\"D\"" : "\"unchanged\"") +
            R"(,"effective_strategy":)" +
            (admitted ? "\"ngram_speculation\"" : "\"baseline\"") +
            R"(,"reasons":[)";
    for (std::size_t i = 0; i < reasons.size(); ++i) {
      if (i != 0) value += ',';
      value += detail::quote(reasons[i]);
    }
    value += "]}";
  } else
    return invalid;
  return "{\"ok\":true,\"value\":" + value + "}";
}
}  // namespace akavion::runtime
