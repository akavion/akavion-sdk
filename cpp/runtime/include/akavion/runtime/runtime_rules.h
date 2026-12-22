#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "akavion/runtime/runtime_control.h"

namespace akavion::runtime {
// Python extraction stays in Python. These own primitive observations only;
// lists are Other, booleans are not numbers, and integers retain their text.
struct Fact {
  // Instantiate recursive pair/vector operations after Fact is complete.
  Fact();
  ~Fact();
  Fact(const Fact&);
  Fact& operator=(const Fact&);
  Fact(Fact&&) noexcept;
  Fact& operator=(Fact&&) noexcept;
  enum class Kind : std::uint8_t {
    Int,
    Finite,
    Nan,
    PositiveInfinity,
    NegativeInfinity,
    Bool,
    Other,
    Mapping
  };
  Kind kind{Kind::Other};
  std::string integer;
  double finite{};
  bool boolean{};
  std::vector<std::pair<std::string, Fact>> mapping;
  [[nodiscard]] bool positive() const noexcept;
  [[nodiscard]] bool random() const noexcept;
};
struct Text {
  std::optional<std::string> value;
};
struct Configuration {
  std::int64_t gradient_accumulation_steps{};
  std::int64_t steps_per_generation{};
  std::int64_t num_iterations{};
  Text loss_type;
  Text mode;
  std::int64_t processes{};
  bool use_vllm{};
  bool correction{};
  bool training{};
  [[nodiscard]] bool aligned() const noexcept;
  [[nodiscard]] std::vector<std::string_view> config_reasons() const;
  [[nodiscard]] std::optional<std::string_view> configuration_reason() const;
  [[nodiscard]] std::optional<std::string_view> fallback_reason() const;
  [[nodiscard]] std::vector<std::string_view> static_reasons(
      bool shape, bool stochastic) const;
};
[[nodiscard]] bool source_shape(std::string_view rollout,
                                std::string_view loss) noexcept;
[[nodiscard]] constexpr bool reused_logprob(std::int64_t current,
                                            std::int64_t generated,
                                            bool training) noexcept {
  return !training || current == generated;
}
inline constexpr std::int64_t kNgramDraftTokens = 4;
inline constexpr std::int64_t kNgramPromptLookupMin = 3;
inline constexpr std::int64_t kNgramPromptLookupMax = 5;
// Opt-in experimental workload-gated admission facts for upstream engine ngram
// speculation (k = 4, Semantic Class D). Contains no private search or
// cost-model code and no raw customer content. CPU/C++23 rule checks establish
// no GPU speedup, numerical parity, or held-out outcome claim.
struct NgramSpeculationFacts {
  std::string engine;
  std::string architecture;
  std::string workload_regime;
  double model_params_billions{};
  std::int64_t vocab_size{};
  std::int64_t num_experts{};
  std::int64_t num_experts_per_tok{};
  std::int64_t batch_pool_size{};
  double temperature{};
  std::int64_t num_logprobs{};
  bool logprobs_requested{};
  std::string logprobs_mode;
  bool beam_search{};
  bool custom_logits_processor{};
  bool structured_outputs{};
  [[nodiscard]] std::vector<std::string_view> refusal_reasons() const;
  [[nodiscard]] bool admitted() const { return refusal_reasons().empty(); }
};
// Object-form JSON boundary; failures return exactly {ok:false,reason:...}.
// Input is borrowed for this call only. No parser detail is exposed.
[[nodiscard]] std::string decide(std::string_view facts);
}  // namespace akavion::runtime
