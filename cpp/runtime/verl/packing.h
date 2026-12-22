#pragma once
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <vector>

namespace akavion::verl {
struct PackingPlan {
  bool packed{};
  std::vector<std::vector<std::size_t>> gradient;
  std::vector<std::vector<std::size_t>> witness;
};
// Facts are finite, exact-zero row flags extracted by the source-bound tensor
// bridge. This function owns all output indexes and retains no input view.
// It changes neither the original batch denominator nor optimizer boundaries.
[[nodiscard]] std::expected<PackingPlan, std::string_view> packing_plan(
    std::span<const std::uint8_t> zero_rows, std::size_t micro_batch,
    bool participation_warmup);
}  // namespace akavion::verl
