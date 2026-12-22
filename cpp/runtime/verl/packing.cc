#include "packing.h"

#include <algorithm>

namespace akavion::verl {
std::expected<PackingPlan, std::string_view> packing_plan(
    std::span<const std::uint8_t> zero_rows, std::size_t micro_batch,
    bool participation_warmup) {
  if (zero_rows.empty() || zero_rows.size() > 65536 || micro_batch == 0 ||
      micro_batch > zero_rows.size() || zero_rows.size() % micro_batch != 0 ||
      std::ranges::any_of(zero_rows, [](auto flag) { return flag > 1; }))
    return std::unexpected("verl_packing_geometry");
  const auto active =
      static_cast<std::size_t>(std::ranges::count(zero_rows, std::uint8_t{0}));
  const auto packs = active / micro_batch + (active % micro_batch != 0 ? 1 : 0);
  PackingPlan result;
  result.packed =
      !participation_warmup && packs < zero_rows.size() / micro_batch;
  for (std::size_t row = 0; row < zero_rows.size(); ++row) {
    auto& batches =
        result.packed && zero_rows[row] != 0 ? result.witness : result.gradient;
    if (batches.empty() || batches.back().size() == micro_batch)
      batches.emplace_back();
    batches.back().push_back(row);
  }
  return result;
}
}  // namespace akavion::verl
