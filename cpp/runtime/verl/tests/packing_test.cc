#include "packing.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
void require(bool okay) {
  if (!okay) {
    std::cerr << "veRL row-plan contract failed\n";
    std::exit(1);
  }
}
}  // namespace
int main() {
  using akavion::verl::packing_plan;
  for (unsigned mask = 0; mask < 256; ++mask) {
    std::array<std::uint8_t, 8> flags{};
    for (std::size_t i = 0; i < flags.size(); ++i)
      flags[i] = static_cast<std::uint8_t>((mask >> i) & 1U);
    for (const auto micro :
         {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
      for (const bool warmup : {false, true}) {
        auto result = packing_plan(flags, micro, warmup);
        require(result.has_value());
        std::vector<std::size_t> seen;
        for (const auto& rows : result->gradient) {
          require(!rows.empty() && rows.size() <= micro &&
                  std::ranges::is_sorted(rows));
          for (const auto row : rows) {
            require(row < flags.size() && (!result->packed || flags[row] == 0));
            seen.push_back(row);
          }
        }
        for (const auto& rows : result->witness) {
          require(!rows.empty() && rows.size() <= micro &&
                  std::ranges::is_sorted(rows));
          for (const auto row : rows) {
            require(row < flags.size() && flags[row] == 1);
            seen.push_back(row);
          }
        }
        std::ranges::sort(seen);
        require(seen.size() == flags.size());
        for (std::size_t i = 0; i < seen.size(); ++i) require(seen[i] == i);
        if (warmup) require(!result->packed && result->witness.empty());
        if (result->packed)
          require(result->gradient.size() < flags.size() / micro);
      }
    }
  }
  std::array<std::uint8_t, 3> invalid{0, 2, 1};
  require(!packing_plan(invalid, 1, false));
  require(!packing_plan({}, 1, false));
  require(!packing_plan(std::array<std::uint8_t, 4>{}, 0, false));
  require(!packing_plan(std::array<std::uint8_t, 4>{}, 3, false));
}
