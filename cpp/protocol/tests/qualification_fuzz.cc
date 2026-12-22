#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <type_traits>

#include "akavion/protocol/qualification.h"
#include "qualification_fixture.h"
namespace {
using namespace akavion::protocol::qualification;
template <typename T>
void dto(std::string_view bytes) {
  const auto value = decode_value<T>(bytes);
  if (!value) return;
  const auto output = serialize_value(*value);
  if (!output) std::abort();
  const auto storage = std::make_unique_for_overwrite<char[]>(output->size());
  std::ranges::copy(*output, storage.get());
  const auto again = decode_value<T>({storage.get(), output->size()});
  if (!again || *again != *value) std::abort();
  if constexpr (std::is_same_v<T, Contract> || std::is_same_v<T, Summary>) {
    if (value->validate().has_value() != again->validate().has_value())
      std::abort();
  }
}
template <typename T>
void artifact(std::string_view bytes) {
  const auto value = T::parse(bytes);
  if (!value) return;
  if (!value->validate()) std::abort();
  const auto output = serialize_value(*value);
  if (!output) std::abort();
  const auto storage = std::make_unique_for_overwrite<char[]>(output->size());
  std::ranges::copy(*output, storage.get());
  const auto again = T::parse({storage.get(), output->size()});
  if (!again || *again != *value) std::abort();
}
std::uint64_t u64(std::string_view bytes) {
  std::uint64_t v = 0;
  for (std::size_t i = 0; i < 8; ++i)
    v |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i]))
         << (8 * i);
  return v;
}
void bound(std::string_view timing, std::string_view summary) {
  const auto t = std::make_unique_for_overwrite<char[]>(timing.size());
  const auto s = std::make_unique_for_overwrite<char[]>(summary.size());
  std::ranges::copy(timing, t.get());
  std::ranges::copy(summary, s.get());
  const auto result =
      parse_bound({t.get(), timing.size()}, {s.get(), summary.size()});
  if (result) {
    // Copy construction is intentionally exercised on each accepted fuzz case.
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const auto copy = *result;
    if (copy.summary() != result->summary() ||
        copy.pairs().size() != result->pairs().size() ||
        copy.deadline_seconds() != result->deadline_seconds())
      std::abort();
  }
}
}  // namespace
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  if (size == 0 || size > 12293) return 0;
  try {
    const auto storage = std::make_unique_for_overwrite<char[]>(size - 1);
    std::copy_n(reinterpret_cast<const char*>(data + 1), size - 1,
                storage.get());
    const std::string_view bytes{storage.get(), size - 1};
    switch (data[0] % 20) {
      case 0:
        artifact<Contract>(bytes);
        dto<Contract>(bytes);
        break;
      case 1:
        artifact<Summary>(bytes);
        dto<Summary>(bytes);
        break;
      case 2:
        bound(bytes, m2d2_test::summary);
        dto<TimingEvidence>(bytes);
        break;
      case 3: {
        if (bytes.size() < 4) break;
        std::uint32_t n = 0;
        for (std::size_t i = 0; i < 4; ++i)
          n |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i]))
               << (8 * i);
        if (n <= bytes.size() - 4)
          bound(bytes.substr(4 + n), bytes.substr(4, n));
        break;
      }
      case 4:
        if (bytes.size() >= 24) {
          const auto value = pair_saving_ppm(u64(bytes), u64(bytes.substr(8)),
                                             u64(bytes.substr(16)));
          if (value && (*value < -1'000'000'000'000LL || *value > 1'000'000))
            std::abort();
        }
        break;
      case 5:
        dto<Numerics>(bytes);
        break;
      case 6:
        dto<Contract>(bytes);
        break;
      case 7:
        dto<PublicContract>(bytes);
        break;
      case 8:
        dto<Scope>(bytes);
        break;
      case 9:
        dto<Applicability>(bytes);
        break;
      case 10:
        dto<Controls>(bytes);
        break;
      case 11:
        dto<Triple>(bytes);
        break;
      case 12:
        dto<Candidate>(bytes);
        break;
      case 13:
        dto<Timing>(bytes);
        break;
      case 14:
        dto<Cost>(bytes);
        break;
      case 15:
        dto<Cleanup>(bytes);
        break;
      case 16:
        dto<Summary>(bytes);
        break;
      case 17:
        dto<PairDuration>(bytes);
        break;
      case 18:
        dto<PairDurations>(bytes);
        break;
      case 19:
        dto<TimingEvidence>(bytes);
        break;
      default:
        std::abort();
    }
  } catch (...) {
    std::abort();
  }
  return 0;
}
