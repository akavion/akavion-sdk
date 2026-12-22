#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>

#include "akavion/protocol/profile.h"
namespace {
using namespace akavion::protocol::profile;
template <typename T>
void roundtrip(const T& parsed) {
  if (!parsed) return;
  if (!parsed->validate()) std::abort();
  const auto bytes = serialize_value(*parsed);
  if (!bytes) std::abort();
  const auto storage = std::make_unique_for_overwrite<char[]>(bytes->size());
  std::ranges::copy(*bytes, storage.get());
  using Value = typename T::value_type;
  const auto again = Value::parse({storage.get(), bytes->size()});
  if (!again || *again != *parsed) std::abort();
}
template <typename T, typename Decode>
void dto_roundtrip(const T& decoded, Decode decode) {
  if (!decoded) return;
  const auto bytes = serialize_value(*decoded);
  if (!bytes) std::abort();
  const auto storage = std::make_unique_for_overwrite<char[]>(bytes->size());
  std::ranges::copy(*bytes, storage.get());
  const auto again = decode({storage.get(), bytes->size()});
  if (!again || *again != *decoded ||
      again->validate().has_value() != decoded->validate().has_value())
    std::abort();
}
}  // namespace
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  if (size > 8193) return 0;
  try {
    const auto storage = std::make_unique_for_overwrite<char[]>(size);
    std::copy_n(reinterpret_cast<const char*>(data), size, storage.get());
    const std::string_view bytes{storage.get(), size};
    const auto one = ProfileSummary::parse(bytes);
    const auto two = ProfileSummaryV2::parse(bytes);
    roundtrip(one);
    roundtrip(two);
    dto_roundtrip(decode_value_v1(bytes), decode_value_v1);
    dto_roundtrip(decode_value_v2(bytes), decode_value_v2);
    auto artifact = ProfileArtifact::parse(bytes);
    if (artifact.has_value() != (one.has_value() || two.has_value()))
      std::abort();
    if (artifact) {
      if (artifact->bytes() != bytes) std::abort();
      auto copy = *artifact;
      auto summary = std::move(*artifact).into_summary();
      if (copy.summary().value_bytes() != summary.value_bytes()) std::abort();
    }
  } catch (...) {
    std::abort();
  }
  return 0;
}
