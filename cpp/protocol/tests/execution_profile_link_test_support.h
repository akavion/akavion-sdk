#pragma once
#include <cstdint>
#include <glaze/glaze.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "akavion/protocol/crypto.h"
#include "akavion/protocol/profile.h"
namespace m2g5_test {
inline void require(bool condition) {
  if (!condition) throw std::runtime_error("m2g5_profile_link_test_failure");
}
inline std::string quote(std::string_view value) {
  std::string result;
  require(!glz::write_json(value, result));
  return result;
}
inline std::string hash(std::string_view bytes) {
  const auto digest = akavion::protocol::crypto::sha256(
      {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  require(digest.has_value());
  auto result = akavion::protocol::crypto::lower_hex(*digest);
  require(result.has_value());
  return std::move(*result);
}
inline std::string link(std::string_view candidate, std::string_view id) {
  return "{\"candidate_sha256\":" + quote(hash(candidate)) +
         ",\"profile_id\":" + quote(id) + "}";
}
inline std::string wrap(std::string_view embedded) {
  return "{\"$serde_json::private::RawValue\":" + quote(embedded) + "}";
}
inline std::string serialized(
    const akavion::protocol::profile::ProfileSummary& value) {
  auto result = akavion::protocol::profile::serialize_value(value);
  require(result.has_value());
  require(
      akavion::protocol::profile::ProfileSummary::parse(*result).has_value());
  return std::move(*result);
}
}  // namespace m2g5_test
