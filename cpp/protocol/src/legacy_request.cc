#include "akavion/protocol/legacy_request.h"

#include <algorithm>
#include <array>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <span>

namespace akavion::protocol::legacy::detail {
struct WireCapabilities {
  std::string_view framework;
  bool dense_model;
  bool single_process;
  bool vllm;
  std::uint8_t gpu_count;
  std::uint16_t memory_gib_per_gpu;
};
struct Wire {
  std::string_view schema;
  std::string_view request_id;
  std::uint64_t created_at;
  std::string_view profile;
  WireCapabilities capabilities;
  std::vector<std::string_view> permitted_bundles;
};
}  // namespace akavion::protocol::legacy::detail

template <>
struct glz::meta<akavion::protocol::legacy::detail::WireCapabilities> {
  using T = akavion::protocol::legacy::detail::WireCapabilities;
  static constexpr auto value = glz::object(
      "framework", &T::framework, "dense_model", &T::dense_model,
      "single_process", &T::single_process, "vllm", &T::vllm, "gpu_count",
      &T::gpu_count, "memory_gib_per_gpu", &T::memory_gib_per_gpu);
};
template <>
struct glz::meta<akavion::protocol::legacy::detail::Wire> {
  using T = akavion::protocol::legacy::detail::Wire;
  static constexpr auto value = glz::object(
      "schema", &T::schema, "request_id", &T::request_id, "created_at",
      &T::created_at, "profile", &T::profile, "capabilities", &T::capabilities,
      "permitted_bundles", &T::permitted_bundles);
};

namespace akavion::protocol::legacy {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
constexpr std::uint64_t max_time = 4102444800;

struct StrictOptions : glz::opts {
  bool validate_skipped = true;
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
  bool concatenate = true;
};
constexpr auto strict = [] {
  StrictOptions options{};
  options.null_terminated = false;
  options.comments = false;
  options.minified = false;
  options.partial_read = false;
  options.internal = 0;
  return options;
}();
struct WriteOptions : glz::opts {
  bool escape_control_characters = true;
};
constexpr WriteOptions write_options{};
using Fields = glz::inplace_vector<std::pair<std::string, glz::raw_json>, 6>;
constexpr std::array<std::string_view, 6> root_keys{
    "schema",  "request_id",   "created_at",
    "profile", "capabilities", "permitted_bundles"};
constexpr std::array<std::string_view, 6> cap_keys{
    "framework", "dense_model", "single_process",
    "vllm",      "gpu_count",   "memory_gib_per_gpu"};

std::expected<std::array<std::string, 6>, Error> object(
    std::string_view bytes, std::span<const std::string_view, 6> keys) {
  Fields fields;
  if (glz::read<strict>(fields, bytes) || fields.size() != keys.size())
    return invalid;
  std::array<bool, 6> seen{};
  std::array<std::string, 6> values;
  for (auto& [key, raw] : fields) {
    const auto found = std::ranges::find(keys, key);
    if (found == keys.end()) return invalid;
    const auto index = static_cast<std::size_t>(found - keys.begin());
    if (seen[index]) return invalid;
    seen[index] = true;
    values[index] = std::move(raw.str);
  }
  return values;
}

template <typename T>
bool read(T& value, std::string_view bytes) {
  return !glz::read<strict>(value, bytes);
}

// Glaze's unsigned conversion permits exponent syntax. Serde's integer fields
// accept only unsigned integer tokens. Syntax/leading zeros are checked by the
// mandatory whole-document validator, not by this token-type restriction.
bool integer(std::uint64_t& value, std::string_view bytes) {
  const auto first = bytes.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return false;
  const auto last = bytes.find_last_not_of(" \t\r\n");
  bytes = bytes.substr(first, last - first + 1);
  return std::ranges::all_of(bytes,
                             [](char c) { return c >= '0' && c <= '9'; }) &&
         read(value, bytes);
}

std::expected<void, Error> validate_value(const RequestInputs& value,
                                          std::uint64_t now) {
  const auto& caps = value.capabilities;
  if (label(value.schema).empty() || label(value.profile).empty() ||
      value.request_id.size() != 32 ||
      !std::ranges::all_of(value.request_id,
                           [](char c) {
                             return (c >= '0' && c <= '9') ||
                                    (c >= 'a' && c <= 'f');
                           }) ||
      value.created_at > max_time || now > max_time ||
      caps.framework != Framework::TrlGrpo || caps.gpu_count < 1 ||
      caps.gpu_count > 64 || caps.memory_gib_per_gpu < 1 ||
      caps.memory_gib_per_gpu > 1024 || value.permitted_bundles.empty() ||
      value.permitted_bundles.size() > 4)
    return invalid;
  std::array<bool, 4> seen{};
  for (const auto bundle : value.permitted_bundles) {
    if (label(bundle).empty()) return invalid;
    const auto index = static_cast<std::size_t>(bundle);
    if (seen[index]) return invalid;
    seen[index] = true;
  }
  if (!seen[0]) return invalid;
  // Both operands were bounded above, so these sums cannot overflow u64.
  if (value.created_at > now + 30 || now >= value.created_at + 300)
    return std::unexpected(Error::StaleArtifact);
  return {};
}
}  // namespace

std::string_view label(RequestSchema value) noexcept {
  switch (value) {
    case RequestSchema::V1:
      return "akavion.plan-request.v1";
  }
  return {};
}
std::string_view label(Profile value) noexcept {
  switch (value) {
    case Profile::SyntheticFixtureV1:
      return "synthetic_fixture_v1";
  }
  return {};
}
std::string_view label(Framework value) noexcept {
  switch (value) {
    case Framework::TrlGrpo:
      return "trl_grpo";
    case Framework::VerlPpo:
      return "verl_ppo";
  }
  return {};
}
std::string_view label(Bundle value) noexcept {
  switch (value) {
    case Bundle::Baseline:
      return "baseline";
    case Bundle::RescoreFusion:
      return "rescore_fusion";
    case Bundle::RowPacking:
      return "row_packing";
    case Bundle::Composed:
      return "composed";
  }
  return {};
}

std::expected<Request, Error> Request::create(RequestInputs value,
                                              std::uint64_t now) {
  if (auto result = validate_value(value, now); !result)
    return std::unexpected(result.error());
  return Request(std::move(value), std::nullopt);
}

std::expected<Request, Error> Request::parse(std::string_view bytes,
                                             std::uint64_t now) {
  if (bytes.empty() || bytes.size() > 8192) return invalid;
  // The range-of-pairs reader preserves decoded duplicate keys but is
  // permissive about commas. This strict pass is required before extracting any
  // fields.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  auto root = object(bytes, root_keys);
  if (!root) return invalid;
  auto caps = object((*root)[4], cap_keys);
  if (!caps) return invalid;
  RequestInputs value;
  std::string schema, profile, framework;
  std::uint64_t count{}, memory{};
  if (!read(schema, (*root)[0]) || schema != label(RequestSchema::V1) ||
      !read(value.request_id, (*root)[1]) ||
      !integer(value.created_at, (*root)[2]) || !read(profile, (*root)[3]) ||
      profile != label(Profile::SyntheticFixtureV1) ||
      !read(framework, (*caps)[0]) ||
      !read(value.capabilities.dense_model, (*caps)[1]) ||
      !read(value.capabilities.single_process, (*caps)[2]) ||
      !read(value.capabilities.vllm, (*caps)[3]) ||
      !integer(count, (*caps)[4]) || count > 64 ||
      !integer(memory, (*caps)[5]) || memory > 1024)
    return invalid;
  if (framework == label(Framework::TrlGrpo))
    value.capabilities.framework = Framework::TrlGrpo;
  else if (framework == label(Framework::VerlPpo))
    value.capabilities.framework = Framework::VerlPpo;
  else
    return invalid;
  value.capabilities.gpu_count = static_cast<std::uint8_t>(count);
  value.capabilities.memory_gib_per_gpu = static_cast<std::uint16_t>(memory);
  glz::inplace_vector<std::string, 4> bundles;
  if (!read(bundles, (*root)[5])) return invalid;
  for (const auto& name : bundles) {
    bool found = false;
    for (const auto bundle : {Bundle::Baseline, Bundle::RescoreFusion,
                              Bundle::RowPacking, Bundle::Composed}) {
      if (name == label(bundle)) {
        value.permitted_bundles.push_back(bundle);
        found = true;
        break;
      }
    }
    if (!found) return invalid;
  }
  if (auto result = validate_value(value, now); !result)
    return std::unexpected(result.error());
  return Request(std::move(value), std::string(bytes));
}

std::expected<void, Error> Request::validate(std::uint64_t now) const {
  return validate_value(value_, now);
}
std::expected<std::string, Error> Request::value_bytes() const {
  return serialize_value(value_);
}

std::expected<std::string, Error> serialize_value(const RequestInputs& value) {
  if (label(value.schema).empty() || label(value.profile).empty() ||
      label(value.capabilities.framework).empty())
    return invalid;
  // Unlike validated requests, constructor inputs may contain arbitrary text.
  // Let the pinned JSON writer escape it, including embedded NULs.
  std::string bytes;
  const auto& caps = value.capabilities;
  std::vector<std::string_view> bundles;
  for (const auto bundle : value.permitted_bundles) {
    if (label(bundle).empty()) return invalid;
    bundles.push_back(label(bundle));
  }
  const detail::Wire wire{
      label(value.schema),
      value.request_id,
      value.created_at,
      label(value.profile),
      {label(caps.framework), caps.dense_model, caps.single_process, caps.vllm,
       caps.gpu_count, caps.memory_gib_per_gpu},
      std::move(bundles)};
  if (glz::write<write_options>(wire, bytes)) return invalid;
  // Glaze 9.1.0 spells control escapes with uppercase hex; serde_json uses
  // lowercase. Walk writer-emitted escapes, skipping escaped backslashes, so
  // literal text such as "\\\\u001F" is never rewritten.
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    if (bytes[index] != '\\' || index + 1 >= bytes.size()) continue;
    if (bytes[index + 1] == 'u' && bytes.size() - index >= 6) {
      for (std::size_t digit = index + 2; digit < index + 6; ++digit) {
        if (bytes[digit] >= 'A' && bytes[digit] <= 'F')
          bytes[digit] = static_cast<char>(bytes[digit] - 'A' + 'a');
      }
      index += 5;
    } else {
      ++index;
    }
  }
  // C++ strings, unlike Rust Strings, can contain invalid UTF-8. Refuse those
  // unrepresentable constructor values rather than emitting malformed JSON.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  return bytes;
}
}  // namespace akavion::protocol::legacy
