#include "akavion/protocol/legacy_response.h"

#include <algorithm>
#include <array>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <limits>
#include <span>
#include <vector>

namespace akavion::protocol::legacy::response_detail {
struct Wire {
  std::string_view schema;
  std::string_view request_id;
  std::string_view request_sha256;
  std::uint64_t issued_at;
  std::uint64_t expires_at;
  std::string_view evidence;
  glz::raw_json decision;
};
}  // namespace akavion::protocol::legacy::response_detail

template <>
struct glz::meta<akavion::protocol::legacy::response_detail::Wire> {
  using T = akavion::protocol::legacy::response_detail::Wire;
  static constexpr auto value = glz::object(
      "schema", &T::schema, "request_id", &T::request_id, "request_sha256",
      &T::request_sha256, "issued_at", &T::issued_at, "expires_at",
      &T::expires_at, "evidence", &T::evidence, "decision", &T::decision);
};

namespace akavion::protocol::legacy {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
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
using Fields = std::vector<std::pair<std::string, glz::raw_json>>;
constexpr std::array<std::string_view, 7> root_keys{
    "schema",     "request_id", "request_sha256", "issued_at",
    "expires_at", "evidence",   "decision"};

std::string_view trim(std::string_view bytes) {
  const auto first = bytes.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  return bytes.substr(first, bytes.find_last_not_of(" \t\r\n") - first + 1);
}
std::expected<Fields, Error> object(std::string_view bytes) {
  bytes = trim(bytes);
  if (bytes.empty() || bytes.front() != '{') return invalid;
  glz::inplace_vector<std::pair<std::string, glz::raw_json>, 7> parsed;
  if (glz::read<strict>(parsed, bytes)) return invalid;
  // Keep Glaze's bounded input container local: its 9.1.0 move constructor
  // cannot instantiate for these nontrivial elements. Returned storage still
  // has at most seven entries, enforced before allocation/copying.
  Fields fields;
  fields.reserve(parsed.size());
  for (auto& entry : parsed) fields.push_back(std::move(entry));
  for (std::size_t i = 0; i < fields.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (fields[i].first == fields[j].first) return invalid;
  return fields;
}
template <typename T>
bool read(T& value, std::string_view bytes) {
  return !glz::read<strict>(value, bytes);
}
bool integer(std::uint64_t& value, std::string_view bytes) {
  bytes = trim(bytes);
  return !bytes.empty() && std::ranges::all_of(bytes, [](char c) {
    return c >= '0' && c <= '9';
  }) && read(value, bytes);
}
std::expected<Decision, Error> decision(std::string_view bytes) {
  auto fields = object(bytes);
  if (!fields || fields->empty() || fields->size() > 2) return invalid;
  std::string kind;
  const glz::raw_json* argument = nullptr;
  std::string argument_key;
  bool has_kind = false;
  for (const auto& [key, raw] : *fields) {
    if (key == "kind") {
      if (!read(kind, raw.str)) return invalid;
      has_kind = true;
    } else {
      argument = &raw;
      argument_key = key;
    }
  }
  if (!has_kind) return invalid;
  if (kind == "baseline" && fields->size() == 1) return Baseline{};
  if (kind == "needs_more_measurement" && fields->size() == 1)
    return NeedsMoreMeasurement{};
  if (!argument || fields->size() != 2) return invalid;
  std::string name;
  if (!read(name, argument->str)) return invalid;
  if (kind == "proposed_trial" && argument_key == "bundle") {
    for (const auto bundle : {Bundle::Baseline, Bundle::RescoreFusion,
                              Bundle::RowPacking, Bundle::Composed})
      if (name == label(bundle)) return ProposedTrial{bundle};
  }
  if (kind == "refusal" && argument_key == "reason" &&
      name == label(RefusalReason::UnsupportedCapabilities))
    return Refusal{};
  return invalid;
}
std::expected<ResponseInputs, Error> decode(std::string_view bytes) {
  if (bytes.empty() || bytes.size() > 8192) return invalid;
  // Mandatory strict syntax pass: the pair reader alone permits missing commas.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  auto fields = object(bytes);
  if (!fields || fields->size() != root_keys.size()) return invalid;
  std::array<std::string_view, 7> values;
  for (const auto& [key, raw] : *fields) {
    const auto found = std::ranges::find(root_keys, key);
    if (found == root_keys.end()) return invalid;
    values[static_cast<std::size_t>(found - root_keys.begin())] = raw.str;
  }
  ResponseInputs result;
  std::string schema, evidence;
  if (!read(schema, values[0]) || schema != label(ResponseSchema::V1) ||
      !read(result.request_id, values[1]) ||
      !read(result.request_sha256, values[2]) ||
      !integer(result.issued_at, values[3]) ||
      !integer(result.expires_at, values[4]) || !read(evidence, values[5]) ||
      evidence != label(Evidence::PlannedNotExecuted))
    return invalid;
  auto advice = decision(values[6]);
  if (!advice) return invalid;
  result.decision = *advice;
  return result;
}
constexpr std::uint64_t saturating_add(std::uint64_t value, std::uint64_t n) {
  const auto max = std::numeric_limits<std::uint64_t>::max();
  return value > max - n ? max : value + n;
}
}  // namespace

std::string_view label(ResponseSchema value) noexcept {
  switch (value) {
    case ResponseSchema::V1:
      return "akavion.plan-response.v1";
  }
  return {};
}
std::string_view label(Evidence value) noexcept {
  switch (value) {
    case Evidence::PlannedNotExecuted:
      return "planned_not_executed";
  }
  return {};
}
std::string_view label(RefusalReason value) noexcept {
  switch (value) {
    case RefusalReason::UnsupportedCapabilities:
      return "unsupported_capabilities";
  }
  return {};
}

std::expected<std::string, crypto::Error> request_hash(std::string_view bytes) {
  const auto digest = crypto::sha256(
      {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  if (!digest) return std::unexpected(digest.error());
  return crypto::lower_hex(*digest);
}

std::expected<CheckedResponse, Error> CheckedResponse::check(
    // Preserve Rust's request-then-response byte API; tests pin refusal order.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::string_view request_bytes, std::string_view response_bytes,
    std::uint64_t now) {
  const auto request = Request::parse(request_bytes, now);
  if (!request) return std::unexpected(request.error());
  auto response = decode(response_bytes);
  if (!response) return invalid;
  if (response->request_sha256.size() != 64 ||
      !std::ranges::all_of(response->request_sha256,
                           [](char c) {
                             return (c >= '0' && c <= '9') ||
                                    (c >= 'a' && c <= 'f');
                           }) ||
      response->request_id != request->fields().request_id)
    return std::unexpected(Error::BindingMismatch);
  const auto hash = request_hash(request_bytes);
  // A library failure is a closed invalid artifact, never a fabricated hash or
  // successful fallback. The primitive exposes its separate typed error.
  if (!hash) return invalid;
  if (response->request_sha256 != *hash)
    return std::unexpected(Error::BindingMismatch);
  const auto created = request->fields().created_at;
  if (response->issued_at < (created < 30 ? 0 : created - 30) ||
      response->issued_at > saturating_add(now, 30) ||
      response->expires_at <= response->issued_at ||
      response->expires_at > saturating_add(response->issued_at, 120) ||
      response->expires_at > saturating_add(created, 300) ||
      now >= response->expires_at)
    return std::unexpected(Error::StaleArtifact);
  if (const auto* trial = std::get_if<ProposedTrial>(&response->decision)) {
    if (trial->bundle == Bundle::Baseline ||
        std::ranges::find(request->fields().permitted_bundles, trial->bundle) ==
            request->fields().permitted_bundles.end())
      return std::unexpected(Error::UnpermittedAdvice);
  }
  return CheckedResponse(std::move(*response));
}
std::expected<CheckedResponse, Error> check_response(
    std::string_view request_bytes, std::string_view response_bytes,
    std::uint64_t now) {
  return CheckedResponse::check(request_bytes, response_bytes, now);
}
std::expected<std::string, Error> CheckedResponse::value_bytes() const {
  return serialize_value(value_);
}

std::expected<std::string, Error> serialize_value(const ResponseInputs& value) {
  if (label(value.schema).empty() || label(value.evidence).empty())
    return invalid;
  std::string advice;
  if (std::holds_alternative<Baseline>(value.decision))
    advice = R"({"kind":"baseline"})";
  else if (std::holds_alternative<NeedsMoreMeasurement>(value.decision))
    advice = R"({"kind":"needs_more_measurement"})";
  else if (const auto* trial = std::get_if<ProposedTrial>(&value.decision)) {
    if (label(trial->bundle).empty()) return invalid;
    advice = R"({"kind":"proposed_trial","bundle":")" +
             std::string(label(trial->bundle)) + R"("})";
  } else if (const auto* refusal = std::get_if<Refusal>(&value.decision)) {
    if (label(refusal->reason).empty()) return invalid;
    advice = R"({"kind":"refusal","reason":")" +
             std::string(label(refusal->reason)) + R"("})";
  } else
    return invalid;
  const response_detail::Wire wire{label(value.schema),  value.request_id,
                                   value.request_sha256, value.issued_at,
                                   value.expires_at,     label(value.evidence),
                                   {std::move(advice)}};
  std::string bytes;
  if (glz::write<write_options>(wire, bytes)) return invalid;
  // Match serde_json's lowercase control escapes without touching literal
  // backslash-u text. Escaped backslashes are skipped as complete escapes.
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    if (bytes[index] != '\\' || index + 1 >= bytes.size()) continue;
    if (bytes[index + 1] == 'u' && bytes.size() - index >= 6) {
      for (std::size_t digit = index + 2; digit < index + 6; ++digit)
        if (bytes[digit] >= 'A' && bytes[digit] <= 'F')
          bytes[digit] = static_cast<char>(bytes[digit] - 'A' + 'a');
      index += 5;
    } else
      ++index;
  }
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  return bytes;
}
}  // namespace akavion::protocol::legacy
