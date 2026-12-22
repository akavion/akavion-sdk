#pragma once

#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/execution.h"

namespace akavion::protocol::execution::profile_link_detail {
// Private fixed-path observations for profile linking and supervised manifest
// correspondence, NOT a generic JSON DOM or public ABI. Missing/non-string
// values are equivalent only at observed string paths. Exact native-object
// equality additionally observes all decoded member names.
struct RecordObservation {
  std::optional<std::string> factory_sha256;
  std::optional<NativeBinding> native;
};
struct LocalBindings {
  std::optional<std::string> candidate_sha256;
  std::optional<std::string> profile_id;
  std::optional<std::string> schema, runtime_version, status, factory_sha256;
  std::optional<std::string> artifact_sha256, build_identity, abi;
  std::optional<NativeBinding> native;
  std::optional<RecordObservation> record;
  // Only used to recognize exact NativeBinding Value equality (extra keys
  // matter). Duplicate decoded known keys overwrite whole prior values.
  bool native_keys_only{true};
  std::uint8_t native_keys{};
};
// Full validation precedes successful return, including discarded subtrees,
// overwritten values and first-key RawValue embedded-document substitutions.
// Exact decimal finiteness uses pinned serde lexical rounding as a trust
// premise.
[[nodiscard]] std::expected<LocalBindings, Error> parse_local(
    std::string_view bytes);
}  // namespace akavion::protocol::execution::profile_link_detail
