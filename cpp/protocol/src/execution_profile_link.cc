#include "akavion/protocol/execution_profile_link.h"

#include <cstdint>
#include <span>

#include "akavion/protocol/crypto.h"
#include "akavion/protocol/profile.h"
#include "execution_profile_link_local.h"

namespace akavion::protocol::execution {
// Preserve the assigned Rust correspondence API parameter order and types.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, Error> check_profile_link(std::string_view local,
                                              std::string_view candidate,
                                              std::string_view public_profile) {
  auto bindings = profile_link_detail::parse_local(local);
  if (!bindings) return std::unexpected(bindings.error());
  auto child = profile::ProfileSummary::parse(candidate);
  if (!child) return std::unexpected(child.error());
  auto parent = profile::ProfileSummary::parse(public_profile);
  if (!parent) return std::unexpected(parent.error());

  const auto digest = crypto::sha256(
      std::span{reinterpret_cast<const std::uint8_t*>(candidate.data()),
                candidate.size()});
  if (!digest) return std::unexpected(Error::InvalidArtifact);
  const auto text = crypto::lower_hex(*digest);
  if (!text) return std::unexpected(Error::InvalidArtifact);
  if (!bindings->candidate_sha256 || *bindings->candidate_sha256 != *text ||
      !bindings->profile_id || *bindings->profile_id != parent->profile_id)
    return std::unexpected(Error::BindingMismatch);

  child->lifecycle.child_wall_us = parent->lifecycle.child_wall_us;
  child->lifecycle.cleanup = parent->lifecycle.cleanup;
  child->timing.setup.unattributed_launch_us =
      parent->timing.setup.unattributed_launch_us;
  // Restricted reachable-domain equivalence only: no validation/serializer or
  // decoder cap after normalization. See
  // docs/compatibility.md.
  if (*child != *parent) return std::unexpected(Error::BindingMismatch);
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)
}  // namespace akavion::protocol::execution
