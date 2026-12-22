#pragma once

#include <expected>
#include <string_view>

#include "akavion/protocol/uuid.h"

namespace akavion::protocol::execution {
// Historical correspondence slice; full component acceptance remains open.
// Historical optional-tool consistency check, not execution authority.
// Inputs borrow stable caller bytes for this synchronous call only; they may
// alias but must not be concurrently mutated. Nothing is retained or modified.
// Local JSON has no product byte cap or object-root requirement. Both profiles
// use the existing v1 ProfileSummary::parse contract (including its 8192 cap).
// Parse local completely, candidate, then public; hash original candidate
// bytes; normalize only the three parent accounting locations; compare all
// owned facts. Expected crypto failure maps to InvalidArtifact; ordinary
// allocation exceptions may propagate. No noexcept or Rust-OOM equivalence is
// promised.
[[nodiscard]] std::expected<void, Error> check_profile_link(
    std::string_view local, std::string_view candidate,
    std::string_view public_profile);
}  // namespace akavion::protocol::execution
