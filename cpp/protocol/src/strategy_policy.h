// Private narrow contract shared by V3 config validation and V4 packet parsing.
#pragma once
#include "akavion/protocol/strategy_config.h"
namespace akavion::protocol::m2e2::detail {
[[nodiscard]] std::expected<void, Error> validate_composition_policy(
    strategy::Composition composition, const assessment::Policy& policy);
}  // namespace akavion::protocol::m2e2::detail
