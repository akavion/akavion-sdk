#include "akavion/protocol/measurement.h"

#include <limits>

#include "historical_json.h"
namespace akavion::protocol::assessment::measurement {
namespace d = historical_detail;
qualification::Bundle qualification(Bundle value) {
  switch (value) {
    case Bundle::RescoreFusion:
      return qualification::Bundle::RescoreFusion;
    case Bundle::RowPacking:
      return qualification::Bundle::RowPacking;
    case Bundle::Composed:
      return qualification::Bundle::Composed;
  }
  return static_cast<qualification::Bundle>(255);
}
Permission Envelope::permission(Bundle value) const {
  switch (value) {
    case Bundle::RescoreFusion:
      return rescore_fusion;
    case Bundle::RowPacking:
      return row_packing;
    case Bundle::Composed:
      return composed;
  }
  return static_cast<Permission>(255);
}
std::expected<qualification::Contract, Error> contract(const Envelope& e,
                                                       Bundle bundle,
                                                       LocalTerms local) {
  if (e.timing_pairs < 3 || e.timing_pairs > 8 || label(bundle).empty())
    return d::invalid;
  qualification::Contract c{qualification::ContractSchema::V2,
                            qualification(bundle),
                            bundle != Bundle::RescoreFusion,
                            e.numerics,
                            e.timing_pairs,
                            e.warmup_steps,
                            e.window_steps,
                            local.factory_reexecution,
                            local.max_private_bytes,
                            e.retain_private_replay};
  if (!c.validate()) return d::invalid;
  auto bytes = qualification::serialize_value(c);
  if (!bytes) return d::invalid;
  bytes->push_back('\n');
  return qualification::Contract::parse(*bytes);
}
std::expected<Envelope, Error> Envelope::parse(std::string_view bytes) {
  auto e = d::decode<Envelope>(bytes, max_envelope_bytes);
  if (!e) return d::invalid;
  for (auto b : all_bundles)
    if (!contract(
            *e, b,
            {1ULL << 20, qualification::FactoryReexecution::Acknowledged}))
      return d::invalid;
  return e;
}
std::expected<Envelope, Error> decode_envelope(std::string_view bytes) {
  return d::decode<Envelope>(bytes, 131072);
}
std::expected<std::string, Error> serialize_value(const Envelope& e) {
  return d::serialize(e);
}
std::expected<void, Error> Envelope::validate(const Policy& policy) const {
  if (!policy.validate()) return d::invalid;
  const auto& n = policy.numerics;
  const auto method = numerics.method;
  const auto allowed = method == qualification::Method::Bitwise ? n.bitwise
                       : method == qualification::Method::DeterministicReplay
                           ? n.deterministic_replay
                           : n.native_floor;
  if ((rescore_fusion != Permission::Permitted &&
       row_packing != Permission::Permitted &&
       composed != Permission::Permitted) ||
      timing_pairs < 3 || timing_pairs > 8 ||
      timing_pairs < policy.min_timing_pairs ||
      allowed != Permission::Permitted)
    return d::invalid;
  if (method != qualification::Method::Bitwise &&
      (!numerics.floor_factor_milli || !n.max_floor_factor_milli ||
       *numerics.floor_factor_milli > *n.max_floor_factor_milli ||
       !numerics.allowance_ppb || !n.max_allowance_ppb ||
       *numerics.allowance_ppb > *n.max_allowance_ppb))
    return d::invalid;
  const std::array permissions{policy.rescore_fusion, policy.row_packing,
                               policy.composed};
  for (std::size_t i = 0; i < all_bundles.size(); ++i)
    if (permission(all_bundles[i]) == Permission::Permitted &&
        (permissions[i] != Permission::Permitted ||
         !contract(
             *this, all_bundles[i],
             {1ULL << 20, qualification::FactoryReexecution::Acknowledged})))
      return d::invalid;
  if (!d::representable(*this)) return d::invalid;
  return {};
}
std::expected<void, Error> Envelope::validate_horizon(
    std::uint64_t horizon) const {
  if (warmup_steps > std::numeric_limits<std::uint64_t>::max() - window_steps ||
      warmup_steps + window_steps >= horizon)
    return d::invalid;
  return {};
}
std::expected<PlannedWork, Error> planned_work(
    const qualification::Contract& c) {
  constexpr auto max = std::numeric_limits<std::uint64_t>::max();
  if (!c.validate() || c.bundle == qualification::Bundle::ControlsOnly ||
      c.timing_pairs > (max - 7) / 2)
    return d::invalid;
  const auto workers = c.timing_pairs * 2 + 7;
  if (c.warmup_steps > max - c.window_steps) return d::invalid;
  const auto steps = c.warmup_steps + c.window_steps;
  if (steps > max / workers) return d::invalid;
  return PlannedWork{workers, workers, steps * workers};
}
}  // namespace akavion::protocol::assessment::measurement
