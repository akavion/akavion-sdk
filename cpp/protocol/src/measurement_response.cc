#include "akavion/protocol/measurement_response.h"

#include <algorithm>
#include <stdexcept>

#include "assessment_check_internal.h"
namespace akavion::protocol::assessment::measurement {
namespace d = assessment_check_detail;
const ScreenKind& Screen::slot(Bundle b) const {
  switch (b) {
    case Bundle::RescoreFusion:
      return rescore_fusion;
    case Bundle::RowPacking:
      return row_packing;
    case Bundle::Composed:
      return composed;
  }
  throw std::invalid_argument("invalid measurement bundle");
}
std::expected<void, Error> check(
    const Envelope& envelope, const Measurement& m,
    std::span<const qualification::Summary> reports, bool refused) {
  try {
    for (auto b : all_bundles) {
      const auto& s = m.screen.slot(b);
      if (refused) {
        d::require(d::is<ScreenKind::NotAssessed>(s));
        continue;
      }
      if (envelope.permission(b) != Permission::Permitted) {
        d::require(d::is<ScreenKind::NotRequested>(s));
        continue;
      }
      if (std::ranges::any_of(reports, [&](const auto& r) {
            return r.contract.bundle == qualification(b);
          })) {
        d::require(d::is<ScreenKind::EvidencePresent>(s));
        continue;
      }
      if (auto c = std::get_if<ScreenKind::Contradicted>(&s.value)) {
        d::require(c->contradiction != ProfileContradiction::MultiProcess);
        d::require(b != Bundle::RescoreFusion || !d::packing(c->contradiction));
      } else
        d::require(d::is<ScreenKind::NoObservedContradiction>(s));
    }
    if (refused) {
      d::require(m.proposal ==
                 Proposal{Proposal::None{NoneReason::InputRefused}});
      return {};
    }
    const auto screened = [](const ScreenKind& s) {
      return d::is<ScreenKind::Contradicted>(s) ||
             d::is<ScreenKind::NoObservedContradiction>(s);
    };
    for (auto b : all_bundles) {
      const auto& s = m.screen.slot(b);
      if (auto c = std::get_if<ScreenKind::Contradicted>(&s.value);
          c && !d::packing(c->contradiction)) {
        for (auto other : all_bundles)
          if (screened(m.screen.slot(other)))
            d::require(m.screen.slot(other) == s);
        break;
      }
    }
    if (screened(m.screen.row_packing) && screened(m.screen.composed))
      d::require(m.screen.row_packing == m.screen.composed);
    std::optional<Bundle> first;
    for (auto b : all_bundles)
      if (d::is<ScreenKind::NoObservedContradiction>(m.screen.slot(b))) {
        first = b;
        break;
      }
    if (auto p = std::get_if<Proposal::Qualify>(&m.proposal.value))
      d::require(first == p->bundle);
    else
      d::require(m.proposal == Proposal{Proposal::None{
                                   NoneReason::NoEligibleMeasurement}} &&
                 !first);
    return {};
  } catch (const d::Failure& failure) {
    return std::unexpected(failure.error);
  }
}
}  // namespace akavion::protocol::assessment::measurement
