// Private M2f4 codec additions; no changes to M2f2/M2f3 codec definitions.
#pragma once
#include "akavion/protocol/run_v4_admission.h"
#include "run_v4_request_json.h"
namespace akavion::protocol::m2f2::detail {
template <>
struct Enum<run_v4::RunSchemaV4> {
  static constexpr std::array values{run_v4::RunSchemaV4::V4};
};
template <>
struct Enum<run_v4::BenefitV4> {
  static constexpr std::array values{run_v4::BenefitV4::NotForecast};
};
template <>
struct Enum<run::Assurance> {
  static constexpr std::array values{run::Assurance::OrdinaryLocalGuards};
};
template <>
struct Record<run_v4::ResponseV4> {
  using T = run_v4::ResponseV4;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"request_sha256", &T::request_sha256},
                 Field{"issued_at", &T::issued_at},
                 Field{"expires_at", &T::expires_at},
                 Field{"composition", &T::composition},
                 Field{"reason", &T::reason},
                 Field{"benefit", &T::benefit},
                 Field{"activation_upper_us", &T::activation_upper_us},
                 Field{"assurance", &T::assurance},
                 Field{"semantics", &T::semantics},
                 Field{"validation", &T::validation}};
};
template <>
struct Record<run_v4::RunAuditV4> {
  using T = run_v4::RunAuditV4;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"applied", &T::applied},
                 Field{"config_sha256", &T::config_sha256},
                 Field{"profile_sha256", &T::profile_sha256},
                 Field{"policy_permissions_and_numerics",
                       &T::policy_permissions_and_numerics},
                 Field{"run_intent_and_evidence_bounds",
                       &T::run_intent_and_evidence_bounds},
                 Field{"qualification_sha256", &T::qualification_sha256},
                 Field{"assumptions", &T::assumptions},
                 Field{"limits", &T::limits}};
};
}  // namespace akavion::protocol::m2f2::detail
