#pragma once
#include "akavion/protocol/assessment_response_types.h"
namespace akavion::protocol::assessment::measurement {
struct ScreenKind {
  struct NotAssessed {
    bool operator==(const NotAssessed&) const = default;
  };
  struct NotRequested {
    bool operator==(const NotRequested&) const = default;
  };
  struct EvidencePresent {
    bool operator==(const EvidencePresent&) const = default;
  };
  struct Contradicted {
    ProfileContradiction contradiction{};
    bool operator==(const Contradicted&) const = default;
  };
  struct NoObservedContradiction {
    bool operator==(const NoObservedContradiction&) const = default;
  };
  using Value = std::variant<NotAssessed, NotRequested, EvidencePresent,
                             Contradicted, NoObservedContradiction>;
  Value value{};
  bool operator==(const ScreenKind&) const = default;
};
struct Proposal {
  struct Qualify {
    Bundle bundle{};
    bool operator==(const Qualify&) const = default;
  };
  struct None {
    NoneReason reason{};
    bool operator==(const None&) const = default;
  };
  using Value = std::variant<Qualify, None>;
  // Explicit aggregate construction avoids querying the nested alternative's
  // default-constructor trait before Proposal is complete (libstdc++/Clang).
  Value value{Qualify{Bundle{}}};
  bool operator==(const Proposal&) const = default;
};
struct Screen {
  // Borrows this screen until assignment/move/destruction. A forged C++
  // Bundle has no Rust counterpart and throws std::invalid_argument.
  [[nodiscard]] const ScreenKind& slot(Bundle) const;
  ScreenKind rescore_fusion{};
  ScreenKind row_packing{};
  ScreenKind composed{};
  bool operator==(const Screen&) const = default;
};
struct Measurement {
  Authority authority{};
  Screen screen{};
  Proposal proposal{};
  bool operator==(const Measurement&) const = default;
};
}  // namespace akavion::protocol::assessment::measurement
