#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

#include "akavion/protocol/calibration.h"
#include "akavion/protocol/uuid.h"

namespace {
using akavion::protocol::UuidV4;
using namespace akavion::protocol::calibration;

static_assert(!std::is_default_constructible_v<UuidV4>);
static_assert(!std::is_default_constructible_v<SessionExport>);
static_assert(!std::is_aggregate_v<UuidV4>);
static_assert(!std::is_aggregate_v<SessionExport>);
// Value-layout properties, not protection against representation forgery.
static_assert(std::is_trivially_copyable_v<UuidV4>);
static_assert(std::is_trivially_copyable_v<SessionExport>);

int failures = 0;
auto parse_exact(std::string_view bytes) {
  const auto storage = std::make_unique_for_overwrite<char[]>(bytes.size());
  std::ranges::copy(bytes, storage.get());
  return SessionExport::parse({storage.get(), bytes.size()});
}

void check(bool passed, const char* label) {
  if (!passed) {
    std::cerr << "m2a_test: " << label << '\n';
    ++failures;
  }
}

void golden(const std::string& path, Tally tally) {
  std::ifstream input(path, std::ios::binary);
  const std::string bytes{std::istreambuf_iterator<char>(input), {}};
  check(!bytes.empty(), "golden file readable");
  auto export_ =
      SessionExport::create("00112233445566778899aabbccddeeff", tally);
  check(export_.has_value(), "golden constructor");
  if (!export_) return;
  check(export_->to_bytes() == bytes, "independent golden bytes");
  check(parse_exact(bytes) == export_, "independent golden parse");
  const auto moved = *export_;
  check(export_->to_bytes() == moved.to_bytes(), "fixed-storage value copy");
  auto copy = moved.kind(RunKind::ProfileRun);
  copy.succeeded = std::numeric_limits<std::uint64_t>::max();
  check(moved.kind(RunKind::ProfileRun) == tally.profile_run,
        "kind returns copy");
  check(copy.succeeded != moved.kind(RunKind::ProfileRun).succeeded,
        "copy mutation isolated");
  for (std::size_t end = 0; end < bytes.size(); ++end) {
    check(!parse_exact(std::string_view(bytes).substr(0, end)),
          "prefix refusal");
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) return 2;
    if (std::string_view(argv[1]) == "--invalid-kind") {
      const auto snapshot =
          SessionExport::create("00112233445566778899aabbccddeeff", {});
      if (!snapshot) return 2;
      // Negative test: an invalid enum must abort.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      static_cast<void>(snapshot->kind(static_cast<RunKind>(2)));
      return 3;  // The invalid enum must terminate, never return empty facts.
    }
    const auto uuid = UuidV4::parse("01234567-89ab-4def-8123-456789abcdef");
    check(uuid.has_value(), "uuid validation");
    check(!UuidV4::parse("01234567-89ab-5def-8123-456789abcdef"),
          "uuid version refusal");
    auto empty = SessionExport::create("00112233445566778899aabbccddeeff", {});
    check(empty && empty->reserved() == 0 &&
              empty->coverage() == Coverage::AllRegisteredTerminal,
          "empty vacuous coverage");
    Tally sample;
    sample.profile_run = {3, 1, 1, 1, 0, 1, 1, 5'250'000};
    sample.qualify_run = {2, 2, 0, 0, 1, 0, 0, 9'000'123};
    sample.unknown_reservation_missing = 1;
    golden(std::string(argv[1]) + "/calibration-session.synthetic.v1.json",
           sample);
    Tally distinct;
    distinct.profile_run = {1, 2, 3, 4, 5, 6, 2, 13'104};
    distinct.qualify_run = {7, 8, 9, 10, 11, 12, 3, 43'617};
    distinct.unknown_reservation_missing = 13;
    distinct.damaged = 14;
    golden(std::string(argv[1]) +
               "/calibration-session.distinct.synthetic.v1.json",
           distinct);
    return failures == 0 ? 0 : 1;
  } catch (...) {
    std::cerr << "m2a_test_failure\n";
    return 1;
  }
}
