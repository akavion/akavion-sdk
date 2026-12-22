// Pure, deterministic CPU fuzz target. Independent parity is checked separately
// by the Rust-oracle corpus; these properties exercise ownership and parsing.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "akavion/protocol/calibration.h"
#include "akavion/protocol/uuid.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  try {
    // Bound work even when replayed outside the campaign's max_len setting.
    if (size > akavion::protocol::calibration::MAX_EXPORT_BYTES + 1) return 0;
    // Keep the fuzzer's exact allocation/redzone instead of hiding a small
    // overread inside std::string capacity or small-string storage.
    const auto bytes =
        size == 0 ? std::string_view{}
                  : std::string_view(reinterpret_cast<const char*>(data), size);
    const auto uuid = akavion::protocol::UuidV4::parse(bytes);
    if (uuid && uuid->as_str() != bytes) std::abort();
    const auto export_ =
        akavion::protocol::calibration::SessionExport::parse(bytes);
    if (export_) {
      const auto canonical = export_->to_bytes();
      if (!canonical || *canonical != bytes) std::abort();
      const auto copy =
          akavion::protocol::calibration::SessionExport::parse(*canonical);
      if (copy != export_) std::abort();
    }
    return 0;
  } catch (...) {
    // No exception crosses the libFuzzer C boundary; no raw-input diagnostics.
    std::abort();
  }
}
