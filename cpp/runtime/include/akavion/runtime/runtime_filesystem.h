#pragma once
#include <filesystem>

#include "akavion/runtime/runtime_admission.h"

namespace akavion::runtime {
// Actual POSIX effects. Paths must be native UTF-8 without embedded NUL.
// Like R, the final directory is checked with lstat; ancestors are not pinned.
class PosixAdmissionStorage final : public AdmissionStorage {
 public:
  Result<void> private_dir(std::string_view path) override;
  Result<void> mkdir_private(std::string_view path) override;
  Result<void> create_private(std::string_view path,
                              std::string_view bytes) override;
  Result<void> publish_terminal(std::string_view path,
                                std::string_view bytes) override;
};
namespace filesystem {
[[nodiscard]] Result<void> private_dir(const std::filesystem::path&);
[[nodiscard]] Result<void> new_private(const std::filesystem::path&);
[[nodiscard]] Result<void> mkdir_private(const std::filesystem::path&);
[[nodiscard]] Result<void> sync_dir(const std::filesystem::path&);
// Exclusive 0600, write-all, Rust sync_all (F_FULLFSYNC on Apple).
// Admission/outbox additionally sync parent; terminal records sync only the
// file.
[[nodiscard]] Result<void> create_private(const std::filesystem::path&,
                                          std::string_view, bool sync_parent);
}  // namespace filesystem
}  // namespace akavion::runtime
