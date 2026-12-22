#include "akavion/runtime/runtime_filesystem.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <limits>

#include "runtime_posix.h"

namespace akavion::runtime {
namespace {
class Fd {
 public:
  explicit Fd(int fd) : fd_(fd) {}
  ~Fd() {
    if (fd_ >= 0) ::close(fd_);
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  int get() const { return fd_; }

 private:
  int fd_;
};
bool valid(const std::filesystem::path& path) {
  return path.native().find('\0') == std::string::npos;
}
}  // namespace
namespace filesystem {
Result<void> private_dir(const std::filesystem::path& path) {
  struct stat st{};
  if (!valid(path) || ::lstat(path.c_str(), &st) != 0 || !path.is_absolute() ||
      !S_ISDIR(st.st_mode) || (st.st_mode & 0077) != 0)
    return fail("run_dir_not_private");
  return {};
}
Result<void> new_private(const std::filesystem::path& path) {
  if (!valid(path) || ::mkdir(path.c_str(), 0700) != 0)
    return fail("run_dir_not_fresh");
  return {};
}
Result<void> sync_dir(const std::filesystem::path& path) {
  if (!valid(path)) return fail("pilot_io");
  const Fd fd(detail::retry_interrupted(
      [&] { return ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }));
  if (fd.get() < 0 || detail::sync_all(fd.get()) != 0) return fail("pilot_io");
  return {};
}
Result<void> mkdir_private(const std::filesystem::path& path) {
  if (new_private(path)) {
    if (path.parent_path().empty()) return fail("pilot_io");
    auto synced = sync_dir(path.parent_path());
    if (!synced) return synced;
  }
  return private_dir(path);
}
Result<void> create_private(const std::filesystem::path& path,
                            std::string_view bytes, bool sync_parent) {
  if (!valid(path)) return fail("pilot_io");
  const Fd fd(detail::retry_interrupted([&] {
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  }));
  if (fd.get() < 0) return fail("pilot_io");
  while (!bytes.empty()) {
    const auto size =
        std::min(bytes.size(),
                 static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
    const auto n = ::write(fd.get(), bytes.data(), size);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return fail("pilot_io");
    bytes.remove_prefix(static_cast<std::size_t>(n));
  }
  if (detail::sync_all(fd.get()) != 0) return fail("pilot_io");
  if (!sync_parent) return {};
  if (path.parent_path().empty()) return fail("pilot_io");
  return sync_dir(path.parent_path());
}
}  // namespace filesystem
Result<void> PosixAdmissionStorage::private_dir(std::string_view path) {
  return filesystem::private_dir(std::filesystem::path(path));
}
Result<void> PosixAdmissionStorage::mkdir_private(std::string_view path) {
  return filesystem::mkdir_private(std::filesystem::path(path));
}
Result<void> PosixAdmissionStorage::create_private(std::string_view path,
                                                   std::string_view bytes) {
  return filesystem::create_private(std::filesystem::path(path), bytes, true);
}
Result<void> PosixAdmissionStorage::publish_terminal(std::string_view path,
                                                     std::string_view bytes) {
  return filesystem::create_private(std::filesystem::path(path), bytes, false);
}
}  // namespace akavion::runtime
