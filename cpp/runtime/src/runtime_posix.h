#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>

namespace akavion::runtime::detail {
template <class Operation>
int retry_interrupted(Operation operation) {
  int result;
  do {
    result = operation();
  } while (result == -1 && errno == EINTR);
  return result;
}
struct NativeSync {
  static int sync(int fd) { return ::fsync(fd); }
#ifdef __APPLE__
  static int full_sync(int fd) { return ::fcntl(fd, F_FULLFSYNC); }
#endif
};
// Rust std::fs::File::sync_all: Apple requires the drive barrier. A failed
// F_FULLFSYNC has no weaker fsync fallback. The template permits isolated
// deterministic EINTR/error tests without modifying process-wide syscalls.
template <class Calls = NativeSync>
int sync_all(int fd) {
#ifdef __APPLE__
  return retry_interrupted([fd] { return Calls::full_sync(fd); });
#else
  return retry_interrupted([fd] { return Calls::sync(fd); });
#endif
}
}  // namespace akavion::runtime::detail
