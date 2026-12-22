#include "akavion/protocol/uuid.h"

#include <algorithm>
#include <cstddef>

namespace akavion::protocol {

std::expected<UuidV4, Error> UuidV4::parse(std::string_view value) {
  if (value.size() != 36) return std::unexpected(Error::InvalidArtifact);
  for (std::size_t index = 0; index < value.size(); ++index) {
    const char byte = value[index];
    bool valid = false;
    switch (index) {
      case 8:
      case 13:
      case 18:
      case 23:
        valid = byte == '-';
        break;
      case 14:
        valid = byte == '4';
        break;
      case 19:
        valid = byte == '8' || byte == '9' || byte == 'a' || byte == 'b';
        break;
      default:
        valid = (byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'f');
    }
    if (!valid) return std::unexpected(Error::InvalidArtifact);
  }
  std::array<char, 36> storage{};
  std::ranges::copy(value, storage.begin());
  return UuidV4(storage);
}

}  // namespace akavion::protocol
