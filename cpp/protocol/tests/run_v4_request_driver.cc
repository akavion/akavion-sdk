// Separate M2f2 driver. Existing M2a operations/default/frame cap are
// unchanged.
#include <iostream>

#include "run_v4_prerequisite_driver.h"
int main() {
  try {
    std::string frame;
    char byte{};
    while (std::cin.get(byte)) {
      if (byte == '\n') {
        std::cout << akavion::protocol::m2f3_test::reply(frame) << '\n';
        frame.clear();
      } else {
        frame += byte;
        if (frame.size() >= akavion::protocol::m2f2_test::max_frame) {
          std::cout << "invalid_artifact\n";
          return 0;
        }
      }
    }
    if (!frame.empty()) std::cout << "invalid_artifact\n";
    return std::cout ? 0 : 1;
  } catch (...) {
    std::cerr << "m2f2_v4_driver_failure\n";
    return 1;
  }
}
