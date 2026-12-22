#include "execution_readers_driver.h"

#include <exception>
#include <iostream>
int main() {
  namespace t = akavion::protocol::m2g3_test;
  try {
    for (;;) {
      std::string frame;
      bool complete = false;
      char c{};
      while (frame.size() <= t::max_frame && std::cin.get(c)) {
        frame += c;
        if (c == '\n') {
          complete = true;
          break;
        }
      }
      if (frame.empty()) break;
      if (!complete || frame.size() > t::max_frame) {
        std::cout << "invalid_artifact\n";
        break;
      }
      frame.pop_back();
      std::cout << t::reply(frame) << '\n';
    }
  } catch (...) {
    std::cerr << "m2g3_execution_readers_driver_failure\n";
    return 2;
  }
}
