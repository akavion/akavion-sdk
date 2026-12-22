#include "assessment_response_driver.h"

#include <iostream>
int main() {
  namespace t = akavion::protocol::assessment_response_test;
  try {
    for (;;) {
      std::string frame;
      char c{};
      bool complete = false;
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
    std::cerr << "assessment_response_driver_failure\n";
    return 2;
  }
}
