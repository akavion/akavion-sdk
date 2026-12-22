#include "execution_records_driver.h"

#include <exception>
#include <iostream>
int main() {
  namespace t = akavion::protocol::m2g2_test;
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
      const auto result = t::reply(frame);
      if (result)
        std::cout << *result << '\n';
      else
        std::cout << akavion::protocol::error_label(result.error()) << '\n';
    }
  } catch (const std::exception&) {
    std::cerr << "m2g2_execution_records_driver_failure\n";
    return 2;
  } catch (...) {
    std::cerr << "m2g2_execution_records_driver_failure\n";
    return 2;
  }
}
