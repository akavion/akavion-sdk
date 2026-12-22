# Additive M4 control milestone. No replacement of the sequence foundation.
target_sources(akavion_cpp_runtime PRIVATE
  src/runtime_rules.cc src/runtime_session.cc src/runtime_admission.cc
  src/runtime_json_validation.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_runtime_session_fault_test tests/runtime_session_fault_test.cc)
  target_link_libraries(akavion_cpp_runtime_session_fault_test PRIVATE akavion_cpp_runtime)
  add_test(NAME cpp.runtime.control_fault COMMAND akavion_cpp_runtime_session_fault_test "${PROJECT_SOURCE_DIR}")
  add_executable(akavion_cpp_runtime_control_test tests/runtime_control_test.cc)
  target_link_libraries(akavion_cpp_runtime_control_test PRIVATE akavion_cpp_runtime)
  add_test(NAME cpp.runtime.control COMMAND akavion_cpp_runtime_control_test)
  add_executable(akavion_cpp_runtime_control_driver tests/runtime_control_driver.cc)
  target_include_directories(akavion_cpp_runtime_control_driver PRIVATE src)
  target_link_libraries(akavion_cpp_runtime_control_driver PRIVATE akavion_cpp_runtime glaze::glaze)
endif()

# M5 local production OS custody; no private product dependency.
target_sources(akavion_cpp_runtime PRIVATE
  src/runtime_filesystem.cc src/runtime_outbox.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_runtime_m5_test tests/runtime_outbox_os_test.cc)
  target_link_libraries(akavion_cpp_runtime_m5_test PRIVATE akavion_cpp_runtime)
  target_include_directories(akavion_cpp_runtime_m5_test PRIVATE src)
  add_test(NAME cpp.runtime.m5 COMMAND akavion_cpp_runtime_m5_test "${PROJECT_SOURCE_DIR}")
  set_tests_properties(cpp.runtime.m5 PROPERTIES TIMEOUT 45)
  add_executable(akavion_cpp_runtime_m5_driver tests/runtime_outbox_driver.cc)
  target_include_directories(akavion_cpp_runtime_m5_driver PRIVATE src)
  target_link_libraries(akavion_cpp_runtime_m5_driver PRIVATE akavion_cpp_runtime glaze::glaze)
endif()
