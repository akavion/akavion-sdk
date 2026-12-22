execute_process(COMMAND "${CMAKE_COMMAND}" -S "${FIXTURE}" -B "${OUTPUT_DIR}"
  "-DLATE_PRIVATE=${LATE_PRIVATE}"
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(status EQUAL 0 OR NOT "${output}${error}" MATCHES "Customer dependency boundary rejects: akavion_cpp_private_planning")
  message(FATAL_ERROR "Expected private dependency refusal, got ${status}: ${output}${error}")
endif()
