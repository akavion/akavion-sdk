execute_process(COMMAND "${DRIVER}" --invalid-kind
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
if(NOT "${status}" MATCHES "[Aa]bort")
  message(FATAL_ERROR "Invalid RunKind must abort, got ${status}: ${output}${error}")
endif()
