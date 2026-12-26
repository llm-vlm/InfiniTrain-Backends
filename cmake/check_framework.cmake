if(NOT EXISTS "${INFINITRAIN_SOURCE_DIR}/infini_train/include/core/privateuse1_backend.h")
  message(FATAL_ERROR
    "The selected InfiniTrain source lacks the PrivateUse1 extension API. "
    "Use the pinned framework via scripts/bootstrap_infinitrain.sh.")
endif()

if(NOT INFINITRAIN_STRICT_PIN)
  file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/../third_party/InfiniTrain.version" _pin LIMIT_COUNT 1)
  find_package(Git QUIET)
  if(Git_FOUND AND EXISTS "${INFINITRAIN_SOURCE_DIR}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
      WORKING_DIRECTORY "${INFINITRAIN_SOURCE_DIR}"
      OUTPUT_VARIABLE _head OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _rev_result)
    execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --ignore-submodules=all
      WORKING_DIRECTORY "${INFINITRAIN_SOURCE_DIR}"
      OUTPUT_VARIABLE _dirty RESULT_VARIABLE _status_result)
    if(_rev_result OR _status_result OR NOT _head STREQUAL _pin OR _dirty)
      message(WARNING "Developing against InfiniTrain at '${_head}' with a different or modified tree. "
        "The tested revision is ${_pin}. Use INFINITRAIN_STRICT_PIN=ON for release validation.")
    endif()
  else()
    message(STATUS "InfiniTrain revision unverified in development mode. Tested revision: ${_pin}")
  endif()
  return()
endif()

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_pinned_infinitrain.py"
    "${INFINITRAIN_SOURCE_DIR}"
  RESULT_VARIABLE _infinitrain_pin_result
  OUTPUT_VARIABLE _infinitrain_pin_output
  ERROR_VARIABLE _infinitrain_pin_error)
if(NOT _infinitrain_pin_result EQUAL 0)
  message(FATAL_ERROR "The selected InfiniTrain does not match the fixed framework pin.\n${_infinitrain_pin_output}${_infinitrain_pin_error}")
endif()
string(STRIP "${_infinitrain_pin_output}" _infinitrain_pin_output)
message(STATUS "${_infinitrain_pin_output}")

set(_framework_dependencies eigen gflags glog)
if(BUILD_TEST)
  list(APPEND _framework_dependencies googletest)
endif()
foreach(_dep IN LISTS _framework_dependencies)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_bundled_dependency.py"
      "${INFINITRAIN_SOURCE_DIR}" "${_dep}"
    RESULT_VARIABLE _dep_result
    OUTPUT_VARIABLE _dep_output
    ERROR_VARIABLE _dep_error)
  if(NOT _dep_result EQUAL 0)
    message(FATAL_ERROR "Could not verify ${_dep}.\n${_dep_output}${_dep_error}")
  endif()
  string(STRIP "${_dep_output}" _dep_output)
  message(STATUS "${_dep_output}")
endforeach()
