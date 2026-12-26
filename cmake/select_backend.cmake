set(INFINITRAIN_BACKEND "" CACHE STRING
  "Accelerator provider to build from backends/<provider>")
if(INFINITRAIN_BACKEND STREQUAL "")
  message(FATAL_ERROR
    "INFINITRAIN_BACKEND is required. Configure with "
    "-DINFINITRAIN_BACKEND=<provider>.")
endif()
string(TOLOWER "${INFINITRAIN_BACKEND}" INFINITRAIN_BACKEND)
if(NOT INFINITRAIN_BACKEND MATCHES "^[a-z0-9_]+$")
  message(FATAL_ERROR
    "INFINITRAIN_BACKEND must name a directory under backends/: "
    "${INFINITRAIN_BACKEND}")
endif()

if(INFINITRAIN_BACKEND STREQUAL "hygon")
  set(INFINITRAIN_BACKEND "dcu")
endif()
if(DEFINED INFINITRAIN_CONFIGURED_BACKEND AND
   NOT INFINITRAIN_CONFIGURED_BACKEND STREQUAL INFINITRAIN_BACKEND)
  message(FATAL_ERROR
    "This build directory already selects '${INFINITRAIN_CONFIGURED_BACKEND}'. "
    "Use a fresh build directory for '${INFINITRAIN_BACKEND}'.")
endif()

set(INFINITRAIN_BACKEND_DIR
  "${CMAKE_CURRENT_LIST_DIR}/../backends/${INFINITRAIN_BACKEND}")
cmake_path(NORMAL_PATH INFINITRAIN_BACKEND_DIR)
set(INFINITRAIN_BACKEND_PRE_PROJECT
  "${INFINITRAIN_BACKEND_DIR}/cmake/pre_project.cmake")
if(NOT EXISTS "${INFINITRAIN_BACKEND_PRE_PROJECT}")
  message(FATAL_ERROR
    "Unknown or incomplete InfiniTrain backend '${INFINITRAIN_BACKEND}': "
    "${INFINITRAIN_BACKEND_PRE_PROJECT} was not found.")
endif()
