option(INFINITRAIN_DCU_WITH_RCCL "Enable RCCL distributed collectives" OFF)
option(INFINITRAIN_DCU_BUILD_MODEL_TESTS "Build the FM9GV integration tests" OFF)
if(INFINITRAIN_DCU_BUILD_MODEL_TESTS AND NOT BUILD_TEST)
  message(FATAL_ERROR "INFINITRAIN_DCU_BUILD_MODEL_TESTS requires BUILD_TEST=ON")
endif()

include(CheckCXXSourceCompiles)
check_cxx_source_compiles(
  "#include <format>\n#include <string>\nint main() { return std::format(\"{}\", 1).empty(); }"
  DCU_HAS_CXX20_FORMAT)
if(NOT DCU_HAS_CXX20_FORMAT)
  message(FATAL_ERROR
    "The DCU compiler's C++ standard library must implement C++20 <format>. "
    "Select a compatible DTK host toolchain (for libstdc++, GCC 13 or newer). "
    "The experimental branch's incomplete std::format shadow header is not required or used.")
endif()

function(_dcu_find_header variable header)
  find_path(${variable} NAMES "${header}" PATHS "${_DCU_PATH_REAL}/include" ${ARGN}
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  _dcu_require_sdk_file("${variable}" "${${variable}}/${header}")
endfunction()

function(_dcu_find_library variable component)
  find_library(${variable} NAMES ${ARGN}
    PATHS "${_DCU_PATH_REAL}/lib" "${_DCU_PATH_REAL}/lib64"
          "${_DCU_PATH_REAL}/${component}/lib" "${_DCU_PATH_REAL}/${component}/lib64"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  _dcu_require_sdk_file("${variable}" "${${variable}}")
endfunction()

_dcu_find_header(DCU_HIP_INCLUDE_DIR hip/hip_runtime.h "${_DCU_PATH_REAL}/hip/include")
_dcu_find_header(DCU_BLAS_INCLUDE_DIR hipblas/hipblas.h "${_DCU_PATH_REAL}/hipblas/include")
_dcu_find_header(DCU_HIPCUB_INCLUDE_DIR hipcub/hipcub.hpp "${_DCU_PATH_REAL}/hipcub/include")
_dcu_find_library(DCU_RUNTIME_LIBRARY hip amdhip64 hip_hcc)
_dcu_find_library(DCU_BLAS_LIBRARY hipblas hipblas)

file(GLOB DCU_DEVICE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.hip")
set_source_files_properties(${DCU_DEVICE_SOURCES} PROPERTIES
  LANGUAGE CXX COMPILE_OPTIONS "-x;hip")
set(DCU_BACKEND_SOURCES
  src/backend.cc
  src/runtime/dcu_guard_impl.cc
  src/runtime/dcu_runtime_common.cc
  src/kernels/common/gemm.cc
  ${DCU_DEVICE_SOURCES})
if(INFINITRAIN_DCU_WITH_RCCL)
  _dcu_find_header(DCU_RCCL_INCLUDE_DIR rccl.h "${_DCU_PATH_REAL}/rccl/include" PATH_SUFFIXES rccl)
  _dcu_find_library(DCU_RCCL_LIBRARY rccl rccl)
  list(APPEND DCU_BACKEND_SOURCES src/ccl/rccl_common.cc src/ccl/rccl_impl.cc)
endif()

add_library(infini_train_backend_dcu STATIC ${DCU_BACKEND_SOURCES})
add_library(InfiniTrain::Backend::DCU ALIAS infini_train_backend_dcu)
target_include_directories(infini_train_backend_dcu
  PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${INFINITRAIN_SOURCE_DIR}"
    "${DCU_HIP_INCLUDE_DIR}" "${DCU_BLAS_INCLUDE_DIR}" "${DCU_HIPCUB_INCLUDE_DIR}")
target_link_libraries(infini_train_backend_dcu PUBLIC
  InfiniTrain::infini_train "${DCU_RUNTIME_LIBRARY}" "${DCU_BLAS_LIBRARY}")
foreach(_arch IN LISTS DCU_ARCH)
  target_compile_options(infini_train_backend_dcu PRIVATE "--offload-arch=${_arch}")
  target_link_options(infini_train_backend_dcu INTERFACE "--offload-arch=${_arch}")
endforeach()
if(INFINITRAIN_DCU_WITH_RCCL)
  target_compile_definitions(infini_train_backend_dcu PRIVATE USE_RCCL=1)
  target_include_directories(infini_train_backend_dcu PRIVATE "${DCU_RCCL_INCLUDE_DIR}")
  target_link_libraries(infini_train_backend_dcu PUBLIC "${DCU_RCCL_LIBRARY}")
endif()

add_library(infini_train_backend_dcu_executable INTERFACE)
add_library(InfiniTrain::Backend::DCUExecutable ALIAS infini_train_backend_dcu_executable)
target_link_libraries(infini_train_backend_dcu_executable INTERFACE
  "-Wl,--start-group" "-Wl,--whole-archive"
  infini_train infini_train_cpu_kernels infini_train_backend_dcu
  "-Wl,--no-whole-archive" "-Wl,--end-group")

if(INFINITRAIN_BACKENDS_BUILD_EXAMPLES OR INFINITRAIN_DCU_BUILD_MODEL_TESTS)
  add_subdirectory(examples)
endif()
if(BUILD_TEST)
  if(NOT COMMAND infini_train_add_privateuse1_test_suites)
    message(FATAL_ERROR "InfiniTrain must provide the PrivateUse1 test suites. Use the pinned revision.")
  endif()
  block(SCOPE_FOR VARIABLES)
    set(PROJECT_SOURCE_DIR "${INFINITRAIN_SOURCE_DIR}")
    infini_train_add_privateuse1_test_suites(
      BACKEND_NAME dcu DEVICE_INDEX 0
      LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
      BACKEND_HEADER "infini_train_dcu/backend.h"
      BACKEND_REGISTRAR infini_train::dcu::RegisterBackend
      TEST_TIMEOUT 300 RUN_SERIAL)
    if(TEST test_checkpoint_dcu)
      set(INFINITRAIN_DCU_CHECKPOINT_TMPDIR "/tmp" CACHE PATH
        "Local scratch directory for checkpoint tests when the build uses NFS")
      set_property(TEST test_checkpoint_dcu APPEND PROPERTY ENVIRONMENT_MODIFICATION
        "TMPDIR=set:${INFINITRAIN_DCU_CHECKPOINT_TMPDIR}")
    endif()
    add_subdirectory(tests)
  endblock()
endif()
