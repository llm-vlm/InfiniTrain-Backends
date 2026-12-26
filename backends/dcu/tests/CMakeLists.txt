function(add_dcu_test target_name source)
  infini_train_add_test(
    TEST_NAME ${target_name}
    SOURCES ${source}
    TEST_MAIN_TARGET infini_train_test_main_dcu
    LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
    LABELS dcu accelerator hardware
    TEST_TIMEOUT 120
    BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK
    ${ARGN})
  target_include_directories(${target_name} PRIVATE "${INFINITRAIN_SOURCE_DIR}")
endfunction()

add_dcu_test(test_cast_alignment_dcu test_cast_alignment.cc)
add_dcu_test(test_exact_gelu_dcu test_exact_gelu.cc)
add_dcu_test(test_comm_dcu test_comm.cc TEST_FILTER "-DcuCommMultiDevice.*")
add_dcu_test(test_topk_nonfinite_dcu tinymixtral_topk_regression.cc)
add_dcu_test(test_pageable_d2h_dcu test_pageable_d2h.cc)
add_dcu_test(test_layernorm_mixed_dcu test_layernorm_mixed.cc)
add_dcu_test(test_indexing_dcu test_indexing.cc)
add_dcu_test(test_kernel_contracts_dcu test_kernel_contracts.cpp)

add_executable(test_sha256_dcu test_sha256.cc)
target_include_directories(test_sha256_dcu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../examples")
add_test(NAME test_sha256_dcu COMMAND test_sha256_dcu)
set_tests_properties(test_sha256_dcu PROPERTIES LABELS "dcu;cpu" TIMEOUT 30)

if(INFINITRAIN_DCU_WITH_RCCL)
  add_test(NAME test_comm_multigpu_dcu
    COMMAND $<TARGET_FILE:test_comm_dcu> --gtest_filter=DcuCommMultiDevice.*)
  set_tests_properties(test_comm_multigpu_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware;multigpu" TIMEOUT 120 RUN_SERIAL TRUE)
  find_package(Threads REQUIRED)
  add_executable(test_rccl_dcu test_rccl.cc)
  target_include_directories(test_rccl_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")
  target_link_libraries(test_rccl_dcu PRIVATE
    InfiniTrain::Backend::DCUExecutable Threads::Threads)
  add_test(NAME test_rccl_dcu COMMAND test_rccl_dcu)
  set_tests_properties(test_rccl_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware;multigpu;rccl"
    TIMEOUT 300 RUN_SERIAL TRUE)
  find_program(DCU_TEST_BASH_EXECUTABLE NAMES bash REQUIRED)
  add_test(NAME test_rccl_multiprocess_dcu
    COMMAND "${DCU_TEST_BASH_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/run_rccl_multiprocess.sh" "$<TARGET_FILE:test_rccl_dcu>")
  set_tests_properties(test_rccl_multiprocess_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware;multigpu;rccl;multiprocess"
    TIMEOUT 300 RUN_SERIAL TRUE)
  option(INFINITRAIN_DCU_TEST_EIGHT_RANKS "Register tests requiring eight visible DCUs" OFF)
  if(INFINITRAIN_DCU_TEST_EIGHT_RANKS)
    add_test(NAME test_rccl_eight_rank_dcu COMMAND $<TARGET_FILE:test_rccl_dcu>)
    set_tests_properties(test_rccl_eight_rank_dcu PROPERTIES
      LABELS "dcu;accelerator;hardware;multigpu;rccl;eight_rank"
      ENVIRONMENT "DCU_TEST_RANKS=8" TIMEOUT 360 RUN_SERIAL TRUE)
    add_test(NAME test_rccl_eight_rank_multiprocess_dcu
      COMMAND "${DCU_TEST_BASH_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/run_rccl_multiprocess.sh" "$<TARGET_FILE:test_rccl_dcu>" 8)
    set_tests_properties(test_rccl_eight_rank_multiprocess_dcu PROPERTIES
      LABELS "dcu;accelerator;hardware;multigpu;rccl;eight_rank;multiprocess"
      TIMEOUT 300 RUN_SERIAL TRUE)
  endif()
endif()

if(INFINITRAIN_DCU_BUILD_MODEL_TESTS)
  infini_train_add_test(
    TEST_NAME test_fm9gv_freeze_dcu
    SOURCES test_fm9gv_freeze.cc
    TEST_MAIN_TARGET infini_train_test_main_dcu
    LINK_LIBRARIES dcu_fm9gv_model
    LABELS dcu accelerator hardware model
    TEST_TIMEOUT 120
    BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)

  find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
  add_test(NAME test_fm9gv_sample_dcu
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_fm9gv_sample.py"
            $<TARGET_FILE:dcu_fm9gv_multimodal_alignment>)
  set_tests_properties(test_fm9gv_sample_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware;model" TIMEOUT 180 RUN_SERIAL TRUE)
endif()
