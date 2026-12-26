add_library(dcu_fm9gv_model STATIC
  fm9gv/checkpoint_loader.cc
  fm9gv/model.cc
  fm9gv/multimodal_model.cc
  fm9gv/ops.cc
  fm9gv/resampler.cc
  fm9gv/resampler_ops.cc
  fm9gv/vision_encoder.cc
  fm9gv/nncompat/causal_self_attention.cc
  fm9gv/nncompat/mlp.cc
  fm9gv/nncompat/transformer.cc
  fm9gv/nncompat/utils.cc
  "${INFINITRAIN_SOURCE_DIR}/example/common/utils.cc")
target_include_directories(dcu_fm9gv_model PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/fm9gv"
  "${INFINITRAIN_SOURCE_DIR}")
target_link_libraries(dcu_fm9gv_model PUBLIC InfiniTrain::Backend::DCUExecutable)

function(add_dcu_fm9gv_driver target_name output_name)
  add_executable(${target_name} ${ARGN})
  target_link_libraries(${target_name} PRIVATE dcu_fm9gv_model)
  set_target_properties(${target_name} PROPERTIES
    OUTPUT_NAME ${output_name}
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endfunction()

add_dcu_fm9gv_driver(dcu_fm9gv_multimodal_alignment fm9gv_multimodal_alignment
  fm9gv/multimodal_alignment.cc)

if(NOT INFINITRAIN_BACKENDS_BUILD_EXAMPLES)
  return()
endif()

add_dcu_fm9gv_driver(dcu_fm9gv fm9gv
  fm9gv/main.cc
  "${INFINITRAIN_SOURCE_DIR}/example/common/tiny_shakespeare_dataset.cc"
  "${INFINITRAIN_SOURCE_DIR}/example/common/tokenizer.cc")

function(add_dcu_upstream_example target_name output_name model_name)
  set(_model_dir "${INFINITRAIN_SOURCE_DIR}/example/${model_name}")
  set(_main "${_model_dir}/main.cc")
  if(model_name STREQUAL "mixtral")
    set(_main "${CMAKE_CURRENT_SOURCE_DIR}/mixtral/main.cc")
  endif()
  set(_sources
    "${_main}"
    "${_model_dir}/checkpoint_loader.cc"
    "${INFINITRAIN_SOURCE_DIR}/example/common/tiny_shakespeare_dataset.cc"
    "${INFINITRAIN_SOURCE_DIR}/example/common/utils.cc")

  if(model_name STREQUAL "gpt2" OR model_name STREQUAL "llama3")
    list(APPEND _sources
      "${INFINITRAIN_SOURCE_DIR}/example/common/tokenizer.cc")
  endif()

  add_executable(${target_name} ${_sources})
  target_include_directories(${target_name} PRIVATE "${INFINITRAIN_SOURCE_DIR}")
  target_compile_definitions(${target_name} PRIVATE
    "INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER=\"infini_train_dcu/backend.h\""
    "INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR=infini_train::dcu::RegisterBackend")
  target_link_libraries(${target_name} PRIVATE InfiniTrain::Backend::DCUExecutable)
  set_target_properties(${target_name} PROPERTIES
    OUTPUT_NAME ${output_name}
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endfunction()

add_dcu_upstream_example(dcu_gpt2 gpt2 gpt2)
add_dcu_upstream_example(dcu_llama3 llama3 llama3)
add_dcu_upstream_example(dcu_mixtral mixtral mixtral)
