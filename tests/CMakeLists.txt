# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

add_executable(
  ftrain_test
  api/common_api_test.cpp
  api/compactify_api_test.cpp
  api/compactify_numerics_test.cpp
  api/csa_compressor_bwd_api_test.cpp
  api/csa_compressor_bwd_numerics_test.cpp
  api/csa_compressor_fwd_api_test.cpp
  api/csa_compressor_fwd_numerics_test.cpp
  api/dense_attn_score_api_test.cpp
  api/dense_attn_score_numerics_test.cpp
  api/dense_attn_score_thd_api_test.cpp
  api/dense_attn_score_thd_numerics_test.cpp
  api/dense_indexer_score_api_test.cpp
  api/dense_indexer_score_numerics_test.cpp
  api/dense_indexer_score_thd_api_test.cpp
  api/dense_indexer_score_thd_numerics_test.cpp
  api/gemm_api_test.cpp
  api/gemm_numerics_test.cpp
  api/moe_api_test.cpp
  api/h_aggregate_bwd_api_test.cpp
  api/h_aggregate_bwd_numerics_test.cpp
  api/h_aggregate_fwd_api_test.cpp
  api/h_aggregate_fwd_numerics_test.cpp
  api/h_post_bda_bwd_api_test.cpp
  api/h_post_bda_bwd_numerics_test.cpp
  api/h_post_bda_fwd_api_test.cpp
  api/h_post_bda_fwd_numerics_test.cpp
  api/indexer_bwd_dense_api_test.cpp
  api/indexer_bwd_dense_numerics_test.cpp
  api/indexer_bwd_dense_thd_api_test.cpp
  api/indexer_bwd_dense_thd_numerics_test.cpp
  api/indexer_bwd_sparse_api_test.cpp
  api/indexer_bwd_sparse_numerics_test.cpp
  api/indexer_fwd_api_test.cpp
  api/indexer_fwd_numerics_test.cpp
  api/indexer_fwd_thd_api_test.cpp
  api/indexer_fwd_thd_numerics_test.cpp
  api/indexer_topk_api_test.cpp
  api/indexer_topk_numerics_test.cpp
  api/indexer_topk_thd_api_test.cpp
  api/indexer_topk_thd_numerics_test.cpp
  api/kda_api_test.cpp
  api/pattern_api_test.cpp
  api/proj_rms_bwd_api_test.cpp
  api/proj_rms_bwd_numerics_test.cpp
  api/proj_rms_compute_h_bwd_api_test.cpp
  api/proj_rms_compute_h_bwd_numerics_test.cpp
  api/proj_rms_compute_h_fwd_api_test.cpp
  api/proj_rms_compute_h_fwd_numerics_test.cpp
  api/proj_rms_fwd_api_test.cpp
  api/proj_rms_fwd_numerics_test.cpp
  api/runtime_api_test.cpp
  api/sinkhorn_bwd_api_test.cpp
  api/sinkhorn_bwd_numerics_test.cpp
  api/sinkhorn_fwd_api_test.cpp
  api/sinkhorn_fwd_numerics_test.cpp
  api/sparse_attn_bwd_api_test.cpp
  api/sparse_attn_bwd_numerics_test.cpp
  api/sparse_attn_fwd_api_test.cpp
  api/sparse_attn_fwd_numerics_test.cpp
  api/sparse_attn_fwd_indexer_api_test.cpp
  api/sparse_attn_fwd_indexer_numerics_test.cpp
  api/sparse_attn_target_api_test.cpp
  api/sparse_attn_target_numerics_test.cpp
  api/sparse_indexer_predict_api_test.cpp
  api/sparse_indexer_predict_numerics_test.cpp
  api/thd_attention_indices_api_test.cpp
  api/thd_attention_indices_numerics_test.cpp
  api/thd_compressor_compact_bwd_api_test.cpp
  api/thd_compressor_compact_bwd_numerics_test.cpp
  api/thd_compressor_compact_fwd_api_test.cpp
  api/thd_compressor_compact_fwd_numerics_test.cpp
  api/thd_compressor_rank_row_api_test.cpp
  api/thd_compressor_rank_row_numerics_test.cpp
  cache/cache_test.cpp
  engine/engine_test.cpp
  family/compactify/compactify_test.cpp
  family/csa_compressor_bwd/csa_compressor_bwd_test.cpp
  family/csa_compressor_fwd/csa_compressor_fwd_test.cpp
  family/dense_attn_score/dense_attn_score_test.cpp
  family/dense_attn_score_thd/dense_attn_score_thd_test.cpp
  family/dense_indexer_score/dense_indexer_score_test.cpp
  family/dense_indexer_score_thd/dense_indexer_score_thd_test.cpp
  family/gemm/gemm_test.cpp
  family/moe/family_test.cpp
  family/moe/session_test.cpp
  family/h_aggregate_bwd/h_aggregate_bwd_test.cpp
  family/h_aggregate_fwd/h_aggregate_fwd_test.cpp
  family/h_post_bda_bwd/h_post_bda_bwd_test.cpp
  family/h_post_bda_fwd/h_post_bda_fwd_test.cpp
  family/indexer_bwd_dense/indexer_bwd_dense_test.cpp
  family/indexer_bwd_dense_thd/indexer_bwd_dense_thd_test.cpp
  family/indexer_bwd_sparse/indexer_bwd_sparse_test.cpp
  family/indexer_fwd/indexer_fwd_test.cpp
  family/indexer_fwd_thd/indexer_fwd_thd_test.cpp
  family/indexer_topk/indexer_topk_test.cpp
  family/indexer_topk_thd/indexer_topk_thd_test.cpp
  family/proj_rms_bwd/proj_rms_bwd_test.cpp
  family/proj_rms_compute_h_bwd/proj_rms_compute_h_bwd_test.cpp
  family/proj_rms_compute_h_fwd/proj_rms_compute_h_fwd_test.cpp
  family/proj_rms_fwd/proj_rms_fwd_test.cpp
  family/sinkhorn_bwd/sinkhorn_bwd_test.cpp
  family/sinkhorn_fwd/sinkhorn_fwd_test.cpp
  family/sparse_attn_bwd/sparse_attn_bwd_test.cpp
  family/sparse_attn_fwd/sparse_attn_fwd_test.cpp
  family/sparse_attn_fwd_indexer/sparse_attn_fwd_indexer_test.cpp
  family/sparse_attn_target/sparse_attn_target_test.cpp
  family/sparse_indexer_predict/sparse_indexer_predict_test.cpp
  family/thd_attention_indices/thd_attention_indices_test.cpp
  family/thd_compressor_compact_bwd/thd_compressor_compact_bwd_test.cpp
  family/thd_compressor_compact_fwd/thd_compressor_compact_fwd_test.cpp
  family/thd_compressor_rank_row/thd_compressor_rank_row_test.cpp
  family/gdn/finder_test.cpp
  family/gdn/gdn_problem_test.cpp
  family/gdn/constraints_arch_test.cpp
  family/gdn2/gdn2_problem_test.cpp
  family/kda/kda_test.cpp
  handle/handle_test.cpp
  operation/op_definitions_test.cpp
  operation/op_schema_test.cpp
  logging_test.cpp
  error_test.cpp
  matcher_test.cpp
  ops_args_test.cpp
  pattern_test.cpp
  plan_test.cpp
  primitive_test.cpp
  primitive/hygon/compactify/int32_compactify_test.cpp
  primitive/hygon/csa_compressor_bwd/bf16_csa_compressor_bwd_test.cpp
  primitive/hygon/csa_compressor_fwd/bf16_csa_compressor_fwd_test.cpp
  primitive/hygon/dense_attn_score/bf16_dense_attn_score_test.cpp
  primitive/hygon/dense_attn_score/fp16_dense_attn_score_test.cpp
  primitive/hygon/dense_attn_score/fp32_dense_attn_score_test.cpp
  primitive/hygon/dense_attn_score/mixed_fp32_dense_attn_score_test.cpp
  primitive/hygon/dense_attn_score_thd/bf16_dense_attn_score_thd_test.cpp
  primitive/hygon/dense_attn_score_thd/fp16_dense_attn_score_thd_test.cpp
  primitive/hygon/dense_attn_score_thd/fp32_dense_attn_score_thd_test.cpp
  primitive/hygon/dense_attn_score_thd/mixed_fp32_dense_attn_score_thd_test.cpp
  primitive/hygon/dense_indexer_score/bf16_dense_indexer_score_test.cpp
  primitive/hygon/dense_indexer_score/fp16_dense_indexer_score_test.cpp
  primitive/hygon/dense_indexer_score/fp32_dense_indexer_score_test.cpp
  primitive/hygon/dense_indexer_score/mixed_fp32_dense_indexer_score_test.cpp
  primitive/hygon/dense_indexer_score_thd/bf16_dense_indexer_score_thd_test.cpp
  primitive/hygon/dense_indexer_score_thd/fp16_dense_indexer_score_thd_test.cpp
  primitive/hygon/dense_indexer_score_thd/fp32_dense_indexer_score_thd_test.cpp
  primitive/hygon/dense_indexer_score_thd/mixed_fp32_dense_indexer_score_thd_test.cpp
  primitive/hygon/gemm/fp32_gemm_test.cpp
  primitive/hygon/h_aggregate_bwd/mixed_fp32_h_aggregate_bwd_test.cpp
  primitive/hygon/h_aggregate_bwd/fp32_h_aggregate_bwd_test.cpp
  primitive/hygon/h_aggregate_fwd/mixed_fp32_h_aggregate_fwd_test.cpp
  primitive/hygon/h_aggregate_fwd/fp32_h_aggregate_fwd_test.cpp
  primitive/hygon/h_post_bda_bwd/bf16_h_post_bda_bwd_test.cpp
  primitive/hygon/h_post_bda_bwd/fp16_h_post_bda_bwd_test.cpp
  primitive/hygon/h_post_bda_bwd/fp32_h_post_bda_bwd_test.cpp
  primitive/hygon/h_post_bda_fwd/bf16_h_post_bda_fwd_test.cpp
  primitive/hygon/h_post_bda_fwd/fp16_h_post_bda_fwd_test.cpp
  primitive/hygon/h_post_bda_fwd/fp32_h_post_bda_fwd_test.cpp
  primitive/hygon/indexer_bwd_dense/bf16_indexer_bwd_dense_test.cpp
  primitive/hygon/indexer_bwd_dense/fp16_indexer_bwd_dense_test.cpp
  primitive/hygon/indexer_bwd_dense/fp32_indexer_bwd_dense_test.cpp
  primitive/hygon/indexer_bwd_dense/mixed_fp32_indexer_bwd_dense_test.cpp
  primitive/hygon/indexer_bwd_dense_thd/bf16_indexer_bwd_dense_thd_test.cpp
  primitive/hygon/indexer_bwd_dense_thd/fp16_indexer_bwd_dense_thd_test.cpp
  primitive/hygon/indexer_bwd_dense_thd/fp32_indexer_bwd_dense_thd_test.cpp
  primitive/hygon/indexer_bwd_dense_thd/mixed_fp32_indexer_bwd_dense_thd_test.cpp
  primitive/hygon/indexer_bwd_sparse/bf16_indexer_bwd_sparse_test.cpp
  primitive/hygon/indexer_bwd_sparse/fp16_indexer_bwd_sparse_test.cpp
  primitive/hygon/indexer_bwd_sparse/fp32_indexer_bwd_sparse_test.cpp
  primitive/hygon/indexer_bwd_sparse/mixed_fp32_indexer_bwd_sparse_test.cpp
  primitive/hygon/indexer_fwd/bf16_indexer_fwd_test.cpp
  primitive/hygon/indexer_fwd/fp16_indexer_fwd_test.cpp
  primitive/hygon/indexer_fwd/fp32_indexer_fwd_test.cpp
  primitive/hygon/indexer_fwd/mixed_fp32_indexer_fwd_test.cpp
  primitive/hygon/indexer_fwd_thd/bf16_indexer_fwd_thd_test.cpp
  primitive/hygon/indexer_fwd_thd/fp16_indexer_fwd_thd_test.cpp
  primitive/hygon/indexer_fwd_thd/fp32_indexer_fwd_thd_test.cpp
  primitive/hygon/indexer_fwd_thd/mixed_fp32_indexer_fwd_thd_test.cpp
  primitive/hygon/indexer_topk/fp32_indexer_topk_test.cpp
  primitive/hygon/indexer_topk_thd/fp32_indexer_topk_thd_test.cpp
  primitive/hygon/proj_rms_bwd/mixed_fp32_proj_rms_bwd_test.cpp
  primitive/hygon/proj_rms_bwd/bf16_proj_rms_bwd_test.cpp
  primitive/hygon/proj_rms_bwd/fp16_proj_rms_bwd_test.cpp
  primitive/hygon/proj_rms_bwd/fp32_proj_rms_bwd_test.cpp
  primitive/hygon/proj_rms_compute_h_bwd/mixed_fp32_proj_rms_compute_h_bwd_test.cpp
  primitive/hygon/proj_rms_compute_h_bwd/bf16_proj_rms_compute_h_bwd_test.cpp
  primitive/hygon/proj_rms_compute_h_bwd/fp16_proj_rms_compute_h_bwd_test.cpp
  primitive/hygon/proj_rms_compute_h_bwd/fp32_proj_rms_compute_h_bwd_test.cpp
  primitive/hygon/proj_rms_compute_h_fwd/mixed_fp32_proj_rms_compute_h_fwd_test.cpp
  primitive/hygon/proj_rms_compute_h_fwd/bf16_proj_rms_compute_h_fwd_test.cpp
  primitive/hygon/proj_rms_compute_h_fwd/fp16_proj_rms_compute_h_fwd_test.cpp
  primitive/hygon/proj_rms_compute_h_fwd/fp32_proj_rms_compute_h_fwd_test.cpp
  primitive/hygon/proj_rms_fwd/mixed_fp32_proj_rms_fwd_test.cpp
  primitive/hygon/proj_rms_fwd/bf16_proj_rms_fwd_test.cpp
  primitive/hygon/proj_rms_fwd/fp16_proj_rms_fwd_test.cpp
  primitive/hygon/proj_rms_fwd/fp32_proj_rms_fwd_test.cpp
  primitive/hygon/sinkhorn_bwd/bf16_sinkhorn_bwd_test.cpp
  primitive/hygon/sinkhorn_bwd/fp16_sinkhorn_bwd_test.cpp
  primitive/hygon/sinkhorn_bwd/fp32_sinkhorn_bwd_test.cpp
  primitive/hygon/sinkhorn_fwd/bf16_sinkhorn_fwd_test.cpp
  primitive/hygon/sinkhorn_fwd/fp16_sinkhorn_fwd_test.cpp
  primitive/hygon/sinkhorn_fwd/fp32_sinkhorn_fwd_test.cpp
  primitive/hygon/sparse_attn_bwd/bf16_sparse_attn_bwd_test.cpp
  primitive/hygon/sparse_attn_bwd/fp16_sparse_attn_bwd_test.cpp
  primitive/hygon/sparse_attn_bwd/fp32_sparse_attn_bwd_test.cpp
  primitive/hygon/sparse_attn_bwd/mixed_fp32_sparse_attn_bwd_test.cpp
  primitive/hygon/sparse_attn_fwd/bf16_sparse_attn_fwd_test.cpp
  primitive/hygon/sparse_attn_fwd/fp16_sparse_attn_fwd_test.cpp
  primitive/hygon/sparse_attn_fwd/fp32_sparse_attn_fwd_test.cpp
  primitive/hygon/sparse_attn_fwd/mixed_fp32_sparse_attn_fwd_test.cpp
  primitive/hygon/sparse_attn_fwd_indexer/bf16_sparse_attn_fwd_indexer_test.cpp
  primitive/hygon/sparse_attn_fwd_indexer/fp16_sparse_attn_fwd_indexer_test.cpp
  primitive/hygon/sparse_attn_fwd_indexer/fp32_sparse_attn_fwd_indexer_test.cpp
  primitive/hygon/sparse_attn_fwd_indexer/mixed_fp32_sparse_attn_fwd_indexer_test.cpp
  primitive/hygon/sparse_attn_target/bf16_sparse_attn_target_test.cpp
  primitive/hygon/sparse_attn_target/fp16_sparse_attn_target_test.cpp
  primitive/hygon/sparse_attn_target/fp32_sparse_attn_target_test.cpp
  primitive/hygon/sparse_attn_target/mixed_fp32_sparse_attn_target_test.cpp
  primitive/hygon/sparse_indexer_predict/bf16_sparse_indexer_predict_test.cpp
  primitive/hygon/sparse_indexer_predict/fp16_sparse_indexer_predict_test.cpp
  primitive/hygon/sparse_indexer_predict/fp32_sparse_indexer_predict_test.cpp
  primitive/hygon/sparse_indexer_predict/mixed_fp32_sparse_indexer_predict_test.cpp
  primitive/hygon/thd_attention_indices/int32_thd_attention_indices_test.cpp
  primitive/hygon/thd_attention_indices/int64_thd_attention_indices_test.cpp
  primitive/hygon/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd_test.cpp
  primitive/hygon/thd_compressor_compact_bwd/fp16_thd_compressor_compact_bwd_test.cpp
  primitive/hygon/thd_compressor_compact_bwd/fp32_thd_compressor_compact_bwd_test.cpp
  primitive/hygon/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd_test.cpp
  primitive/hygon/thd_compressor_compact_fwd/fp16_thd_compressor_compact_fwd_test.cpp
  primitive/hygon/thd_compressor_compact_fwd/fp32_thd_compressor_compact_fwd_test.cpp
  primitive/hygon/thd_compressor_rank_row/int32_thd_compressor_rank_row_test.cpp
  storage_view_test.cpp
  tensor_test.cpp)

if(FTRAIN_PLATFORM_HYGON_HIP)
  target_compile_options(ftrain_test PRIVATE -Wno-return-type-void-func)
  get_property(ftrain_hygon_operator_targets GLOBAL PROPERTY FTRAIN_HYGON_OPERATOR_TARGETS)
  foreach(ftrain_target IN LISTS ftrain_hygon_operator_targets)
    target_link_libraries(ftrain_test PRIVATE ${ftrain_target})
  endforeach()
  if(TARGET ftrain_gdn_gfx936 AND TARGET ftrain_gdn_four_gfx936 AND
     TARGET ftrain_gdn_bwd_gfx936)
    target_sources(ftrain_test PRIVATE
                   api/gdn_forward_numerics_test.cpp
                   api/gdn_backward_numerics_test.cpp
                   family/gdn/fused_forward_test.cpp)
  endif()
  if(TARGET ftrain_gdn2_gfx936 AND TARGET ftrain_gdn2_bwd_gfx936)
    target_sources(ftrain_test PRIVATE
                   api/gdn2_forward_numerics_test.cpp
                   api/gdn2_backward_numerics_test.cpp
                   family/gdn2/chunk_forward_test.cpp)
  endif()
  if(TARGET ftrain_gdn_gfx936 AND TARGET ftrain_gdn_four_gfx936 AND
     TARGET ftrain_gdn_bwd_gfx936 AND TARGET ftrain_gdn2_gfx936 AND
     TARGET ftrain_gdn2_bwd_gfx936)
    target_sources(ftrain_test PRIVATE api/gdn_api_test.cpp)
  endif()
  if(TARGET ftrain_gdn_gfx938 AND TARGET ftrain_gdn_bwd_gfx938)
    target_sources(ftrain_test PRIVATE
                   api/gdn_forward_numerics_gfx938_test.cpp
                   api/gdn_backward_numerics_gfx938_test.cpp
                   family/gdn/fused_forward_gfx938_test.cpp)
  endif()
  if(TARGET ftrain_gdn2_gfx938 AND TARGET ftrain_gdn2_bwd_gfx938)
    target_sources(ftrain_test PRIVATE
                   api/gdn2_forward_numerics_gfx938_test.cpp
                   api/gdn2_backward_numerics_gfx938_test.cpp
                   family/gdn2/chunk_forward_gfx938_test.cpp)
  endif()
endif()

target_link_libraries(ftrain_test PRIVATE flash_train_impl GTest::gtest_main)

add_test(NAME ftrain_test COMMAND ftrain_test)

# No GPU initialization in this fresh-process probe. Each invocation gets an
# independent read-once environment, including concurrent first-use tests.
add_executable(ftrain_logging_probe logging_probe.cpp)
target_link_libraries(ftrain_logging_probe PRIVATE flash_train_impl)
if(FTRAIN_PLATFORM_HYGON_HIP)
  # flash_train_impl alone does not link: its operator host wrappers call
  # symbols that only the operator targets define.
  get_property(ftrain_hygon_operator_targets GLOBAL PROPERTY FTRAIN_HYGON_OPERATOR_TARGETS)
  foreach(ftrain_target IN LISTS ftrain_hygon_operator_targets)
    target_link_libraries(ftrain_logging_probe PRIVATE ${ftrain_target})
  endforeach()
endif()
target_compile_definitions(ftrain_test PRIVATE
  FTRAIN_LOGGING_PROBE_PATH="$<TARGET_FILE:ftrain_logging_probe>")
add_dependencies(ftrain_test ftrain_logging_probe)
set_tests_properties(ftrain_test PROPERTIES RESOURCE_LOCK ftrain_hip_devices)

option(FTRAIN_TEST_MOE_MULTIRANK "Register eight-device MoE numerical correctness tests" OFF)
if(FTRAIN_TEST_MOE_MULTIRANK AND NOT FTRAIN_ENABLE_MOE)
  message(FATAL_ERROR "FTRAIN_TEST_MOE_MULTIRANK requires FTRAIN_ENABLE_MOE")
endif()

if(FTRAIN_TEST_MOE_MULTIRANK)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
else()
  find_package(Python3 QUIET COMPONENTS Interpreter)
endif()
if(Python3_Interpreter_FOUND)
  add_test(NAME ftrain_moe_launcher
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/support/run_multirank_test.py")
  set_tests_properties(ftrain_moe_launcher PROPERTIES LABELS "moe;unit" TIMEOUT 30)
endif()

if(FTRAIN_ENABLE_MOE)
  target_sources(ftrain_test PRIVATE api/moe_numerics_test.cpp primitive/hygon/moe/assets_test.cpp)
  target_include_directories(ftrain_test PRIVATE "${PROJECT_SOURCE_DIR}/src/primitive/hygon/moe/include")
  target_compile_definitions(ftrain_test PRIVATE
                            "FTRAIN_MOE_TEST_CODE_OBJECT_DIR=\"${PROJECT_BINARY_DIR}/src/primitive/hygon/moe/code_objects/gfx936\"")
  add_executable(ftrain_moe_environment_test primitive/hygon/moe/default_environment_test.cpp)
  target_include_directories(ftrain_moe_environment_test PRIVATE "${PROJECT_SOURCE_DIR}/src/primitive/hygon/moe")
  target_link_libraries(ftrain_moe_environment_test PRIVATE GTest::gtest_main)
  target_link_options(ftrain_moe_environment_test PRIVATE "LINKER:--wrap=setenv")
  add_test(NAME ftrain_moe_environment COMMAND ftrain_moe_environment_test)
  set_tests_properties(ftrain_moe_environment PROPERTIES LABELS "moe;unit" TIMEOUT 30)
  add_executable(ftrain_moe_perf moe/moe_perf.hip)
  target_link_libraries(ftrain_moe_perf PRIVATE flash_train ${CMAKE_DL_LIBS})
  add_test(NAME ftrain_moe_no_torch
           COMMAND ${CMAKE_COMMAND} -DLIBRARY=$<TARGET_FILE:flash_train>
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/moe/check_no_torch.cmake")
  set_tests_properties(ftrain_moe_no_torch PROPERTIES LABELS "moe;dependency")
  if(FTRAIN_TEST_MOE_MULTIRANK)
    foreach(route IN ITEMS ag_nn_a2a ag_nn_ring ag_nn_ring_chunk ag_nt_a2a ag_nt_a2a_chunk
                           ag_nt_ring_chunk ag_nt_a2a_chunk_32k ag_nt_ring_chunk_32k rs_nn rs_nt)
      if(route MATCHES "^ag_")
        set(kind ag)
      else()
        set(kind rs)
      endif()
      add_test(NAME "ftrain_moe_numerics_${route}"
               COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/support/run_multirank.py"
                       $<TARGET_FILE:ftrain_test> "${kind}" "${route}"
                       "${CMAKE_CURRENT_BINARY_DIR}/moe-numerics/${route}" --world-size 8 --timeout 180 --gtest)
      set_tests_properties("ftrain_moe_numerics_${route}" PROPERTIES
                           LABELS "moe;multirank;numerics" PROCESSORS 8
                           RESOURCE_LOCK ftrain_hip_devices TIMEOUT 200 SKIP_RETURN_CODE 77)
    endforeach()
  endif()
endif()
