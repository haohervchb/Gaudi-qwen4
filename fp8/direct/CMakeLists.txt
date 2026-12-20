# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(qwen4_fp8_direct LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

set(FP8_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(RUNTIME_DIR "${FP8_ROOT_DIR}/runtime")

set(HABANA_INC_DIRS
    /usr/include/habanalabs
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs)
set(HABANA_LIB_DIR /usr/lib/habanalabs)

add_compile_definitions(QWEN4_FP8_DEFAULT_ROOT="${FP8_ROOT_DIR}")

# ---- 1. Standalone Core Direct-SCAL Runtime (1-GPU -> zero HCCL/libhcl!) ----
add_library(qwen4_direct_rt STATIC
    "${RUNTIME_DIR}/direct_runtime.cpp"
    "${RUNTIME_DIR}/ep4w_loader.cpp")
target_include_directories(qwen4_direct_rt PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${RUNTIME_DIR}")
target_include_directories(qwen4_direct_rt SYSTEM PUBLIC /usr/include/habanalabs)
target_include_directories(qwen4_direct_rt SYSTEM PRIVATE
    "${RUNTIME_DIR}/third_party"
    ${HABANA_INC_DIRS})
target_link_directories(qwen4_direct_rt PUBLIC "${HABANA_LIB_DIR}")
target_link_libraries(qwen4_direct_rt PUBLIC
    Synapse
    scal
    hl-thunk
    Threads::Threads)
target_link_options(qwen4_direct_rt PUBLIC "-Wl,-rpath,${HABANA_LIB_DIR}")
target_compile_options(qwen4_direct_rt PRIVATE -Wall -Wextra -O3)

# ---- 2. Unified Qwen4-35B-A3B-FP8 1-GPU Direct-SCAL Engine Library ----
add_library(qwen4_model_lib STATIC
    qwen4_weights.cpp
    qwen4_ple_host.cpp
    qwen4_sampling.cpp
    qwen4_kv_store.cpp
    qwen4_dflash2.cpp
    qwen4_model.cpp
    qwen4_model_prefill.cpp)
target_link_libraries(qwen4_model_lib PUBLIC qwen4_direct_rt)
target_compile_options(qwen4_model_lib PRIVATE -O3 -march=native -Wall -Wextra)

# ---- 3. CPU-Only Unit Tests (zero Synapse / GPU link!) ----
add_executable(test_qwen4_sram_cpu test_qwen4_sram_cpu.cpp)
target_compile_options(test_qwen4_sram_cpu PRIVATE -Wall -Wextra -O2)

add_executable(test_ple_host_cpu
    test_ple_host_cpu.cpp
    qwen4_ple_host.cpp)
target_link_libraries(test_ple_host_cpu PRIVATE Threads::Threads)
target_compile_options(test_ple_host_cpu PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(test_sampling_cpu
    test_sampling_cpu.cpp
    qwen4_sampling.cpp)
target_link_libraries(test_sampling_cpu PRIVATE Threads::Threads)
target_compile_options(test_sampling_cpu PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(test_kv_store_cpu
    test_kv_store_cpu.cpp
    qwen4_kv_store.cpp)
target_link_libraries(test_kv_store_cpu PRIVATE Threads::Threads)
target_compile_options(test_kv_store_cpu PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(test_qwen4_serve_sched_cpu
    test_qwen4_serve_sched_cpu.cpp
    qwen4_sampling.cpp)
target_link_libraries(test_qwen4_serve_sched_cpu PRIVATE Threads::Threads)
target_compile_options(test_qwen4_serve_sched_cpu PRIVATE -O3 -march=native -Wall -Wextra)

# ---- 4. CPU-Only Synapse MME Hardware Descriptor Dumpers (10 suites) ----
foreach(dumper
    dump_qwen4_mme_descs
    dump_df_mme_descs
    dump_opt_mme_descs
    dump_opt_idx_mme_descs
    dump_qsa_ug_mme_descs
    dump_pf_v2_mme_descs
    dump_pf_v4_b_mme
    dump_pf_v5_gdn_mme
    dump_pf_v5_moe_mme
    dump_pf_v5_qsa_mme)
  add_executable(${dumper} "${dumper}.cpp")
  target_link_libraries(${dumper} PRIVATE qwen4_direct_rt)
  target_compile_options(${dumper} PRIVATE -Wall -Wextra -O2)
endforeach()

# ---- 5. Canonical End-to-End Engine & Production Unix-Socket Server ----
add_executable(test_e2e_40l test_e2e_40l.cpp)
target_link_libraries(test_e2e_40l PRIVATE qwen4_model_lib)
target_compile_options(test_e2e_40l PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(test_batch_decode test_batch_decode.cpp)
target_link_libraries(test_batch_decode PRIVATE qwen4_model_lib)
target_compile_options(test_batch_decode PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(qwen4_serve qwen4_serve.cpp)
target_link_libraries(qwen4_serve PRIVATE qwen4_model_lib)
target_compile_options(qwen4_serve PRIVATE -O3 -march=native -Wall -Wextra)
