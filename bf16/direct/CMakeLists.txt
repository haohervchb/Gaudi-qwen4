cmake_minimum_required(VERSION 3.16)
project(qwen4_bf16_direct LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(BF16_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(RUNTIME_DIR "${BF16_ROOT}/runtime")
set(THIRD_PARTY_DIR "${RUNTIME_DIR}/third_party")

set(HABANA_INC_DIRS
    /usr/include/habanalabs
    /usr/include/drm
    /usr/include/libdrm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs)
set(HABANA_LIB_DIR /usr/lib/habanalabs)

find_path(SYNAPSE_INCLUDE_DIR synapse_api.h
    PATHS /usr/include/habanalabs /opt/habanalabs/include)
find_library(SYNAPSE_LIB Synapse
    PATHS /usr/lib/habanalabs /opt/habanalabs/lib /usr/local/lib)
find_library(SCAL_LIB scal
    PATHS /usr/lib/habanalabs /opt/habanalabs/lib /usr/local/lib)
find_library(HLTHUNK_LIB hl-thunk
    PATHS /usr/lib/habanalabs /opt/habanalabs/lib /usr/local/lib)

if (NOT SYNAPSE_INCLUDE_DIR OR NOT SYNAPSE_LIB OR NOT SCAL_LIB OR NOT HLTHUNK_LIB)
    message(FATAL_ERROR "Gaudi2 SynapseAI SDK (synapse_api.h, libSynapse, libscal, libhl-thunk) not found.")
endif()

find_package(OpenMP QUIET)
find_package(Threads REQUIRED)

add_compile_definitions(QWEN4_BF16_DEFAULT_ROOT="${BF16_ROOT}")

# Core standalone Gaudi2 Direct-SCAL runtime & EP4W0001 mmap loader
add_library(qwen4_direct_rt STATIC
    "${RUNTIME_DIR}/direct_runtime.cpp"
    "${RUNTIME_DIR}/ep4w_loader.cpp")
target_include_directories(qwen4_direct_rt PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${RUNTIME_DIR}")
target_include_directories(qwen4_direct_rt SYSTEM PUBLIC
    "${SYNAPSE_INCLUDE_DIR}")
target_include_directories(qwen4_direct_rt SYSTEM PRIVATE
    "${THIRD_PARTY_DIR}"
    "${THIRD_PARTY_DIR}/gaudi2_direct/hcl"
    "${THIRD_PARTY_DIR}/gaudi2_direct/synapseai-core"
    ${HABANA_INC_DIRS})
target_link_directories(qwen4_direct_rt PUBLIC "${HABANA_LIB_DIR}")
target_link_libraries(qwen4_direct_rt PUBLIC
    "${SYNAPSE_LIB}" "${SCAL_LIB}" "${HLTHUNK_LIB}" Threads::Threads dl)
target_link_options(qwen4_direct_rt PUBLIC "-Wl,-rpath,${HABANA_LIB_DIR}")
if (OpenMP_CXX_FOUND)
    target_link_libraries(qwen4_direct_rt PUBLIC OpenMP::OpenMP_CXX)
endif()
target_compile_options(qwen4_direct_rt PRIVATE -O3 -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter)

# Qwen4-35B-A3B Pure-BF16 Model & DFlash2 Drafter libraries
add_library(qwen4_model STATIC qwen4_model.cpp)
target_link_libraries(qwen4_model PUBLIC qwen4_direct_rt)
target_compile_options(qwen4_model PRIVATE -O3 -march=native -Wall -Wextra -Wno-unused-parameter)

add_library(dflash2_drafter STATIC dflash2_drafter.cpp)
target_link_libraries(dflash2_drafter PUBLIC qwen4_direct_rt)
target_compile_options(dflash2_drafter PRIVATE -O3 -march=native -Wall -Wextra -Wno-unused-parameter)

# Production serving daemon (full 512K context + C=64 continuous batching)
add_executable(qwen4_serve qwen4_serve.cpp)
target_link_libraries(qwen4_serve PRIVATE qwen4_model dflash2_drafter)
target_compile_options(qwen4_serve PRIVATE -O3 -march=native -Wall -Wextra -Wno-unused-parameter)

# CPU-only Synapse MME hardware descriptor dumpers (Wave 5 complete set, 0 GPU touched!)
set(MME_DUMPERS
    dump_qwen4_mme_descs:dump_qwen4_mme_descs.cpp
    dump_dflash2_mme_descs:dump_dflash2_mme_descs.cpp
    dump_gdnv3_mme_descs:dump_gdnv3_mme_descs.cpp
    dump_gdnv2_mme_descs:dumpers/dump_gdnv2_mme_descs.cpp
    dump_qsapf_mme_descs:dumpers/dump_qsapf_mme_descs.cpp
    dump_qsapf_v2_mme_descs:dumpers/dump_qsapf_v2_mme_descs.cpp
    dump_qsascore_v2_descs:dumpers/dump_qsascore_v2_descs.cpp
    dump_qsa500k_mme:dumpers/dump_qsa500k_mme.cpp
    dump_df2_opt_descs:dumpers/dump_df2_opt_descs.cpp
    dump_df2_asym_lm:dumpers/dump_df2_asym_lm.cpp
    dump_df2_2048:dumpers/dump_df2_2048.cpp
    dump_df2_batch_mme:dumpers/dump_df2_batch_mme.cpp
    dump_df2_batch_bgemm:dumpers/dump_df2_batch_bgemm.cpp
    dump_df2_c64_mme:dumpers/dump_df2_c64_mme.cpp
    dump_df2_wave4_mme:dumpers/dump_df2_wave4_mme.cpp
)
foreach(entry ${MME_DUMPERS})
    string(REPLACE ":" ";" pair "${entry}")
    list(GET pair 0 tgt)
    list(GET pair 1 src)
    add_executable(${tgt} "${src}")
    target_link_libraries(${tgt} PRIVATE qwen4_direct_rt)
    target_compile_options(${tgt} PRIVATE -O2 -Wall -Wno-unused-parameter)
endforeach()
