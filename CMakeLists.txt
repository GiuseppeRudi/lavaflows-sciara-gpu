cmake_minimum_required(VERSION 4.0)
project(Sciara_CUDA LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(sciara_cuda
    src/core/init.cpp
    src/core/core.cpp
    src/model/Sciara.cu
    src/core/io.cpp
    src/cuda/CfAMe_kernel.cu
    src/cuda/CfAMo_kernel.cu
    src/cuda/fused_copy_kernel.cu
    src/cuda/global_kernel.cu
    src/cuda/tiled_kernel.cu
    src/cuda/emitLava_kernel.cu
    src/cuda/tiledHalo_kernel.cu
    src/cuda/reduce_kernel.cu
    src/cuda/tempSolidi_kernel.cu
    src/model/vent.cu
    src/model/constant_params.cu
    src/QGIS/GISInfo.cpp
    src/utils/cal2DBuffer.cpp
    src/utils/cal2DBufferIO.cpp
    src/utils/configurationPathLib.cpp
    src/utils/util.cpp
    # profiling/profilingMain.cu
    main.cu
)

set(INPUT_CONFIG        "${CMAKE_SOURCE_DIR}/data/2006/2006_000000000000.cfg")
set(OUTPUT_CONFIG       "${CMAKE_SOURCE_DIR}/data/2006/output_2006")
set(STEPS               1000)
set(REDUCE_INTERVL      1000)
set(THICKNESS_THRESHOLD 1.0)
set(OUTPUT_FILE         "${CMAKE_SOURCE_DIR}/data/2006/output_2006_000000016000_Temperature.asc")

add_custom_target(run_cuda
    COMMAND $<TARGET_FILE:sciara_cuda>
        ${INPUT_CONFIG}
        ${OUTPUT_CONFIG}
        ${STEPS}
        ${REDUCE_INTERVL}
        ${THICKNESS_THRESHOLD}
    COMMAND md5sum ${OUTPUT_FILE}
    DEPENDS sciara_cuda
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

target_include_directories(sciara_cuda PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

set_target_properties(sciara_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# target_compile_options(sciara_cuda PRIVATE
#     $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
# )