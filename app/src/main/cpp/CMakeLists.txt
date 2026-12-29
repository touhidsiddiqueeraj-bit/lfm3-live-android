cmake_minimum_required(VERSION 3.22.1)
project(lfm3_voice LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

# Release optimizations for modern arm64-v8a Android devices (no fast-math to keep quantized accuracy exact)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG -fvisibility=hidden -ffunction-sections -fdata-sections -fno-semantic-interposition -fomit-frame-pointer")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -DNDEBUG -fvisibility=hidden -ffunction-sections -fdata-sections -fno-semantic-interposition -fomit-frame-pointer")

# Build llama.cpp leanly as static libraries linked directly into liblfm3_voice.so
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)

# ARMv8.2-a + dotprod + fp16 works broadly across Android 12+ arm64 phones (no i8mm/bf16 SIGILL),
# while ARM KleidiAI compiles its own runtime-dispatched dotprod + i8mm + sve_i8mm microkernels.
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE) # Use explicit GGML pinned threadpools instead of libomp contention
set(GGML_CPU_REPACK ON CACHE BOOL "" FORCE)
set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_VULKAN_SHADERC_SHARED OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)

# Android NDK r27 ships Vulkan 1.3.275 C headers without vulkan.hpp.
# Fetch matching Khronos Vulkan-Headers + Vulkan-Hpp (header-only) so ggml-vulkan compiles
# cleanly while dynamically linking the universal Android libvulkan.so loader.
if (GGML_VULKAN)
    include(FetchContent)
    if (POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(
        vulkan_headers
        URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.4.341.tar.gz
        SOURCE_SUBDIR unused
    )
    FetchContent_Declare(
        vulkan_hpp
        URL https://github.com/KhronosGroup/Vulkan-Hpp/archive/refs/tags/v1.4.341.tar.gz
        SOURCE_SUBDIR unused
    )
    FetchContent_MakeAvailable(vulkan_headers vulkan_hpp)

    set(AYA_VK_INCLUDE_DIR "${CMAKE_BINARY_DIR}/vulkan-include")
    file(REMOVE_RECURSE "${AYA_VK_INCLUDE_DIR}")
    file(MAKE_DIRECTORY "${AYA_VK_INCLUDE_DIR}/vulkan" "${AYA_VK_INCLUDE_DIR}/vk_video")
    file(COPY "${vulkan_headers_SOURCE_DIR}/include/vulkan/" DESTINATION "${AYA_VK_INCLUDE_DIR}/vulkan")
    file(COPY "${vulkan_headers_SOURCE_DIR}/include/vk_video/" DESTINATION "${AYA_VK_INCLUDE_DIR}/vk_video")
    file(GLOB AYA_VK_HPP_FILES "${vulkan_hpp_SOURCE_DIR}/vulkan/*.hpp")
    file(COPY ${AYA_VK_HPP_FILES} DESTINATION "${AYA_VK_INCLUDE_DIR}/vulkan")

    find_library(AYA_VULKAN_LIB vulkan REQUIRED)
    set(Vulkan_INCLUDE_DIR "${AYA_VK_INCLUDE_DIR}" CACHE PATH "" FORCE)
    set(Vulkan_INCLUDE_DIRS "${AYA_VK_INCLUDE_DIR}" CACHE PATH "" FORCE)
    set(Vulkan_LIBRARY "${AYA_VULKAN_LIB}" CACHE FILEPATH "" FORCE)
    set(Vulkan_LIBRARIES "${AYA_VULKAN_LIB}" CACHE FILEPATH "" FORCE)
    set(Vulkan_FOUND TRUE CACHE BOOL "" FORCE)
    find_program(AYA_GLSLC glslc
        HINTS "${ANDROID_NDK}/shader-tools/linux-x86_64"
              "${ANDROID_NDK}/shader-tools/darwin-x86_64"
              "${ANDROID_NDK}/shader-tools/windows-x86_64"
    )
    if (AYA_GLSLC)
        set(Vulkan_GLSLC_EXECUTABLE "${AYA_GLSLC}" CACHE FILEPATH "" FORCE)
    endif()
    message(STATUS "Aya Vulkan backend enabled: inc=${AYA_VK_INCLUDE_DIR} lib=${AYA_VULKAN_LIB} glslc=${AYA_GLSLC}")
endif()

set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp")

add_subdirectory(${LLAMA_DIR} ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

# mtmd is normally added via tools/CMakeLists.txt; add it directly without pulling server/cli/common
if (NOT TARGET mtmd)
    add_subdirectory(${LLAMA_DIR}/tools/mtmd ${CMAKE_BINARY_DIR}/mtmd EXCLUDE_FROM_ALL)
endif()

add_library(lfm3_voice SHARED
    lfm3_engine.cpp
    jni_bridge.cpp
)

target_include_directories(lfm3_voice PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include
    ${LLAMA_DIR}/tools/mtmd
)

target_compile_options(lfm3_voice PRIVATE
    -O3
    -march=armv8.2-a+dotprod+fp16
    -fno-semantic-interposition
    -fomit-frame-pointer
    -Wall
    -Wextra
    -Wno-unused-parameter
)

target_link_options(lfm3_voice PRIVATE
    -Wl,--gc-sections
    -Wl,--exclude-libs,ALL
    -Wl,-z,max-page-size=16384
)

find_library(LOG_LIB log)
find_library(ANDROID_LIB android)

target_link_libraries(lfm3_voice PRIVATE
    mtmd
    llama
    ggml
    ${LOG_LIB}
    ${ANDROID_LIB}
)
