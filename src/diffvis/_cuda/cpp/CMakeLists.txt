cmake_minimum_required(VERSION 3.18)
project(diffvis_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
  set(CMAKE_CUDA_STANDARD 20)
else()
  set(CMAKE_CUDA_STANDARD 17)
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR
    "diffvis_cuda requires an explicit CMAKE_CUDA_ARCHITECTURES"
  )
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(CUDAToolkit 12.8 REQUIRED)

find_file(DIFFVIS_CUDA_CCCL_VERSION_HEADER
  NAMES cuda/std/__cccl/version.h
  PATHS ${CUDAToolkit_INCLUDE_DIRS}
  NO_DEFAULT_PATH
  REQUIRED
)
file(STRINGS "${DIFFVIS_CUDA_CCCL_VERSION_HEADER}"
  DIFFVIS_CUDA_CCCL_VERSION_LINE
  REGEX "^#define CCCL_VERSION [0-9]+$"
)
string(REGEX REPLACE ".* ([0-9]+)$" "\\1"
  DIFFVIS_CUDA_CCCL_VERSION "${DIFFVIS_CUDA_CCCL_VERSION_LINE}"
)
if(DIFFVIS_CUDA_CCCL_VERSION LESS 2007000)
  message(FATAL_ERROR
    "diffvis_cuda requires CCCL >= 2.7.0; found ${DIFFVIS_CUDA_CCCL_VERSION}"
  )
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
          "import torch; print(torch.utils.cmake_prefix_path, end='')"
  OUTPUT_VARIABLE DIFFVIS_TORCH_CMAKE_PREFIX
  RESULT_VARIABLE DIFFVIS_TORCH_PREFIX_RESULT
)
if(NOT DIFFVIS_TORCH_PREFIX_RESULT EQUAL 0)
  message(FATAL_ERROR "Unable to locate the build-environment PyTorch")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${DIFFVIS_TORCH_CMAKE_PREFIX}")

# Preserve CMAKE_CUDA_ARCHITECTURES across find_package(Torch), which mutates it
# based on TORCH_CUDA_ARCH_LIST.
set(DIFFVIS_SAVED_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
set(DIFFVIS_SAVED_TORCH_CUDA_ARCH_LIST "$ENV{TORCH_CUDA_ARCH_LIST}")
set(DIFFVIS_TORCH_CUDA_ARCH_LIST "")
foreach(DIFFVIS_CUDA_ARCH IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX MATCH "^[0-9]+" DIFFVIS_CUDA_ARCH_NUMBER "${DIFFVIS_CUDA_ARCH}")
  math(EXPR DIFFVIS_CUDA_ARCH_MAJOR "${DIFFVIS_CUDA_ARCH_NUMBER} / 10")
  math(EXPR DIFFVIS_CUDA_ARCH_MINOR "${DIFFVIS_CUDA_ARCH_NUMBER} % 10")
  list(APPEND DIFFVIS_TORCH_CUDA_ARCH_LIST
       "${DIFFVIS_CUDA_ARCH_MAJOR}.${DIFFVIS_CUDA_ARCH_MINOR}")
endforeach()
list(JOIN DIFFVIS_TORCH_CUDA_ARCH_LIST ";" DIFFVIS_TORCH_CUDA_ARCH_LIST_VALUE)
set(ENV{TORCH_CUDA_ARCH_LIST} "${DIFFVIS_TORCH_CUDA_ARCH_LIST_VALUE}")

find_package(Torch 2.10.0 EXACT CONFIG REQUIRED)

set(CMAKE_CUDA_ARCHITECTURES "${DIFFVIS_SAVED_CUDA_ARCHITECTURES}")
set(ENV{TORCH_CUDA_ARCH_LIST} "${DIFFVIS_SAVED_TORCH_CUDA_ARCH_LIST}")

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
          "import torch; print(torch.version.cuda or '', end='')"
  OUTPUT_VARIABLE DIFFVIS_BUILD_TORCH_CUDA_VERSION
  RESULT_VARIABLE DIFFVIS_TORCH_CUDA_RESULT
)
if(NOT DIFFVIS_TORCH_CUDA_RESULT EQUAL 0)
  message(FATAL_ERROR "Unable to determine the build-environment Torch CUDA version")
endif()
if(NOT DIFFVIS_BUILD_TORCH_CUDA_VERSION STREQUAL
   "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
  message(FATAL_ERROR
    "Torch CUDA ${DIFFVIS_BUILD_TORCH_CUDA_VERSION} does not match "
    "CUDAToolkit ${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}"
  )
endif()

if(CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set(DIFFVIS_CUDA_OUTPUT_DIR "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
else()
  set(DIFFVIS_CUDA_OUTPUT_DIR "${PROJECT_SOURCE_DIR}/..")
endif()

add_library(_diffvis_cuda MODULE
  torch_bindings.cpp
  perception/esdf_texture_bank.cu
  perception/render_depth.cu
  perception/render_depth_volumetric.cu
  perception/esdf_query.cu
)

target_compile_definitions(_diffvis_cuda PRIVATE
  DIFFVIS_CUDA_ARCH_STR="${CMAKE_CUDA_ARCHITECTURES}"
  DIFFVIS_CUDA_VERSION_STR="${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}"
)

target_include_directories(_diffvis_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(_diffvis_cuda SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})

separate_arguments(DIFFVIS_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(_diffvis_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${DIFFVIS_TORCH_CXX_FLAGS};-Wall;-Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wextra>
)

target_link_libraries(_diffvis_cuda PRIVATE
  ${TORCH_LIBRARIES}
  CUDA::cudart
)

set_target_properties(_diffvis_cuda PROPERTIES
  PREFIX ""
  SUFFIX ".${Python_SOABI}${CMAKE_SHARED_MODULE_SUFFIX}"
  LIBRARY_OUTPUT_DIRECTORY "${DIFFVIS_CUDA_OUTPUT_DIR}"
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "$ORIGIN/../../torch/lib;$ORIGIN/../../nvidia/cuda_runtime/lib"
)
