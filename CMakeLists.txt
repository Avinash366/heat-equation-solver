cmake_minimum_required(VERSION 3.18)
project(heat_equation_solver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Benchmarks are only meaningful with optimization, so default to Release.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_executable(heat_sequential src/heat_sequential.cpp)

add_executable(heat_openmp src/heat_openmp.cpp)
target_link_libraries(heat_openmp PRIVATE OpenMP::OpenMP_CXX)

add_executable(heat_threads src/heat_threads.cpp)
target_link_libraries(heat_threads PRIVATE Threads::Threads)

add_executable(heat_optimized src/heat_optimized.cpp)
target_link_libraries(heat_optimized PRIVATE OpenMP::OpenMP_CXX)

# Keep every CPU target available on computers without an NVIDIA toolkit.
option(HEAT_ENABLE_CUDA "Build the optional CUDA heat solver when available" ON)
if(HEAT_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    add_executable(heat_cuda src/heat_cuda.cu)
    set_target_properties(heat_cuda PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      CUDA_EXTENSIONS OFF)
    include(CTest)
    if(BUILD_TESTING)
      add_test(NAME cuda_numerical_correctness COMMAND heat_cuda --self-test)
      set_tests_properties(cuda_numerical_correctness PROPERTIES LABELS "cuda;correctness")
    endif()
  else()
    message(STATUS "CUDA compiler not found; building CPU solvers only")
  endif()
endif()
