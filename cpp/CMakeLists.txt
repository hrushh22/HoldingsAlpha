cmake_minimum_required(VERSION 3.20)
project(holdingsalpha_book VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

option(HOLDINGSALPHA_BUILD_TESTS "Build the GoogleTest suite" ON)
option(HOLDINGSALPHA_BUILD_BENCHMARKS "Build the benchmarks and latency harness" ON)
option(HOLDINGSALPHA_BUILD_BINDINGS "Build the pybind11 module" OFF)

include(FetchContent)

add_library(holdingsalpha_warnings INTERFACE)
if(MSVC)
  target_compile_options(holdingsalpha_warnings INTERFACE /W4)
else()
  target_compile_options(holdingsalpha_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_library(holdingsalpha_core STATIC src/order_book.cpp src/l2_book.cpp)
target_include_directories(holdingsalpha_core PUBLIC include)
target_link_libraries(holdingsalpha_core PRIVATE holdingsalpha_warnings)
set_target_properties(holdingsalpha_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(HOLDINGSALPHA_BUILD_TESTS)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.17.0
    GIT_SHALLOW TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(holdingsalpha_tests
    tests/test_order_book.cpp
    tests/test_l2_book.cpp
    tests/test_queries.cpp
    tests/test_differential.cpp)
  target_include_directories(holdingsalpha_tests PRIVATE common)
  target_link_libraries(holdingsalpha_tests PRIVATE holdingsalpha_core holdingsalpha_warnings GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(holdingsalpha_tests)
endif()

if(HOLDINGSALPHA_BUILD_BENCHMARKS)
  FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.4
    GIT_SHALLOW TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  add_executable(holdingsalpha_bench bench/bench_order_book.cpp)
  target_include_directories(holdingsalpha_bench PRIVATE common)
  target_link_libraries(holdingsalpha_bench PRIVATE holdingsalpha_core holdingsalpha_warnings benchmark::benchmark)

  add_executable(holdingsalpha_latency bench/latency_harness.cpp)
  target_include_directories(holdingsalpha_latency PRIVATE common)
  target_link_libraries(holdingsalpha_latency PRIVATE holdingsalpha_core holdingsalpha_warnings)
endif()

if(HOLDINGSALPHA_BUILD_BINDINGS)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v3.0.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(pybind11)

  pybind11_add_module(holdingsalpha_book bindings/module.cpp)
  target_link_libraries(holdingsalpha_book PRIVATE holdingsalpha_core holdingsalpha_warnings)
  if(SKBUILD)
    install(TARGETS holdingsalpha_book LIBRARY DESTINATION .)
  endif()
endif()
