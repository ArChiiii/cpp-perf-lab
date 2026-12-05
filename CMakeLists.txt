cmake_minimum_required(VERSION 3.16)
project(cpp_perf_lab CXX)

# The code is held to C++11 on purpose: no C++14 or later features.
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

add_library(matmul
  src/matmul_naive.cpp
  src/matmul_tiled.cpp
  src/matmul_threaded.cpp
  src/matmul_regblock.cpp
)
target_include_directories(matmul PUBLIC include)
target_compile_options(matmul PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(matmul PUBLIC Threads::Threads)

add_executable(test_matmul tests/test_matmul.cpp)
target_link_libraries(test_matmul PRIVATE matmul)

add_executable(bench_matmul bench/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE matmul)

enable_testing()
add_test(NAME matmul_correctness COMMAND test_matmul)
