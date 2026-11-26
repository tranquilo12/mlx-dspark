cmake_minimum_required(VERSION 3.25)
project(inkling_turbo_moe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/turbo_shaders.h
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/shaders_turbo.py ${CMAKE_CURRENT_BINARY_DIR}/turbo_shaders.h
  DEPENDS shaders_turbo.py VERBATIM)
add_custom_target(turbo_shaders_build DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/turbo_shaders.h)
nanobind_add_module(_inkling_turbo_moe NB_STATIC NB_DOMAIN mlx bridge.cpp)
add_dependencies(_inkling_turbo_moe turbo_shaders_build)
target_include_directories(_inkling_turbo_moe PRIVATE ${MLX_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(_inkling_turbo_moe PRIVATE mlx "-framework Metal" "-framework Foundation")
