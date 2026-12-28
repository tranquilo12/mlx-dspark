cmake_minimum_required(VERSION 3.25)
project(qwen4_turbo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/qwen4_shaders.h
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/shaders_qwen4.py ${CMAKE_CURRENT_BINARY_DIR}/qwen4_shaders.h
  DEPENDS shaders_qwen4.py
  VERBATIM
)
add_custom_target(qwen4_shaders_build DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/qwen4_shaders.h)
nanobind_add_module(_qwen4_turbo NB_STATIC NB_DOMAIN mlx bridge.cpp)
add_dependencies(_qwen4_turbo qwen4_shaders_build)
target_include_directories(_qwen4_turbo PRIVATE ${MLX_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(_qwen4_turbo PRIVATE mlx "-framework Metal" "-framework Foundation")
