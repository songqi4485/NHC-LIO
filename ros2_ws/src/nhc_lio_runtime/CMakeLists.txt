cmake_minimum_required(VERSION 3.8)
project(nhc_lio_runtime)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nhc_lio_interfaces REQUIRED)

add_executable(nhc_runtime_node src/nhc_runtime_node.cpp)
ament_target_dependencies(nhc_runtime_node
  rclcpp
  std_msgs
  sensor_msgs
  nav_msgs
  nhc_lio_interfaces
)

# ONNX Runtime 推理封装（阶段 5）：默认关闭，避免在无 ORT 环境中断构建
option(NHC_ENABLE_ONNX_INFERENCE "启用 ONNX Runtime 推理封装（需 onnxruntime）" OFF)
target_include_directories(nhc_runtime_node PRIVATE include)
if(NHC_ENABLE_ONNX_INFERENCE)
  find_package(onnxruntime REQUIRED)
  target_include_directories(nhc_runtime_node PRIVATE ${onnxruntime_INCLUDE_DIRS})
  target_link_libraries(nhc_runtime_node ${onnxruntime_LIBRARIES})
  message(STATUS "NHC: 已启用 ONNX Runtime 推理封装")
else()
  message(STATUS "NHC: 未启用 ONNX Runtime 推理封装（NHC_ENABLE_ONNX_INFERENCE=OFF）")
endif()

# C++ ↔ Python ONNX 数值对齐工具（需 NHC_ENABLE_ONNX_INFERENCE=ON 且 BUILD_TESTING=ON）
if(BUILD_TESTING AND NHC_ENABLE_ONNX_INFERENCE)
  add_executable(onnx_alignment ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/cpp/onnx_alignment.cpp)
  target_include_directories(onnx_alignment PRIVATE ${onnxruntime_INCLUDE_DIRS})
  target_link_libraries(onnx_alignment ${onnxruntime_LIBRARIES})
  install(TARGETS onnx_alignment
    DESTINATION lib/${PROJECT_NAME}
  )
  message(STATUS "NHC: 已启用并安装 C++↔Python 数值对齐工具 onnx_alignment")
endif()

install(TARGETS nhc_runtime_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}/
)

ament_package()
